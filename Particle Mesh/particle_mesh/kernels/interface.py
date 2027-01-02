"""
What the two particle-kernel backends (the taichi_ modules, torch_impl) have in common: the interface the physics and the
renderers program against, the walls, and the convention for particles that left the mesh.

Parking. A particle that leaves the mesh is gone. Removing it at once would cost a GPU-to-CPU sync
and a compaction in every step, so a fused backend only moves it to (PARKED, PARKED), far outside the mesh, with zero
velocity. Every kernel skips parked particles, and the next sort or compaction (physics.particles.ParticleStore) drops
them for good.
"""
import contextlib
import math
from collections.abc import Iterator, Mapping
from types import MappingProxyType
from typing import NamedTuple, Protocol

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.view_state import ViewWindow

PARKED = -1.0e6         # both coordinates of a particle that left the mesh and waits for the next compaction
ALIVE_MIN = -5.0e5      # x >= ALIVE_MIN: a live particle (false for NaN too)
PARKED_KEY = 32767      # sort key of parked particles: the largest int16, shared with no live particle

# The hexagonal lattice that crystals are painted on (physics.lattice.Lattice): site (row, column) lies at
# x = (column + LATTICE_MARGIN + row % 2 / 2) * spacing and y = (row + 1/2) * ROW_HEIGHT * spacing
LATTICE_MARGIN = 0.25
ROW_HEIGHT = 0.75 ** 0.5

# What splat_sums can add up in the cells of the picture, and how many channels each takes. The last channel of all is
# the number of particles, for the mean
SUMS: Mapping[str, int] = MappingProxyType({
    "speed": 2,         # |v|
    "velocity": 3,      # x, y
    "spread": 4,        # x, y, v^2
    "charge": 2,        # the mass
    "body": 3,          # x, y of a point on the unit circle, in the direction of the body's hue. (0, 0) for who is in none
})

# The hue of body b (ParticleStore.ties[p, 0] >> 1) is the part ((b & BODIES) * GOLDEN & 0xFFFF) / 65536 of a turn: every next
# one goes on by the golden ratio, so those that are made one after the other never look alike. In whole numbers, which both
# backends round in the same way, and below 2^31
BODIES, GOLDEN = 0x7FFF, 40503

# 1 / the largest value of s (1 - s^2)^2: with it, `pull` and `turn` are the largest acceleration under a tool
PEAK = 25.0 * math.sqrt(5.0) / 16.0
TOOL_CHUNK = 1 << 22    # particles per piece of apply_tool, which bounds its temporaries

LJ_CORE = 0.9           # Lennard-Jones: closer than this many sigma, the force stays what it is there


class ToolForce(NamedTuple):
    """What a tool under the cursor does to the particles within `radius` of (x, y). physics.force_tools has the law."""
    x: float
    y: float
    radius: float
    pull: float = 0.0           # acceleration towards the middle; negative: away
    turn: float = 0.0           # across it, counterclockwise
    drag: float = 0.0           # 1/s, towards the velocity (vx, vy)
    vx: float = 0.0
    vy: float = 0.0


NO_FORCE = ToolForce(0.0, 0.0, 0.0)


def tool_weight(distance_squared: torch.Tensor, radius: float) -> torch.Tensor:
    """(1 - d^2 / radius^2)^2, and 0 from the radius on."""
    if radius <= 0.0:
        return torch.zeros_like(distance_squared)
    return (1.0 - distance_squared / (radius * radius)).clamp_(min=0.0).square_()


def apply_tool(pos: torch.Tensor, vel: torch.Tensor, force: ToolForce, dt: float) -> None:
    """Change the velocities of (n, 2) particles, in place, by what the tool does to them in dt. The reference for
    taichi_particles.pushed_by_tool, and what does it without fused kernels."""
    if force.radius <= 0.0:
        return
    for p, v in zip(pos.split(TOOL_CHUNK), vel.split(TOOL_CHUNK), strict=True):
        dx, dy = force.x - p[:, 0], force.y - p[:, 1]
        w = tool_weight(dx * dx + dy * dy, force.radius).mul_(p[:, 0] >= ALIVE_MIN)
        if force.pull != 0.0 or force.turn != 0.0:
            f = w * (PEAK / force.radius * dt)
            v[:, 0] += f * (force.pull * dx + force.turn * dy)
            v[:, 1] += f * (force.pull * dy - force.turn * dx)
        if force.drag != 0.0:
            part = torch.expm1(w.mul_(-force.drag * dt))        # exactly 0 where the weight is
            v[:, 0] += part * (v[:, 0] - force.vx)
            v[:, 1] += part * (v[:, 1] - force.vy)


class SpringLaw(NamedTuple):
    """Springs between neighbours (kernels.near, taichi_near.pair). Who is joined to whom is in ParticleStore.ties. The force is
    that on a particle of mass 1."""
    stiffness: float            # k, 1/s^2
    damping: float              # of the critical one, along the line between two particles
    reach: float                # in spacings, more than 1: a spring that is stretched to this lets go
    stickiness: float           # of two particles that are not joined, relative to a spring. 0: they only repel
    spacing: float              # the resting distance, in world units


# What is faster than this is not thrown back by a wall but lost: taken with infinity, the minimum and the maximum that end
# reflect() are a place in the box on CUDA, and the particle would stay there with its speed for ever
TOO_FAST = 1e30
BELOW = 1.0 - 2.0 ** -23        # times a number: at least one float32 less, so that a place on the far wall is inside


class Walls(NamedTuple):
    """
    A box that throws back whatever goes out of it. Where a particle is after a step is where a ray of light between two mirrors
    would be, however often it has crossed the box. The field knows nothing of walls: no images, and nothing wraps around.
    """
    left: float
    bottom: float
    right: float
    top: float
    bounce: float = 1.0         # the part of its speed across the wall that a particle keeps, once per step and axis


def reflect(pos: torch.Tensor, vel: torch.Tensor, walls: Walls) -> None:
    """Throw (n, 2) particles that have moved out of the box back into it, in place. Those with a speed that is no number stay
    outside. The reference for taichi_particles.thrown_back, and what does it without fused kernels."""
    finite = (vel.abs() < TOO_FAST).all(dim=1)          # false for NaN
    for k, low, high in (0, walls.left, walls.right), (1, walls.bottom, walls.top):
        x, side = pos[:, k], high - low
        out = ((x < low) | (x >= high)) & finite
        turns = (torch.where(x < low, low + walls.bounce * (low - x), high - walls.bounce * (x - high)) - low) / side
        turns -= 2.0 * torch.floor(0.5 * turns)
        place = (low + side * (1.0 - (1.0 - turns).abs())).clamp_(low, high * BELOW)
        vel[:, k] *= torch.where(out, torch.where(turns > 1.0, walls.bounce, -walls.bounce), 1.0)
        x.copy_(torch.where(out, place, x))


# A hand can hold particles (physics.hand). Who is held is written into its own speed, which waits times PACK: so it goes along
# through sorts, and whoever is deleted is held no longer. Held is who has HELD <= |vx| < NO_SPEED, but only while somebody is:
# ParticleStore.held_from is infinite otherwise, and a free particle may be as fast as it likes
HELD = 2.0 ** 40
NO_SPEED = 1e35                 # infinity and NaN are not held but parked
PACK = 2.0 ** 64
LEAST = 2.0 ** -20              # of the vx of one that is held: zero could not be told from one that is free
TAKE, CARRY, LET_GO, FLY = range(4)     # what ParticleKernels.hold does


def held(vel: torch.Tensor, held_from: float) -> torch.Tensor:
    """(n,) bool: which of (n, 2) velocities are of particles that a hand holds. The reference for taichi_grid.is_held."""
    vx = vel[:, 0].abs()
    return (vx >= held_from) & (vx < NO_SPEED)


def moving(vel: torch.Tensor, held_from: float) -> torch.Tensor:
    """The velocities as they are: 0 for who is held. vel itself if nobody is."""
    return vel if held_from == math.inf else torch.where(held(vel, held_from)[:, None], 0.0, vel)


@contextlib.contextmanager
def holding(pos: torch.Tensor, vel: torch.Tensor, held_from: float) -> Iterator[None]:
    """Whatever moves (n, 2) particles meanwhile, those that are held stay, and their speed waits."""
    if held_from == math.inf:
        yield
        return
    stays, *before = held(vel, held_from)[:, None], pos.clone(), vel.clone()
    yield
    for now, then in zip((pos, vel), before, strict=True):
        now.copy_(torch.where(stays, then, now))


class Push(NamedTuple):
    """The scalars of one kick and drift."""
    dt: float
    damping: float = 1.0            # exp(-friction * dt), applied to the velocity after the kick
    use_charge: bool = False        # Coulomb: the field force also scales with the particle's own charge
    strength: float = 1.0           # scales the field force only (the solver fills it in: Potential.strength)
    uniform: tuple[float, float] = (0.0, 0.0)       # uniform acceleration
    tool: ToolForce = NO_FORCE      # what a tool adds after the kick and its damping
    walls: Walls | None = None      # what throws the particles back after the drift. None: what leaves the mesh is gone


class Gas(NamedTuple):
    """
    Gas pressure P = strength * rho * min((rho / reference) ^ (gamma - 1), cap), whose acceleration is -grad(P) / rho. It
    depends on neither the particles' charge nor the field strength. The density may lie on a coarser grid than the
    physics mesh, which covers the same world with cells of a whole number of mesh cells.
    """
    density: torch.Tensor           # rho: contiguous (rows, columns), smoothed number density per unit area, >= 0
    cell_size: float                # of the density's grid
    strength: float                 # the square of the sound speed, for an isothermal gas and at the reference density
    gamma: float = 1.0              # 1: isothermal, which only depends on the density's profile, not on its amplitude
    floor: float = 0.0              # the rho divided by is at least this, which keeps nearly empty cells finite
    reference: float | torch.Tensor = 1.0       # or 0-dim, on the device
    cap: float = math.inf


class Particles(Protocol):
    """What the kernels use of a physics.particles.ParticleStore, which this layer cannot import."""
    pos: torch.Tensor           # (capacity, 2), like vel
    vel: torch.Tensor
    masses: torch.Tensor
    ties: torch.Tensor | None   # (n, 2) int32: see physics.particles.ParticleStore
    num_active: int             # slots in use
    escaped: torch.Tensor       # one int32: how many of them are parked
    held_from: float            # from this |vx| on they are held. Infinite: nobody is
    grid: GridSpec
    tile: int                   # they are sorted by tiles of this many cells


class ParticleKernels(Protocol):
    """What both backends have (test_protocols.py checks it)."""
    name: str
    fused: bool     # advance() parks escapes, leaves the moved particles' density in `density` and draws `window`

    def warm_up(self, particles: Particles, gas: bool) -> Iterator[str]:
        """Compile whatever steps and frames with these particles (their device and tile size) can launch, so that no
        frame has to: a part for each item, whose name it is. The first part is what the first frame launches, with gas
        pressure or without. Costs next to nothing the second time. The particles are not touched."""

    def deposit(self, pos: torch.Tensor, mass: torch.Tensor, n: int, density: torch.Tensor, cell_size: float,
                grid_w: int, tile: int | None = None) -> None:
        """Overwrite density[:, :grid_w] with the clamped CIC deposit. density is (H, W) or a wider (H, >= W) buffer
        whose other columns (the solver's FFT padding) are left alone. The Taichi backend needs it contiguous.
        tile: the particles are more or less sorted by tiles of this many cells (ParticleStore.tile), which a backend
        may use to go faster."""

    def mark_occupied(self, pos: torch.Tensor, n: int, spacing: float, reach: float, occupied: torch.Tensor) -> None:
        """Set occupied[row, column] (int32) to something above 0 for every site of the lattice (see LATTICE_MARGIN; spacing:
        at least 1.2 times the reach) that a live particle is closer to than `reach`. Leaves the others as they are."""

    def smooth(self, density: torch.Tensor, grid_w: int, weights: torch.Tensor, stride: int = 1) -> torch.Tensor:
        """density[:, :grid_w] smoothed along both axes with symmetric 1D weights (grid_ops.gaussian_weights for the same
        stride), as if zeros surrounded the mesh. density is laid out as for deposit(). Returns a new contiguous
        (H // stride, grid_w // stride) grid: the values at the centres of blocks of stride x stride cells."""

    def advance(self, particles: Particles, phi_pad: torch.Tensor, density: torch.Tensor, cell_size: float, push: Push,
                gas: Gas | None = None, window: ViewWindow | None = None) -> torch.Tensor | None:
        """
        Gather -grad(phi) at the particles, kick and drift them in place, and throw them back at the walls, if there are any.
        phi_pad: contiguous (H, S) potential, prescaled by 1 / (2 cell_size), of which the columns < W count.
        gas: an optional Gas, whose pressure is added.
        A fused backend also parks the particles that leave the mesh, counts them in particles.escaped, overwrites
        density[:, :W] with the deposit of the moved particles, and returns their splat_view counts if a window (a
        view_state.ViewWindow) is given. Any other returns None, leaves escapes where they are and density untouched.
        Who is held (HELD) neither moves nor changes its speed, but is part of the deposit and of the picture.
        """

    def hold(self, particles: Particles, what: int, x: float, y: float, radius: float = 0.0) -> None:
        """TAKE: hold those within radius of (x, y) from now on. CARRY: move those that are held by (x, y). LET_GO: all of them,
        with x times the speed that they had. FLY: all of them, with the velocity (x, y). The caller keeps held_from, and says so
        if a Taichi kernel has moved somebody."""

    def release_buffers(self) -> None:
        """Free the scratch memory that is as large as the mesh, because the mesh is about to change."""

    def splat_view(self, pos: torch.Tensor, n: int, window: ViewWindow) -> torch.Tensor:
        """Integer particle counts per render cell, (window.width, window.height): x-major, GGUI's [x, y] layout."""

    def splat_sums(self, particles: Particles, window: ViewWindow, what: str, stride: int = 1) -> torch.Tensor:
        """float32 sums over the particles of each render cell, (SUMS[what], window.width, window.height). Only every
        stride-th particle is looked at. Who is held stands still. "body": without ties nobody is in one."""

    def sort_keys(self, pos: torch.Tensor, n: int, tile_size: float, tiles_x: int, tiles_y: int) -> torch.Tensor:
        """int16 sort keys, ascending with the row-major index of the particle's tile, for at most 65536 tiles of side
        tile_size (world units). Parked particles get PARKED_KEY, which no live particle has."""


class FusedKernels(ParticleKernels, Protocol):
    """What a backend with `fused` has beyond that."""

    def add_deposit(self, pos: torch.Tensor, mass: torch.Tensor, density: torch.Tensor, cell_size: float, grid_w: int) -> None:
        """Add the deposit of these particles to density, which is laid out as for deposit()."""

    def park_disk(self, particles: Particles, x: float, y: float, radius: float, density: torch.Tensor | None = None,
                  lowest: float = 0.0) -> None:
        """Park the live particles within radius of (x, y), and count them in particles.escaped.
        density: their deposit, laid out as for deposit(). They are taken out of it, and what rounding leaves of such a
        difference as well: cells that only they were in become 0, and none on the disk's rim stays below `lowest`."""

    def set_orbits(self, particles: Particles, phi_pad: torch.Tensor, strength: float, gas: Gas | None,
                   where: slice | torch.Tensor, centre: tuple[float, float] | torch.Tensor, vel_mult: float,
                   drift: tuple[float, float] = (0.0, 0.0), kick: float = 0.0) -> None:
        """Give particles the speeds of physics.spawner.orbital_velocities in the field that advance() would make of
        phi_pad, strength and gas, plus the velocity `drift` and minus `kick` seconds of that field. where: a slice with a
        start and a stop, or (m,) int64 slots with (m, 2) centres; slots below 0, parked and held particles are left alone."""

    def measure(self, particles: Particles, phi_pad: torch.Tensor, push: Push, middle: tuple[float, float], own: float,
                stride: int = 1) -> torch.Tensor:
        """
        Sums over every stride-th live particle at the moment that phi_pad belongs to: before the last step, which was `push`,
        with half of its kick. (7,) float64 on the device: momentum along x and y, angular momentum about middle, speed, kinetic
        and potential energy, and the square of a particle's energy. own: what a unit charge has of its own field. The
        particles are not touched. In physics.measurement is the same with torch.
        """
