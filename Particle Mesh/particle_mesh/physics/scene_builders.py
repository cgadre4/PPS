"""
How the scenes of scene_table are laid out. A builder fills the particle arrays in place and in pieces, because they can be
as large as the memory allows, and it never asks the device for a value.

Everything follows from the area that the camera shows and from the scales of the force law, so a scene looks the same with
any number of particles, on any mesh and in any window. Forces are two-dimensional, a = G m / r: a body on a circle around
the mass M(r) within it has the speed sqrt(G M(r)), whatever its distance, and SceneArea.speed is sqrt(G N).
"""
import math
from collections.abc import Callable, Iterator
from typing import NamedTuple

import torch

from particle_mesh.kernels.interface import ROW_HEIGHT
from particle_mesh.physics.orbits import CHUNK, Disk
from particle_mesh.physics.registry import ForceParams, Potential
from particle_mesh.physics.spawner import LJ_DISTANCE, soft_radii

TURN = 2.0 * math.pi


class SceneArea(NamedTuple):
    """Where a scene is to be, in world units, and what it may depend on."""
    centre_x: float
    centre_y: float
    width: float                # of what the camera shows
    height: float
    world_w: float
    world_h: float
    potential: Potential        # the force law in use: not always the scene's own (scene_table.fill_scene)
    params: ForceParams
    strength: float             # Potential.strength for all particles
    speed: float                # Potential.speed_scale likewise
    count: int                  # of particles
    generator: torch.Generator

    @property
    def centre(self) -> tuple[float, float]:
        return self.centre_x, self.centre_y

    def circling_speed(self, distance: float) -> float:
        """Of two bodies with half of all particles each that circle each other at this distance. 0: this potential has no
        orbits, so nothing in a scene turns."""
        if not self.potential.orbits:
            return 0.0
        pull = float(self.potential.attraction(self.params.unit(), torch.tensor(float(distance), dtype=torch.float64)))
        return math.sqrt(max(0.0, pull * self.strength * self.count / 2 * distance / 2))

    def at(self, right: float, up: float) -> tuple[float, float]:
        """The point so many heights of the area from its middle."""
        return self.centre_x + right * self.height, self.centre_y + up * self.height


VIEW_MARGIN = 1.05          # the camera shows so much more than a scene takes

# Fills (n, 2) positions and velocities and (n,) int8 masses in place, in pieces of at most CHUNK. Returns the disks that
# get their orbit speeds from the first field: either none, or disks that hold all the particles
Builder = Callable[[torch.Tensor, torch.Tensor, torch.Tensor, SceneArea], list[Disk]]


# ---------------------------------------------------------------------- what they have in common

def _pieces(*tensors: torch.Tensor) -> Iterator[tuple[torch.Tensor, ...]]:
    return zip(*(tensor.split(CHUNK) for tensor in tensors), strict=True)


def _random(columns: int, count: int, area: SceneArea) -> tuple[torch.Tensor, ...]:
    """Columns of evenly distributed numbers from 0 to 1, 1 not included."""
    return torch.rand((columns, count), device=area.generator.device, generator=area.generator).unbind(0)


def _place(pos: torch.Tensor, r: torch.Tensor, angle: torch.Tensor, centre: tuple[float, float]) -> None:
    pos[:, 0] = torch.cos(angle).mul_(r).add_(centre[0])
    pos[:, 1] = torch.sin(angle).mul_(r).add_(centre[1])


def _heat(vel: torch.Tensor, rms_speed: float | torch.Tensor, area: SceneArea) -> None:
    """Random velocities as in a gas. rms_speed: one for all, or (n,)."""
    vel.normal_(generator=area.generator)
    vel *= rms_speed[:, None] / math.sqrt(2.0) if isinstance(rms_speed, torch.Tensor) else rms_speed / math.sqrt(2.0)


def _turn(vel: torch.Tensor, angle: torch.Tensor, speed: torch.Tensor) -> None:
    """Add a speed across the direction from the middle, clockwise like that of painted disks."""
    vel[:, 0] += torch.sin(angle) * speed
    vel[:, 1] -= torch.cos(angle) * speed


def _circular_speed(r: torch.Tensor, inside: torch.Tensor, count: int, area: SceneArea) -> torch.Tensor:
    """Of an orbit of radius r around the part `inside` of all particles, as if that were in the middle: exact for gravity,
    of the right size for others, and 0 for forces without orbits."""
    if not area.potential.orbits:
        return torch.zeros_like(r)
    pull = area.potential.attraction(area.params.unit(), r) * inside
    return torch.sqrt((pull * r).clamp_(min=0.0) * (area.strength * count))


def _new_masses(masses: torch.Tensor, area: SceneArea) -> None:
    """1, or a random charge of either sign if the force uses charges: what the engine gives to new particles. Call it last,
    so that the positions are the same under every force."""
    if area.potential.uses_charge:
        masses.random_(0, 2, generator=area.generator).mul_(2).sub_(1)
    else:
        masses.fill_(1)


def _signs(masses: torch.Tensor, positive: int, area: SceneArea) -> None:
    """Charges: the first so many positive, the others negative. Masses of 1 if the force does not use charges."""
    masses.fill_(1)
    if area.potential.uses_charge:
        masses[positive:] = -1


def _even_disk(pos: torch.Tensor, radius: float, centre: tuple[float, float], area: SceneArea) -> None:
    for piece, in _pieces(pos):
        u, angle = _random(2, len(piece), area)
        _place(piece, u.sqrt_().mul_(radius), angle.mul_(TURN), centre)


def _dome(pos: torch.Tensor, radius: float, centre: tuple[float, float], area: SceneArea) -> None:
    """A disk that thins out to nothing at its rim: its density falls like 1 - (r / radius)^2."""
    for piece, in _pieces(pos):
        u, angle = _random(2, len(piece), area)
        _place(piece, (1.0 - u.sqrt_()).sqrt_().mul_(radius), angle.mul_(TURN), centre)


def _almost_at_rest(vel: torch.Tensor, area: SceneArea) -> None:
    vel.uniform_(generator=area.generator).sub_(0.5).mul_(10.0)


# ---------------------------------------------------------------------- gravity

# Two disks: radius and offset of their centres from the middle of the scene, in units of its height and (width, height)
DISK_RADIUS = 0.324
DISK_OFFSET = 0.234, 0.153
# Their speed as a part of the one that would make them circle each other, and the direction of the lower left one's
DISK_SPEED = 0.6
DISK_HEADING = 0.34, 0.94


def two_disks(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    """Two turning galaxies that fall past each other. Under a potential without orbits, two disks almost at rest."""
    _almost_at_rest(vel, area)
    offset_x, offset_y = DISK_OFFSET[0] * area.width, DISK_OFFSET[1] * area.height
    speed = DISK_SPEED * area.circling_speed(2.0 * math.hypot(offset_x, offset_y))
    half, disks = len(pos) // 2, []
    for start, end, side in ((0, half, -1.0), (half, len(pos), 1.0)):       # the lower left one, the upper right one
        centre = area.centre_x + side * offset_x, area.centre_y + side * offset_y
        for piece, in _pieces(pos[start:end]):
            piece.uniform_(generator=area.generator)            # denser towards the centre, like a disk of the brush
            _place(piece, soft_radii(piece[:, 0]) * (DISK_RADIUS * area.height), piece[:, 1] * TURN, centre)
        disks.append(Disk(start, end, centre, 1.0, (-side * speed * DISK_HEADING[0], -side * speed * DISK_HEADING[1])))
    _new_masses(masses, area)
    return disks if area.potential.orbits else []


def two_disks_extent(width: float, height: float, world: float) -> tuple[float, float]:
    """How much of the world they take."""
    return 2.0 * (DISK_OFFSET[0] * width + DISK_RADIUS * height), 2.0 * (DISK_OFFSET[1] + DISK_RADIUS) * height


def rectangle(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    """Evenly over the whole area, almost at rest."""
    pos[:, 0].uniform_(generator=area.generator).mul_(area.width).add_(area.centre_x - area.width / 2.0)
    pos[:, 1].uniform_(generator=area.generator).mul_(area.height).add_(area.centre_y - area.height / 2.0)
    _almost_at_rest(vel, area)
    _new_masses(masses, area)
    return []


# The spiral, lengths in heights of the area: its core has the density 1 / (1 + (r / CORE)^2)^2, cut where it holds
# CORE_CUT of what it would have without a rim; the disk around it thins out like 1 - (r / RIM)^2
CORE_SHARE, CORE, CORE_CUT, RIM = 0.30, 0.04, 0.98, 0.47
# The arms: how much denser they are than the mean, how many there are, by how many radians they wind up per e-fold of the
# radius, and the part of the rim's radius at which they have their full strength
WAVE, ARMS, WINDING, ARMS_FROM = 0.65, 2, 2.6, 0.25
# Random speeds as a part of the circular one
SPIRAL_HEAT = 0.05


def spiral(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    count, core = len(pos), int(CORE_SHARE * len(pos))
    core_radius, rim = CORE * area.height, RIM * area.height
    for start, end in ((0, core), (core, count)):
        for p, v in _pieces(pos[start:end], vel[start:end]):
            u, angle = _random(2, len(p), area)
            angle = angle * TURN
            if start == 0:
                u = u * CORE_CUT
                r = core_radius * torch.sqrt(u / (1.0 - u))
            else:
                r = rim * (1.0 - (1.0 - u).sqrt()).sqrt()
                wave = WAVE * (r / (ARMS_FROM * rim)).clamp(max=1.0) ** 2
                along = ARMS * (angle - WINDING * torch.log(r / rim + 0.05))        # they trail behind the clockwise turn
                angle = angle - wave / ARMS * torch.sin(along)
            within, x = (r / core_radius) ** 2, (r / rim).clamp(max=1.0) ** 2
            inside = (CORE_SHARE * (within / (1.0 + within) / CORE_CUT).clamp(max=1.0)
                      + (1.0 - CORE_SHARE) * x * (2.0 - x))
            speed = _circular_speed(r, inside, count, area)
            _place(p, r, angle, area.centre)
            _heat(v, SPIRAL_HEAT * speed, area)
            _turn(v, angle, speed)
    _new_masses(masses, area)
    return []


# The clumps of the collapse, and how far their centres lie from the middle, in heights of the area
CLUMPS, CLUMP_REACH = 36, 0.44


def collapse(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    u, angle, size = _random(3, CLUMPS, area)
    centres = torch.empty((CLUMPS, 2), device=pos.device)
    _place(centres, u.sqrt() * CLUMP_REACH * area.height, angle * TURN, area.centre)
    sizes = (0.025 + 0.13 * size ** 3) * area.height            # many small ones, few large ones, all equally dense
    share = torch.cumsum(sizes ** 2, 0)
    share = share / share[-1]
    for p, in _pieces(pos):
        which, u, angle = _random(3, len(p), area)
        clump = torch.searchsorted(share, which).clamp_(max=CLUMPS - 1)
        _place(p, (1.0 - u.sqrt()).sqrt() * sizes[clump], angle * TURN, (0.0, 0.0))
        p += centres[clump]
    vel.zero_()
    _new_masses(masses, area)
    return []


# The ring: the part of the mass in the core, the core's radius, that of the ring and half its width in heights of the area.
# Into how many arms it may break, and how uneven it is to begin with for each of these numbers
RING_CORE, RING_CORE_RADIUS, RING, RING_WIDTH = 0.10, 0.05, 0.42, 0.012
RING_WAVES, RING_WAVE = range(5, 14), 0.10


def ring(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    core = int(RING_CORE * len(pos))
    vel.zero_()
    _dome(pos[:core], RING_CORE_RADIUS * area.height, area.centre, area)
    phases, = _random(1, len(RING_WAVES), area)
    for piece, in _pieces(pos[core:]):
        u, w, angle = _random(3, len(piece), area)
        angle = angle * TURN
        shift = sum(RING_WAVE / waves * torch.sin(waves * angle + TURN * phase)
                    for waves, phase in zip(RING_WAVES, phases, strict=True))
        _place(piece, (RING + RING_WIDTH * (u + w - 1.0)) * area.height, angle + shift, area.centre)
    _new_masses(masses, area)
    return [Disk(0, core, area.centre, 1.0), Disk(core, len(pos), area.centre, 1.0)] if area.potential.orbits else []


# The balanced cloud. In a gas of one temperature that its own gravity holds together, c^2 grad(rho) / rho is the pull of
# the mass within, -G M(r) / r. In two dimensions that is solved by rho ~ 1 / (1 + (r / a)^2)^2 with any size a, and all these
# clouds have the total mass M = 4 c^2 / G. Because any size will do, such a cloud follows the smallest disturbance: it shrinks
# or grows without end. So a part CLOUD_SPIN of the pull is balanced by turning instead, v^2 = CLOUD_SPIN G M(r), which leaves
# the profile as it is and pushes back when the cloud shrinks. It is cut at CLOUD_CUT sizes, so M is the number of particles
# divided by the part CLOUD_KEPT within.
CLOUD, CLOUD_CUT, CLOUD_SPIN = 0.10, 4.0, 0.5
CLOUD_KEPT = CLOUD_CUT ** 2 / (1.0 + CLOUD_CUT ** 2)
CLOUD_SOUND = 0.5 * math.sqrt((1.0 - CLOUD_SPIN) / CLOUD_KEPT)          # c / sqrt(G N), the parameter "sound_speed"


def star_cloud(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    vel.zero_()
    for p, v in _pieces(pos, vel):
        inside, angle = _random(2, len(p), area)
        angle, u = angle * TURN, inside * CLOUD_KEPT
        r = CLOUD * area.height * torch.sqrt(u / (1.0 - u))
        _place(p, r, angle, area.centre)
        _turn(v, angle, math.sqrt(CLOUD_SPIN) * _circular_speed(r, inside, len(pos), area))
    _new_masses(masses, area)
    return []


# The star that a jet falls on. A gas with P = c^2 rho^2 / rho0 that its own gravity holds together has the density
# J0(BESSEL_ZERO r / R) with c^2 = pi G rho0 R^2 / BESSEL_ZERO^2. rho0 is the mean density at the particles (gas_law): in units
# of N / R^2 it is STAR_SHARE^2 BESSEL_ZERO^2 / (4 pi) for the star and (1 - STAR_SHARE)^2 / (width * length) for the jet.
BESSEL_ZERO = 2.404825557695773         # the first one of J0
STAR_RADIUS = 0.192                     # sides of the world
STAR_SHARE = 0.65
# In radii of the star: width and length of the jet, and the gap between them. Its speed in that of the scene
JET_WIDTH, JET_LENGTH, JET_GAP, JET_SPEED = 0.7, 0.8, 0.2, 0.5
STAR_DENSITY = STAR_SHARE ** 2 * BESSEL_ZERO ** 2 / (4.0 * math.pi) + (1.0 - STAR_SHARE) ** 2 / (JET_WIDTH * JET_LENGTH)
STAR_SOUND = math.sqrt(math.pi * STAR_DENSITY) / BESSEL_ZERO        # c / sqrt(G N)


def rain(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    star = int(STAR_SHARE * len(pos))
    radius = STAR_RADIUS * math.sqrt(area.world_w * area.world_h)
    base = area.centre_x, area.centre_y - 0.5 * (JET_GAP + JET_LENGTH) * radius         # star and jet are in the middle
    x = torch.linspace(0.0, BESSEL_ZERO, 4096, device=pos.device)
    inside = x * torch.special.bessel_j1(x)             # the mass within x, as a table
    inside = inside / inside[-1]
    for piece, in _pieces(pos[:star]):
        u, angle = _random(2, len(piece), area)
        place = torch.searchsorted(inside, u).clamp_(1, 4095)
        low, high = inside[place - 1], inside[place]
        r = (place - 1 + (u - low) / (high - low)) * (radius / 4095)
        _place(piece, r, angle * TURN, base)
    for piece, in _pieces(pos[star:]):
        u, w = _random(2, len(piece), area)
        piece[:, 0] = base[0] + (u - 0.5) * (JET_WIDTH * radius)
        piece[:, 1] = base[1] + radius * (1.0 + JET_GAP + w * JET_LENGTH)
    vel.zero_()
    vel[star:, 1] = -JET_SPEED * area.speed
    _new_masses(masses, area)
    return []


def rain_extent(width: float, height: float, world: float) -> tuple[float, float]:
    """How much of the world star and jet take, which are as large in every window."""
    radius = VIEW_MARGIN * STAR_RADIUS * world
    return 2.0 * radius, (2.0 + JET_GAP + JET_LENGTH) * radius


# ---------------------------------------------------------------------- charges

# The pinwheel: how many arms of either charge it has, by how many radians they are bent from the middle to the rim, its
# radius in heights of the area, and the speed of its rim in that of the scene. Two clouds of a single charge each would mostly
# blow themselves apart
PIN_ARMS, PIN_BEND, PIN_RADIUS, PIN_TURN = 3, 1.5, 0.44, 0.2


def charges(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    half = len(pos) // 2
    vel.zero_()
    for start, end, side in ((0, half, 0.0), (half, len(pos), 1.0)):
        for p, v in _pieces(pos[start:end], vel[start:end]):
            u, across, arm = _random(3, len(p), area)
            r = (1.0 - u.sqrt()).sqrt()                         # thinner towards the rim, like _dome
            arm = (arm * PIN_ARMS).floor() * 2.0 + side         # the even ones are positive
            angle = (arm + across) * (math.pi / PIN_ARMS) + PIN_BEND * r
            _place(p, r * PIN_RADIUS * area.height, angle, area.centre)
            _turn(v, angle, r * (PIN_TURN * area.speed))
    _signs(masses, half, area)
    return []


# The two plasmas that flow through each other: radius of the disk, random and common speed in those of area.height and speed
PLASMA, PLASMA_HEAT, PLASMA_FLOW = 0.42, 0.05, 0.25


def plasma(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    half = len(pos) // 2
    _even_disk(pos, PLASMA * area.height, area.centre, area)
    _heat(vel, PLASMA_HEAT * area.speed, area)
    vel[:half, 0] += PLASMA_FLOW * area.speed
    vel[half:, 0] -= PLASMA_FLOW * area.speed
    _signs(masses, half, area)
    return []


# ---------------------------------------------------------------------- atoms

def _crystal(count: int, centre: tuple[float, float], spacing: float, device: torch.device, tilt: float = 0.0,
             flat: float = 1.0, hexagon: bool = False) -> torch.Tensor:
    """(count, 2) places of a hexagonal lattice: those nearest to the centre. They fill a disk, an ellipse `flat` times as
    high as wide, or a hexagon. tilt: of the lattice, in radians. For small numbers: it sorts all candidates."""
    side = int(1.6 * math.sqrt(count / min(flat, 1.0 / flat))) + 6
    index = torch.arange(side * side, device=device)
    row, column = index // side - side // 2, index % side - side // 2
    x, y = (column + row % 2 / 2.0) * spacing, row * (ROW_HEIGHT * spacing)
    far = torch.maximum(y.abs(), x.abs() * ROW_HEIGHT + y.abs() / 2.0) if hexagon else torch.hypot(x, y / flat)
    nearest = far.sort(stable=True).indices[:count]
    x, y, c, s = x[nearest], y[nearest], math.cos(tilt), math.sin(tilt)
    return torch.stack((x * c - y * s + centre[0], x * s + y * c + centre[1]), dim=1)


def _resting_distance(count: int, area: SceneArea) -> float:
    """Of neighbours in a crystal. Less if the atoms are so large that the crystal would take more than a quarter of the
    world: they crowd each other then, but none is lost."""
    return min(LJ_DISTANCE * area.params.sigma, math.sqrt(0.25 * area.world_w * area.world_h / (max(count, 1) * ROW_HEIGHT)))


# The droplet: its part of the atoms, its speed in that of the scene, and the gap before the crystal in radii of the droplet
DROP, DROP_SPEED, DROP_GAP = 0.08, 6.0, 0.5
SLAB = 1.6                  # height of the crystal relative to its width
CHILL = 0.05                # random speeds of both: enough that every seed gives another scene


def crystal_extent(area: float) -> tuple[float, float]:
    """How much of the world the crystal and the droplet take, which cover this area together."""
    half_width, drop = math.sqrt((1.0 - DROP) * area / (math.pi * SLAB)), math.sqrt(DROP * area / math.pi)
    return VIEW_MARGIN * 2.0 * (half_width + (1.0 + DROP_GAP) * drop), VIEW_MARGIN * 2.0 * SLAB * half_width


def crystal(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    count, drop = len(pos), int(DROP * len(pos))
    spacing = _resting_distance(count, area)
    drop_radius, half_width = (math.sqrt(atoms * ROW_HEIGHT * spacing ** 2 / (math.pi * flat))
                               for atoms, flat in ((drop, 1.0), (count - drop, SLAB)))
    centre = area.centre_x + drop_radius, area.centre_y
    pos[drop:] = _crystal(count - drop, centre, spacing, pos.device, flat=SLAB)
    pos[:drop] = _crystal(drop, (centre[0] - half_width - (1.0 + DROP_GAP) * drop_radius, centre[1]), spacing, pos.device,
                          tilt=0.2)
    _heat(vel, CHILL * area.speed, area)
    vel[:drop, 0] += DROP_SPEED * area.speed
    _new_masses(masses, area)
    return []


# Random speeds at the cold end of the block and at the hot one, in that of the scene
COLD, HOT = 0.2, 4.0


def melt_extent(area: float) -> tuple[float, float]:
    """How much of the world the block takes, which covers this area."""
    side = math.sqrt(area / (1.5 * math.sqrt(3.0)))
    return VIEW_MARGIN * 2.0 * side, VIEW_MARGIN * math.sqrt(3.0) * side


def melt(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    spacing = _resting_distance(len(pos), area)
    pos[:] = _crystal(len(pos), area.centre, spacing, pos.device, hexagon=True)
    half_width = math.sqrt(len(pos) * ROW_HEIGHT * spacing ** 2 / (1.5 * math.sqrt(3.0)))
    along = ((pos[:, 0] - area.centre_x) / (2.0 * half_width) + 0.5).clamp(0.0, 1.0)
    _heat(vel, (COLD + (HOT - COLD) * along ** 2) * area.speed, area)
    _new_masses(masses, area)
    return []


# ---------------------------------------------------------------------- springs

# The two blobs: radius and places in heights of the area, how fast they turn, compared with what would hold the rim in place,
# and their speed past each other in that of two bodies which circle each other. They get no orbit speeds from the first field:
# that has the pull of the other blob in it, which wins on the near side, and the speeds would jump there
BLOB, BLOBS_AT, BLOB_TURN, BLOB_PASS = 0.22, (0.45, 0.12), 0.6, 0.5
# The side that looks at the other blob hardly turns, so that the blobs fold: where that begins, and over what length, in radii
BLOB_LAZY, BLOB_SOFT = 0.4, 0.1


def springs(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    half, radius = len(pos) // 2, BLOB * area.height
    speed = BLOB_PASS * area.circling_speed(2.0 * math.hypot(*BLOBS_AT) * area.height)
    turn = BLOB_TURN * math.sqrt(2.0) * area.circling_speed(radius) / radius
    for start, end, side in ((0, half, -1.0), (half, len(pos), 1.0)):
        centre = area.at(side * BLOBS_AT[0], side * BLOBS_AT[1])
        _dome(pos[start:end], radius, centre, area)
        for p, v in _pieces(pos[start:end], vel[start:end]):
            right, up = (p - p.new_tensor(centre)).unbind(1)
            # 1 where the rim is next to the other blob
            near = -side * (right * BLOBS_AT[0] + up * BLOBS_AT[1]) / (math.hypot(*BLOBS_AT) * radius)
            share = turn * torch.sigmoid((BLOB_LAZY - near) / BLOB_SOFT)
            v[:, 0], v[:, 1] = -share * up, share * right - side * speed
    _new_masses(masses, area)
    return []
