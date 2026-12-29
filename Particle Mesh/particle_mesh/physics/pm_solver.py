"""
Particle-Mesh field solve and step: density -> free-space convolution (kernels.convolution) -> potential -> one particle
pass (gather, kick, drift).

A fused kernel backend leaves the density of the moved particles behind, so the next solve needs no deposit. The solver
remembers which state of the particles its density belongs to (ParticleStore.key) and deposits again whenever anything
else has written to them.

The convolution works with the unit-strength force law (G = 1, spring_k = 1, epsilon = 1). Everything that merely scales
the field (Potential.strength: G, the Coulomb constant, spring_k / N, epsilon) multiplies the gathered force instead, so
changing it takes effect on the next step without rebuilding a kernel.
"""
import math
from collections.abc import Callable
from typing import NamedTuple

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.convolution import Convolution, make_convolution
from particle_mesh.kernels.grid_ops import (
    Corners,
    block_sums,
    cic_corners,
    gaussian_weights,
    sample_gradient,
    sample_pressure,
    smoothing_stride,
)
from particle_mesh.kernels.interface import Gas, ParticleKernels, Push
from particle_mesh.physics.kernel_build import KernelBuild
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.potentials import Crowding, PotentialsManager
from particle_mesh.physics.registry import GAS_MODELS, ForceParams, Potential
from particle_mesh.view_state import ViewWindow

# CIC deconvolution gain cap. The full 1 / W(k)^2 reaches ~37 at the spectrum's corner; on a coarse mesh (4 world
# units per cell) that amplified aliasing into 8-12% force direction errors at 5-10 cells. Capped at 4x, the far
# field stays within ~1% while the 2-cell force bias on the 8k mesh still halves (-14% -> -5%).
CIC_DECONV_MAX_GAIN = 4.0
# Gas pressure: the density used in the denominator is at least this many particles per cell
PRESSURE_DENSITY_FLOOR = 0.05
# The density is smoothed over at least this many times the distance that sound travels in a step. With less, small waves
# grow from step to step until the gas blows itself apart. A polytropic gas gets room for denser places, where its sound
# is faster
SOUND_STEPS = 1.5
POLYTROPIC_ROOM = 1.5
MAX_SMOOTHING = 12.0            # cells: from here on the sound speed is limited instead
# The density at which a polytropic gas has the sound speed that was asked for, times the mean density of the world. About
# that of the start scene
REFERENCE_DENSITY = 8.0


class Pressure(NamedTuple):
    """Gas pressure settings. model: a key of registry.GAS_MODELS. sound_speed: in units of the scene's typical speed
    (Potential.speed_scale). gamma only counts for a model that uses it (1.4 = air, 1.67 = monatomic gas); for the others
    it is 1."""
    model: str = 'none'
    sound_speed: float = 0.0
    gamma: float = 1.0

    @property
    def exponent(self) -> float:
        return self.gamma if GAS_MODELS[self.model].uses_gamma else 1.0

    @property
    def active(self) -> bool:
        return self.model != 'none' and self.sound_speed > 0.0


NO_PRESSURE = Pressure()


class ParticleMeshSolver:
    has_field = True        # a potential and a force on a mesh, for the views to show
    has_gas = True          # gas pressure

    def __init__(self, grid: GridSpec, device: torch.device, potentials_manager: PotentialsManager,
                 kernels: ParticleKernels, crowding: Crowding | None = None, cic_deconvolve: bool = False,
                 convolution: Convolution | None = None):
        """grid: the mesh (geometry.GridSpec), the same as the potentials_manager's. crowding: potentials.Crowding,
        which the field of crowded potentials is divided by; None: the plain pair law. convolution: kernels.convolution
        (default: the one make_convolution picks)."""
        self.grid = grid
        self.device = device
        self.pot_manager = potentials_manager
        self.kernels = kernels  # particle backend (kernels.make_backend)
        self.crowding = crowding
        self.convolution = convolution or make_convolution(grid, device)
        # Divide the kernel by the (capped) CIC window squared (deposit + gather smoothing); see
        # PotentialsManager.deconvolve. Toggling it applies on the next solve.
        self.cic_deconvolve = cic_deconvolve

        # Every solve is isolated (open boundary): zero-padded square FFT of side S (potentials.PotentialsManager)
        s = grid.isolated_size

        # The deposit lands in a persistent row-padded (H, S) buffer whose columns >= W are always zero, and
        # density_grid is its (H, W) view: the row FFT then needs no padding pass (AUDIT §11).
        self._row_pad = torch.zeros((grid.height, s), device=device)
        self.density_grid = self._row_pad[:, :grid.width]
        self._density_key = None           # what density_grid is the deposit of: see _density_state

        # The solve produces phi / (phi_unit * strength): the central-difference 1 / (2 dx) is folded into the kernel
        # (AUDIT §9 B1) and the strength is applied to the gathered force. phi (property) is the true potential.
        self.phi_unit = 2.0 * grid.cell_size
        self.strength = 1.0
        self.phi_pad = torch.zeros((grid.height, s), device=device)      # last convolution output; columns >= W unused
        self.phi_scaled = self.phi_pad[:, :grid.width]
        self.field_valid = False

        # What the convolution's kernel was built for: (potential's key, deconvolved). kernel_version counts the builds.
        self._kernel_key = None
        self.kernel_version = 0
        self.kernel_params: ForceParams | None = None      # of the kernel in use: Potential.shape
        self._build: KernelBuild | None = None              # the next kernel, while it is being built
        self._other: KernelBuild | None = None              # that of another potential: see prepare_kernel

        # Gas pressure
        self.gas = None                    # kernels.interface.Gas while pressure is on; kept by steps without a solve
        self._number = None                # Coulomb: |charge| deposit, on first use (density_grid holds the charge)
        self._smooth_key = self._smooth_weights = None      # the weights for (standard deviation in cells, stride)
        self._smoothing = 0.0              # smoothing length of self.gas, in world units
        self.sound_speed = (0.0, 0.0)      # of the gas in the last step, in world units: (used, asked for)

    @property
    def phi(self) -> torch.Tensor:
        """The potential of the last solve (a new tensor; the renderer samples phi_scaled and rescales the view)."""
        return self.phi_scaled * (self.phi_unit * self.strength)

    # ------------------------------------------------------------------ kernel

    def _deconvolves(self, potential):
        return self.cic_deconvolve and potential.deconvolve

    def _new_build(self, potential, params):
        """The kernel the convolution multiplies with: the unit-strength force law, times the inverse FFT's 1 / S^2 and
        the central difference's 1 / (2 dx), times the CIC deconvolution where it applies."""
        return KernelBuild(self.pot_manager, potential, potential.shape(params),
                           1.0 / (self.grid.isolated_size ** 2) / self.phi_unit,
                           CIC_DECONV_MAX_GAIN if self._deconvolves(potential) else None)

    def effective_kernel(self, potential: Potential, params: ForceParams) -> torch.Tensor:
        """The (S, S // 2 + 1) kernel that update_kernel gives the convolution."""
        return self._new_build(potential, params).finish()

    def _use_kernel(self, build):
        self._build = None
        self.convolution.set_kernel(build.finish())
        self.kernel_params = build.params
        self._kernel_key = (build.potential.key, build.deconvolved)
        self.kernel_version += 1
        self.field_valid = False

    def update_kernel(self, potential: Potential, params: ForceParams) -> None:
        """Replace the convolution kernel at once, whatever is being built, by a new one or by what prepare_kernel has made for
        this. The next solve does it by itself if the potential or cic_deconvolve has changed, but not for a parameter of the
        force law's shape."""
        self._build = None
        build, self._other = self._other, None
        if build is None or not build.is_for(potential, params, self._deconvolves(potential)):
            build = None                        # its grids go before the others are made
            build = self._new_build(potential, params)
        self._use_kernel(build)

    def prepare_kernel(self, potential: Potential, params: ForceParams) -> bool:
        """
        Build the kernel of a potential that is to be used soon, one stage per call, while the present one stays in use.
        Returns whether update_kernel(potential, params) would be quick now. Meanwhile advance_kernel waits. For the potential
        in use: forget about any other.
        """
        if self._kernel_is_current(potential):
            self._other = None
            return True
        self._build = None
        if self._other is None or not self._other.is_for(potential, params, self._deconvolves(potential)):
            self._other = None
            self._other = self._new_build(potential, params)
        return self._other.advance()

    def advance_kernel(self, potential: Potential, params: ForceParams) -> bool:
        """
        Follow the parameters of the force law's shape (force range, softening, sigma) without a long step: call it once
        per frame. It does one stage of building the next kernel, if that is needed, and returns whether the kernel has
        been replaced. Until then the old one stays in use. A change during a build waits for the next one, which takes
        the values of its first frame, so a dragged slider shows its effect every few frames.
        """
        if self._other is not None:
            return False
        if self._build is None and self._kernel_is_current(potential) and self.kernel_params != potential.shape(params):
            self._build = self._new_build(potential, params)
        if self._build is None or not self._build.advance():
            return False
        self._use_kernel(self._build)
        return True

    def _kernel_is_current(self, potential):
        return self._kernel_key == (potential.key, self._deconvolves(potential))

    # ------------------------------------------------------------------ field

    def _density_state(self, particles):
        """Changes whenever PyTorch code writes to the particles or to the density itself."""
        return particles.key(), self._row_pad._version

    def density_is_current(self, particles: ParticleStore) -> bool:
        """Whether density_grid holds exactly the deposit of these particles."""
        return self._density_key == self._density_state(particles)

    def stamp_density(self, particles: ParticleStore) -> None:
        """Declare density_grid the deposit of these particles as they are now: after a fused pass (Taichi's writes do
        not change the state) or after merely reordering them."""
        self._density_key = self._density_state(particles)

    def deposit_added(self, particles: ParticleStore, start: int, end: int) -> None:
        """Call when particles start:end have been appended, if density_is_current was true before: adds their deposit to
        the others', whose own takes 5 ms at 100 million. With fused kernels only."""
        self.kernels.add_deposit(particles.pos[start:end], particles.masses[start:end], self._row_pad, self.grid.cell_size,
                                 self.grid.width)
        self.stamp_density(particles)

    def park_disk(self, particles: ParticleStore, x: float, y: float, radius: float, charged: bool) -> None:
        """ParticleStore.park_disk, and takes them out of density_grid if that is the deposit of these particles, so that the
        next solve needs no other one. charged: there may be less than nothing in a cell. With fused kernels only."""
        current = self.density_is_current(particles)
        particles.park_disk(x, y, radius, self._row_pad if current else None, -math.inf if charged else 0.0)
        if current:
            self.stamp_density(particles)

    def set_orbits(self, particles: ParticleStore, where: slice | torch.Tensor, centre: tuple[float, float] | torch.Tensor,
                   vel_mult: float, drift: tuple[float, float], kick: float) -> None:
        """Orbit speeds in the present field: an orbits.Turn, but for the particles. With fused kernels only."""
        self.kernels.set_orbits(particles, self.phi_pad, self.strength, where, centre, vel_mult, drift, kick)

    def _deposit(self, particles):
        """Make density_grid that of the particles, unless it is already."""
        if not self.density_is_current(particles):
            self.kernels.deposit(particles.pos, particles.masses, particles.num_active, self._row_pad, self.grid.cell_size,
                                 self.grid.width, particles.tile)
            self.stamp_density(particles)

    def solve_field(self, particles: ParticleStore, potential: Potential, params: ForceParams) -> None:
        """Solve for the field of the particles (physics.particles.ParticleStore) on the open mesh, depositing them
        first unless the density is already theirs. Updates density_grid, phi_pad, phi_scaled and strength."""
        if not self._kernel_is_current(potential):
            self.update_kernel(potential, params)
        self.strength = potential.strength(params, particles.live_count)
        self._deposit(particles)
        # Release the previous potential before the convolution allocates the next one (0.5 GB at 8192^2)
        self.field_valid = False
        self.phi_pad = self.phi_scaled = None
        self.phi_pad = self.convolution.solve(self._row_pad)
        self.phi_scaled = self.phi_pad[:, :self.grid.width]
        if potential.crowded and self.crowding is not None:
            # With the sigma of the kernel in use: while its slider moves, the engine's is ahead of it. A tile is a whole
            # number of cells, so on a coarse mesh it can be much larger than sigma
            cells = max(1, round(self.kernel_params.sigma / self.grid.cell_size))
            self.phi_scaled.div_(self.crowding.update(self._own_tile_count(cells), cells * self.grid.cell_size))
        self.field_valid = True

    def _own_tile_count(self, cells):
        """How many particles share a particle's own tile of cells x cells, itself included, on average: sum(c^2) / sum(c)
        over the tile counts c, and 0 on an empty mesh. The masses are all 1 where crowding counts, so the density counts
        particles."""
        counts = block_sums(self.density_grid, cells)
        return (counts * counts).sum() / counts.sum().clamp(min=1.0)

    def corners(self, positions: torch.Tensor) -> Corners:
        """What sample_forces needs to know about (M, 2) positions. Keep it for points that are sampled every frame."""
        return cic_corners(positions, self.grid.cell_size, self.grid.width, self.grid.height)

    def gas_corners(self, positions: torch.Tensor) -> Corners | None:
        """The same for the grid of the gas, or None without gas. It may be kept while gas.cell_size stays the same."""
        if self.gas is None:
            return None
        rows, columns = self.gas.density.shape
        return cic_corners(positions, self.gas.cell_size, columns, rows)

    def sample_forces(self, corners: Corners, gas_corners: Corners | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """
        (ax, ay) of the field at the positions behind corners(), strength included: exactly what the particle pass of
        either backend gives there, mesh edges included. For a unit charge if the potential uses charges. gas_corners:
        gas_corners() of the same positions, to add the gas pressure of the last step.
        """
        ax, ay = (a.mul_(self.strength) for a in sample_gradient(self.phi_scaled, corners))
        if gas_corners is not None:
            px, py = sample_pressure(self.gas, gas_corners)
            ax.add_(px)
            ay.add_(py)
        return ax, ay

    # ------------------------------------------------------------------ gas

    def _smoothing_for(self, params, pressure, speed, dt):
        """The smoothing length of a gas with this sound speed, in cells. In steps of a quarter octave, because the speed
        follows the number of particles and every length has weights of its own."""
        room = POLYTROPIC_ROOM if GAS_MODELS[pressure.model].uses_gamma else 1.0
        cell = self.grid.cell_size
        wanted = max(params.softening_length, cell, SOUND_STEPS * room * speed * dt) / cell
        return min(2.0 ** (math.ceil(4.0 * math.log2(wanted) - 1e-6) / 4.0), MAX_SMOOTHING)

    def _speed_wanted(self, particles, potential, params, pressure):
        return pressure.sound_speed * potential.speed_scale(params, particles.live_count)

    def _gas_law(self, particles, potential, params, pressure, dt):
        """The scalars of the Gas for the present smoothing length, which limits the sound speed. Sets sound_speed."""
        wanted = self._speed_wanted(particles, potential, params, pressure)
        limit = self._smoothing / (SOUND_STEPS * dt) if dt > 0.0 else math.inf
        used = min(wanted, limit)
        self.sound_speed = used, wanted
        # Where a polytropic gas is denser its sound is faster, by sqrt(gamma * cap) at most: up to the limit
        return {"strength": used * used, "gamma": pressure.exponent,
                "reference": REFERENCE_DENSITY * max(particles.live_count, 1) / (self.grid.world_w * self.grid.world_h),
                "cap": max(1.0, (limit / used) ** 2) / pressure.exponent}

    def update_gas(self, particles: ParticleStore, potential: Potential, params: ForceParams, pressure: Pressure,
                   dt: float) -> None:
        """
        Set self.gas for the particles as they are now and a step of dt: their number density, smoothed with a Gaussian
        in real space, with zeros around the mesh, so that mass near one edge never leaks onto the other. A long smoothing
        length gets a coarser grid. Reads density_grid, so it has to run after solve_field and before the particle pass
        overwrites that.
        """
        self.gas = None                     # release the previous density before the next one is allocated
        speed = self._speed_wanted(particles, potential, params, pressure) if pressure.active else 0.0
        if speed <= 0.0:
            return
        number = self._row_pad
        if potential.uses_charge:
            # density_grid holds charge here; pressure acts on particles, so deposit |charge| separately
            if self._number is None:
                self._number = torch.zeros((self.grid.height, self.grid.width), device=self.device)
            n = particles.num_active
            self.kernels.deposit(particles.pos, particles.masses[:n].abs(), n, self._number, self.grid.cell_size,
                                 self.grid.width, particles.tile)
            number = self._number
        cell, sigma = self.grid.cell_size, self._smoothing_for(params, pressure, speed, dt)
        stride = smoothing_stride(sigma, self.grid.width, self.grid.height)
        if self._smooth_key != (sigma, stride):
            # Applied once per axis, so 1 / cell_size here turns counts per cell into a density per unit area
            self._smooth_weights = gaussian_weights(sigma, self.device, stride).div_(cell)
            self._smooth_key = sigma, stride
        self._smoothing = sigma * cell
        density = self.kernels.smooth(number, self.grid.width, self._smooth_weights, stride)
        self.gas = Gas(density, stride * cell, floor=PRESSURE_DENSITY_FLOOR / cell ** 2,
                       **self._gas_law(particles, potential, params, pressure, dt))

    def _follow_gas(self, particles, potential, params, pressure, dt):
        """update_gas without a new field: the density is only smoothed again if there is none or its smoothing length has
        changed, which the model, the sound speed and dt decide."""
        speed = self._speed_wanted(particles, potential, params, pressure) if pressure.active else 0.0
        if speed <= 0.0:
            self.gas = None
        elif self.gas is None or self._smoothing != self._smoothing_for(params, pressure, speed, dt) * self.grid.cell_size:
            self._deposit(particles)
            self.update_gas(particles, potential, params, pressure, dt)
        else:
            self.gas = self.gas._replace(**self._gas_law(particles, potential, params, pressure, dt))

    # ------------------------------------------------------------------ step

    def prepare(self, particles: ParticleStore, potential: Potential, params: ForceParams, pressure: Pressure, dt: float,
                recompute_field: bool = True,
                before_gather: Callable[["ParticleMeshSolver"], None] | None = None) -> None:
        """Everything of a step but the particle pass: the field, its strength and the gas. Moves no particle, so it is
        also what shows a change of the parameters while the simulation is paused. The arguments are those of step()."""
        if recompute_field or not self.field_valid or not self._kernel_is_current(potential):
            self.solve_field(particles, potential, params)
            if before_gather is not None:
                before_gather(self)
            self.update_gas(particles, potential, params, pressure, dt)
        else:
            self.strength = potential.strength(params, particles.live_count)
            self._follow_gas(particles, potential, params, pressure, dt)

    def step(self, particles: ParticleStore, potential: Potential, params: ForceParams, push: Push,
             pressure: Pressure = NO_PRESSURE, recompute_field: bool = True,
             before_gather: Callable[["ParticleMeshSolver"], None] | None = None,
             window: ViewWindow | None = None) -> torch.Tensor | None:
        """
        One Particle-Mesh step of a ParticleStore. push: the kick and drift (kernels.Push; its strength and use_charge are
        set here).
        1. Solve for the field, unless recompute_field is False and a field for this potential exists (opt-in
           multi-rate updates, AUDIT §8 F32).
        2. Call before_gather(solver), if given, once the fresh field is known (used for spawn orbit speeds).
        3. Add gas pressure, gather the accelerations at the particles, kick and drift.
        Returns the moved particles' splat counts for window (a ViewWindow) if the backend is fused, else None.
        """
        self.prepare(particles, potential, params, pressure, push.dt, recompute_field, before_gather)
        counts = self.kernels.advance(particles, self.phi_pad, self._row_pad, self.grid.cell_size,
                                      push._replace(strength=self.strength, use_charge=potential.uses_charge),
                                      self.gas, window)
        if self.kernels.fused:
            self.stamp_density(particles)
        else:
            self._density_key = None        # the particles moved on without the density
        return counts
