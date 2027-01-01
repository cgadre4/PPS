"""
The gas: the smoothed density of the particles, what keeps it stable (how far it is smoothed, and how fast its sound may be)
and, from these, the kernels.interface.Gas of a step.
"""
import math
from collections.abc import Callable
from typing import NamedTuple

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.grid_ops import gaussian_weights, smoothing_stride
from particle_mesh.kernels.interface import Gas, ParticleKernels
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.registry import GAS_MODELS, ForceParams, Potential, Pressure

# The density is smoothed over at least this many times the distance that sound travels in a step. With less, small waves
# grow from step to step until the gas blows itself apart. A polytropic gas gets room for denser places, where its sound
# is faster
SOUND_STEPS = 1.5
POLYTROPIC_ROOM = 1.5
MIN_SMOOTHING = 4.6             # world units, so that a gas is the same on every mesh. Below, the finest one needs all its cells
MAX_SMOOTHING = 12.0            # cells: from here on the sound speed is limited instead
# Orbit speeds are set against a pressure that is smoothed this many times as far. With about one particle per cell the noise
# of the other one is as strong as gravity: every second particle would start too slow, and the disk would shrink by a third
ORBIT_SMOOTHING = 4.0
# The density of a polytropic gas at which it has the sound speed that was asked for is the one that its particles have on
# average. It follows them with this time constant, in simulated seconds, and is measured in every so many-th solve: that takes
# 0.2 ms with 8192^2 cells
REFERENCE_SECONDS = 0.5
REFERENCE_EVERY = 4
# The pressure is divided by a density of at least this part of what a single particle is smoothed to, in its middle. So it
# belongs to a particle and not to a cell, and a scene has the same gas on every mesh
FLOOR = 0.5
# Next to a wall, smoothing finds less gas than there is, because none is behind it, and the pressure would press the rest against
# the wall. So the density is divided by what an even gas would get there, but along each axis by this at least
LEAST_SHARE = 0.05


class GasLaw(NamedTuple):
    """The scalars of a kernels.interface.Gas that depend on the time step."""
    strength: float
    gamma: float
    cap: float


def smoothing_for(params: ForceParams, pressure: Pressure, speed: float, dt: float, cell: float) -> float:
    """The smoothing length of a gas with this sound speed, in cells. In steps of a quarter octave, because the speed
    follows the number of particles and every length has weights of its own."""
    room = POLYTROPIC_ROOM if GAS_MODELS[pressure.model].uses_gamma else 1.0
    wanted = max(params.softening_length, MIN_SMOOTHING, cell, SOUND_STEPS * room * speed * dt) / cell
    return min(2.0 ** (math.ceil(4.0 * math.log2(wanted) - 1e-6) / 4.0), MAX_SMOOTHING)


def gas_law(pressure: Pressure, wanted: float, smoothing: float, dt: float) -> tuple[GasLaw, float]:
    """(the law, the sound speed that is used) for the one that is wanted and a smoothing length in world units, which limits
    it."""
    limit = smoothing / (SOUND_STEPS * dt) if dt > 0.0 else math.inf
    used = min(wanted, limit)
    # Where a polytropic gas is denser its sound is faster, by sqrt(gamma * cap) at most: up to the limit
    return GasLaw(used * used, pressure.exponent, max(1.0, (limit / used) ** 2) / pressure.exponent), used


def within(count: int, cell: float, low: float, high: float, smoothing: float, device: torch.device) -> torch.Tensor:
    """What is left of 1 between two walls and 0 elsewhere when it is smoothed like the density, in the middle of each of so many
    cells. LEAST_SHARE at least. Computed on the device, which nothing waits for."""
    x = (torch.arange(count, dtype=torch.float64, device=device) + 0.5) * cell
    far = math.sqrt(2.0) * smoothing
    return (0.5 * (torch.erf((x - low) / far) - torch.erf((x - high) / far))).clamp_(min=LEAST_SHARE).to(torch.float32)


class GasGrid:
    """The gas on a particle mesh, one step's after the other's."""

    def __init__(self, grid: GridSpec, device: torch.device, kernels: ParticleKernels):
        self.grid = grid
        self.device = device
        self.kernels = kernels
        self.gas: Gas | None = None         # while pressure is on; kept by steps without a solve
        self.smoothing = 0.0                # smoothing length of self.gas, in world units
        self.sound_speed = (0.0, 0.0)       # in the last step, in world units: (used, asked for)
        self.dt = 0.0                       # of the last step
        self._number = None                 # Coulomb: |charge| deposit, on first use (the solver's density holds the charge)
        self._count = None                  # what self.gas was smoothed from: _number or the solver's density
        self._weights: dict[tuple[float, int], torch.Tensor] = {}       # by (standard deviation in cells, stride)
        self._box: tuple[float, float, float, float] | None = None      # ParticleStore.box
        self._shares: dict[tuple, tuple[torch.Tensor, torch.Tensor]] = {}       # by (_box, standard deviation, stride)
        self._reference = None              # a 0-dim tensor, so nobody waits for it. None: take the first one as it is
        self._since, self._seconds = 0, 0.0             # solves and simulated time since it was measured

    def forget(self) -> None:
        """The particles are other ones: the density that they had on average means nothing any more."""
        self._reference = None

    @staticmethod
    def speed_wanted(particles: ParticleStore, potential: Potential, params: ForceParams, pressure: Pressure) -> float:
        """In world units. 0: there is no gas."""
        return potential.sound(params, pressure.sound_speed, particles.live_count) if pressure.active else 0.0

    def _law(self, pressure, wanted, dt):
        """The scalars for the present smoothing length, which limits the sound speed. Sets sound_speed."""
        law, used = gas_law(pressure, wanted, self.smoothing, dt)
        self.sound_speed = used, wanted
        return law._asdict()

    def _smooth(self, sigma):
        """The density that _count gives with this smoothing length in cells, and the stride of its grid."""
        grid = self.grid
        key = sigma, stride = sigma, smoothing_stride(sigma, grid.width, grid.height)
        if key not in self._weights:
            if len(self._weights) >= 4:     # a slider that moves leaves many behind
                self._weights.clear()
            # Applied once per axis, so 1 / cell_size here turns counts per cell into a density per unit area
            self._weights[key] = gaussian_weights(sigma, self.device, stride).div_(grid.cell_size)
        density = self.kernels.smooth(self._count, grid.width, self._weights[key], stride)
        if self._box is not None:
            across, up = self._behind_walls(sigma, stride)
            density.mul_(up).mul_(across)
        return density, stride

    def _behind_walls(self, sigma, stride):
        """What the columns and the rows of the smoothed density have to be multiplied by, so that an even gas in the box is even
        up to the walls. Beyond them it goes on for a while."""
        key, grid = (self._box, sigma, stride), self.grid
        if key not in self._shares:
            if len(self._shares) >= 2:      # one for the gas and one for the orbits. Walls on their way leave many behind
                self._shares.clear()
            cell, smoothing, (left, bottom, right, top) = stride * grid.cell_size, sigma * grid.cell_size, self._box
            self._shares[key] = (1.0 / within(grid.width // stride, cell, left, right, smoothing, self.device),
                                 1.0 / within(grid.height // stride, cell, bottom, top, smoothing, self.device)[:, None])
        return self._shares[key]

    def measure(self, particles: ParticleStore, potential: Potential, params: ForceParams, pressure: Pressure, dt: float,
                density: torch.Tensor) -> None:
        """
        Set self.gas for the particles as they are now and a step of dt: their number density, smoothed with a Gaussian
        in real space, with zeros around the mesh, so that mass near one edge never leaks onto the other. A long smoothing
        length gets a coarser grid. density: their deposit, laid out as for ParticleKernels.deposit.
        """
        self.gas = self._count = None       # release the previous density before the next one is allocated
        self._box = particles.box
        speed = self.speed_wanted(particles, potential, params, pressure)
        if speed <= 0.0:
            self._reference = None
            return
        grid, cell, self._count = self.grid, self.grid.cell_size, density
        if potential.uses_charge:
            # density holds charge here; pressure acts on particles, so deposit |charge| separately
            if self._number is None:
                self._number = torch.zeros((grid.height, grid.width), device=self.device)
            n, self._count = particles.num_active, self._number
            self.kernels.deposit(particles.pos, particles.masses[:n].abs(), n, self._count, cell, grid.width, particles.tile)
        sigma = smoothing_for(params, pressure, speed, dt, cell)
        if pressure.exponent == 1.0 or self.smoothing != sigma * cell:
            self._reference = None          # not in use, or that of the same particles smoothed otherwise
        self.smoothing, self.dt = sigma * cell, dt
        density, stride = self._smooth(sigma)
        reference = 1.0
        if pressure.exponent != 1.0:        # an isothermal gas has no use for it
            reference = self._follow_reference(density, (stride * cell) ** 2, particles.live_count, dt)
        self.gas = Gas(density, stride * cell, floor=FLOOR / (4.0 * math.pi * self.smoothing ** 2), reference=reference,
                       **self._law(pressure, speed, dt))

    def for_orbits(self) -> Gas | None:
        """The gas of the last measure(), free of the noise of single particles, to set orbit speeds against."""
        if self.gas is None:
            return None
        density, stride = self._smooth(min(ORBIT_SMOOTHING * self.smoothing / self.grid.cell_size, MAX_SMOOTHING))
        return self.gas._replace(density=density, cell_size=stride * self.grid.cell_size)

    def _follow_reference(self, density, area, count, dt):
        """The mean density at the particles, sum(rho^2) / sum(rho). area: of a cell."""
        self._since, self._seconds = self._since + 1, self._seconds + dt
        if self._reference is None or self._since >= REFERENCE_EVERY:
            flat = density.view(-1)
            now = (torch.dot(flat, flat) * (area / max(count, 1))).clamp_(min=1e-30)
            # The time since the last look counts, whatever the steps were
            self._reference = now if self._reference is None else torch.lerp(
                self._reference, now, -math.expm1(-self._seconds / REFERENCE_SECONDS))
            self._since, self._seconds = 0, 0.0
        return self._reference

    def follow(self, particles: ParticleStore, potential: Potential, params: ForceParams, pressure: Pressure, dt: float,
               deposit: Callable[[], torch.Tensor]) -> None:
        """measure() without a new field: the density is only smoothed again if there is none or its smoothing length has
        changed, which the model, the sound speed and dt decide. deposit: makes sure of the density and returns it."""
        cell, speed = self.grid.cell_size, self.speed_wanted(particles, potential, params, pressure)
        if speed <= 0.0:
            self.gas = None
        elif (self.gas is None or self.smoothing != smoothing_for(params, pressure, speed, dt, cell) * cell
              or (pressure.exponent != 1.0 and self._reference is None)):
            self.measure(particles, potential, params, pressure, dt, deposit())
        else:
            self.gas = self.gas._replace(**self._law(pressure, speed, dt))
