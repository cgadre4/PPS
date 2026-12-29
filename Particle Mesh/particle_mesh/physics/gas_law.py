"""
What keeps a gas stable: how far its density is smoothed, and how fast its sound may be.
"""
import math
from typing import NamedTuple

from particle_mesh.geometry import GridSpec
from particle_mesh.physics.registry import GAS_MODELS, ForceParams, Pressure

# The density is smoothed over at least this many times the distance that sound travels in a step. With less, small waves
# grow from step to step until the gas blows itself apart. A polytropic gas gets room for denser places, where its sound
# is faster
SOUND_STEPS = 1.5
POLYTROPIC_ROOM = 1.5
MAX_SMOOTHING = 12.0            # cells: from here on the sound speed is limited instead
# The density at which a polytropic gas has the sound speed that was asked for, times the mean density of the world. About
# that of the start scene
REFERENCE_DENSITY = 8.0


class GasLaw(NamedTuple):
    """The scalars of a kernels.interface.Gas."""
    strength: float
    gamma: float
    reference: float
    cap: float


def smoothing_for(params: ForceParams, pressure: Pressure, speed: float, dt: float, cell: float) -> float:
    """The smoothing length of a gas with this sound speed, in cells. In steps of a quarter octave, because the speed
    follows the number of particles and every length has weights of its own."""
    room = POLYTROPIC_ROOM if GAS_MODELS[pressure.model].uses_gamma else 1.0
    wanted = max(params.softening_length, cell, SOUND_STEPS * room * speed * dt) / cell
    return min(2.0 ** (math.ceil(4.0 * math.log2(wanted) - 1e-6) / 4.0), MAX_SMOOTHING)


def gas_law(pressure: Pressure, wanted: float, smoothing: float, dt: float, count: int, grid: GridSpec) -> tuple[GasLaw, float]:
    """(the law, the sound speed that is used) for the one that is wanted and a smoothing length in world units, which limits
    it. count: particles on the grid."""
    limit = smoothing / (SOUND_STEPS * dt) if dt > 0.0 else math.inf
    used = min(wanted, limit)
    # Where a polytropic gas is denser its sound is faster, by sqrt(gamma * cap) at most: up to the limit
    return GasLaw(used * used, pressure.exponent, REFERENCE_DENSITY * max(count, 1) / (grid.world_w * grid.world_h),
                  max(1.0, (limit / used) ** 2) / pressure.exponent), used
