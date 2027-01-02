"""
The interactions that can be selected, as a table: the force law of each and everything the rest of the program wants to
know about it. The solvers, the engine, the renderers and the cards ask the table and test for no names. A new potential
is a new row, plus a branch in taichi_nbody.nbody_accel_kernel if none of the existing ones fits, and an icon of
ui.kit.icons if none of those does. One that only acts between neighbours (`near`) has its law in kernels.taichi_near.
"""
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

import torch

from particle_mesh.kernels.interface import LJ_CORE, SpringLaw


class ForceParams(NamedTuple):
    """Everything a force law depends on. There are no defaults, so that a forgotten value cannot go unnoticed."""
    gravity: float
    coulomb: float
    epsilon: float
    sigma: float
    softening_length: float
    force_range: float              # screening range; math.inf: no screening
    springs: SpringLaw | None       # None: of no interest, for what is made for a force through a field

    def unit(self) -> "ForceParams":
        """With all strengths 1, and without what is for neighbours only."""
        return self._replace(gravity=1.0, coulomb=1.0, epsilon=1.0, springs=None)


# A gas under gravity has as much sound as CALM_COUNT particles ask for, relative to its speeds. With more of them everything
# is faster and more happens in the same time: a scene of 16 million would lose 4 % of its gas in six seconds
CALM_COUNT = 1_000_000


def calmer(faster: float) -> float:
    """The part of its sound speed that a gas keeps when its scene is this many times as fast as with CALM_COUNT particles."""
    return min(1.0, faster ** (-1.0 / 3.0))


@dataclass(frozen=True)
class Potential:
    key: str
    label: str
    help: str
    icon: str                                       # of ui.kit.icons
    # Radial acceleration a(params, d) of a target towards a unit source at distance d (positive = pulled towards it).
    # Both solvers use it, the PM one through its kernel, so they agree by construction. None: it is `near`
    attraction: Callable[[ForceParams, torch.Tensor], torch.Tensor] | None
    # The scalar in front of the force law for this many particles, applied to the field of the unit-strength law:
    # changing it needs no kernel rebuild
    strength: Callable[[ForceParams, int], float]
    taichi_kind: int | None                         # the branch of taichi_nbody.nbody_accel_kernel with the same law
    params: tuple[str, ...]                         # its own params.PARAMS: see all_params
    thermal_speed: Callable[[ForceParams, int], float]  # rms speed of newly painted particles, at spawn velocity 1
    speed_scale: Callable[[ForceParams, int], float]    # a typical speed of a scene of this many particles
    uses_charge: bool = False       # the masses are charges of +1 and -1
    signed: bool = False            # the potential of a scene lies on both sides of zero, and its sign means something
    crowded: bool = False           # divide the force by potentials.Crowding
    # Its particles are painted on a lattice and keep their distance: a part of them is not the same scene, and no pin is for them
    lattice: bool = False
    near: bool = False              # only acts between neighbours, without a field: physics.near
    deconvolve: bool = True         # undo the smoothing of deposit and gather (PotentialsManager.deconvolve)
    inner_mass_only: bool = False   # of a round body only the mass nearer to its middle acts, and all of it as from there
    orbits: bool = False            # painted disks turn at the circular speed, times the spawn velocity
    grain: Callable[[ForceParams], float] = lambda params: 0.0      # how large a particle looks, in world units. 0: a point

    def shape(self, params: ForceParams) -> ForceParams:
        """What the Fourier kernel is built from: params with all strengths, and sigma if the law has none, set to 1. A
        kernel is up to date as long as this has not changed."""
        return params.unit() if "sigma" in self.params else params.unit()._replace(sigma=1.0)

    @property
    def all_params(self) -> tuple[str, ...]:
        """Those that mean something while this is the force, in the order in which they are shown."""
        return (*self.params, *(key for key in COMMON_PARAMS if not (self.near and key in _OF_A_FIELD)))

    def sound(self, params: ForceParams, sound_speed: float, count: int) -> float:
        """The sound speed of a gas of this many particles in world units. sound_speed: relative to the typical speed."""
        typical = self.speed_scale(params, count)
        return sound_speed * typical * calmer(typical / self.speed_scale(params, CALM_COUNT)) if typical > 0.0 else 0.0


def _softened(params, d):
    """(Plummer-softened distance r = sqrt(d^2 + eps^2), factor exp(-r / range) of the force range)."""
    r = torch.sqrt(d * d + params.softening_length ** 2)
    return r, torch.exp(-r / params.force_range)


def _inverse_distance(constant, params, d):
    r, screen = _softened(params, d)
    return constant * screen * d / (r * r)          # |a| = G m / r: the 2D law


def _lennard_jones(params, d):
    """Linear in epsilon. Within LJ_CORE sigma the force stays what it is there."""
    r, screen = _softened(params, d)
    rf = r.clamp(min=LJ_CORE * params.sigma)
    s6 = (params.sigma / rf) ** 6
    return -24.0 * params.epsilon / rf * (2.0 * s6 * s6 - s6) * screen * d / r


# An atom of Lennard-Jones needs so many cells of the mesh. With half of them the mesh adds a third to the energy of a crystal
# within 480 steps
FINE_ATOMS = 20.0


def _table(*rows):
    return MappingProxyType({row.key: row for row in rows})


# For the help of those whose force is that of a point in a plane
FLAT = ". It falls with 1/r, the law in two dimensions, not with 1/r² as in space"

# In the order in which they are shown
POTENTIALS: Mapping[str, Potential] = _table(
    Potential(
        "gravity", "Gravity", "Every particle attracts every other one, as stars do" + FLAT, "gravity",
        attraction=lambda p, d: _inverse_distance(p.gravity, p, d),
        strength=lambda p, n: p.gravity,
        taichi_kind=0, params=("gravity",), orbits=True, inner_mass_only=True,
        thermal_speed=lambda p, n: 0.0,
        speed_scale=lambda p, n: math.sqrt(p.gravity * n)),
    Potential(
        "lennard_jones", "Lennard-Jones", "Atoms: they attract each other and repel when they touch", "lj",
        attraction=_lennard_jones,
        strength=lambda p, n: p.epsilon,
        # Its sampled kernel has a huge, steep core, and the boosted high frequencies would ring that out past sigma: on
        # a 2048^2 mesh with cells of 4 the attractive tail turned repulsive, and the force at 2 sigma was ~10x too strong
        taichi_kind=2, params=("epsilon", "sigma", "temperature"), crowded=True, lattice=True, signed=True,
        deconvolve=False,
        grain=lambda p: p.sigma,
        thermal_speed=lambda p, n: 0.3 * math.sqrt(p.epsilon),
        speed_scale=lambda p, n: math.sqrt(p.epsilon)),
    Potential(
        "springs", "Springs", "Soft bodies: springs join neighbours. Blobs that touch can stick, or break apart", "spring",
        attraction=None, strength=lambda p, n: 1.0, taichi_kind=None,
        params=("stiffness", "spring_damping", "spring_reach", "stickiness", "spacing"), lattice=True, near=True,
        grain=lambda p: p.springs.spacing,
        thermal_speed=lambda p, n: 0.0,
        speed_scale=lambda p, n: 0.5 * p.springs.spacing * math.sqrt(p.springs.stiffness)),     # half the speed of sound
    Potential(
        "coulomb", "Coulomb", "Electric charges: equal ones repel, opposite ones attract each other" + FLAT, "coulomb",
        attraction=lambda p, d: _inverse_distance(-p.coulomb, p, d),    # the solvers multiply by the target's charge
        strength=lambda p, n: p.coulomb,
        taichi_kind=1, params=("coulomb",), uses_charge=True, signed=True, inner_mass_only=True,
        thermal_speed=lambda p, n: 0.1 * math.sqrt(p.coulomb * n),
        speed_scale=lambda p, n: math.sqrt(p.coulomb * n)),
)


# What they have besides their own `params`, and which of that only means something for a field
COMMON_PARAMS = ("gravity_range", "softening_length", "friction")
_OF_A_FIELD = "gravity_range", "softening_length"
# What the brush paints under a potential that uses charges: all positive, all negative, or each at random
CHARGES = ("+", "-", "mixed")


class LatticeKind(NamedTuple):
    key: str
    label: str
    help: str


# How a body of springs can be laid: engine.lattice
LATTICES: Mapping[str, LatticeKind] = _table(
    LatticeKind("hexagonal", "Hexagonal", "The next blobs are laid so that each particle has six neighbours"),
    LatticeKind("square", "Square", "The next blobs are laid in rows and columns. Springs across the corners keep them square"),
)


@dataclass(frozen=True)
class GasModel:
    key: str
    label: str
    help: str
    uses_gamma: bool = False
    wants_order: bool = False       # SORT_INTERVAL_GAS is for it: 1.4 ms per frame less at 100 million (AUDIT §17)


GAS_MODELS: Mapping[str, GasModel] = _table(
    GasModel("none", "None", "Cold dust: particles pass through each other"),
    GasModel("isothermal", "Isothermal", "The gas keeps its temperature: pressure grows with the density",
             wants_order=True),
    GasModel("polytropic", "Polytropic", "The gas heats up when it is compressed: pressure grows faster than the density",
             uses_gamma=True),
)


class Pressure(NamedTuple):
    """Gas pressure settings. model: a key of GAS_MODELS. sound_speed: in units of the scene's typical speed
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

    @property
    def wants_order(self) -> bool:
        """Whether more frequent sorts pay (sorting.SortSchedule)."""
        return self.active and GAS_MODELS[self.model].wants_order
