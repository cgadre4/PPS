"""
The scenes on offer, as a table: what each is called, the force, the parameters and the gas that it needs, how many
particles suit it and how it is best looked at. A new scene is a row here and a builder in scene_builders.
"""
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

import torch

from particle_mesh.physics import scene_builders as builders
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.outcome import Outcome, full
from particle_mesh.physics.registry import CALM_COUNT, calmer
from particle_mesh.physics.scene_builders import Builder, SceneArea


def _by_count(fixed: Mapping[str, float] | None = None, **scales: float) -> Callable[[int], Mapping[str, float]]:
    """Parameters that are these numbers divided by the number of particles, so that a scene moves as fast with any. fixed:
    others, which do not depend on it."""
    return lambda count: {**(fixed or {}), **{key: scale / max(count, 1) for key, scale in scales.items()}}


GRAVITY = 0.64e6            # G N: a million particles with the default G


def _balanced(sound: float, gravity: float, **fixed: float) -> Callable[[int], Mapping[str, float]]:
    """Gravity likewise, and the gas that holds a cloud of that size up with any number of particles. sound: its speed relative to
    sqrt(G N)."""
    return lambda count: {"sound_speed": sound / calmer(math.sqrt(max(count, 1) / CALM_COUNT)),
                          "gravity": gravity / max(count, 1), **fixed}


@dataclass(frozen=True)
class SceneSpec:
    key: str
    label: str
    help: str
    icon: str                                       # of ui.kit.icons
    build: Builder
    potential: str = "gravity"                      # a key of registry.POTENTIALS
    # By params.PARAMS key, for this many particles. All others of the engine get their defaults
    params: Callable[[int], Mapping[str, float]] = _by_count(gravity=GRAVITY)
    gas: str = "none"                               # a key of registry.GAS_MODELS
    counts: tuple[int, int] = (1_000_000, 100_000_000)      # a sensible number at the start, and the most
    nbody_count: int | None = 8_000                 # None: not with the exact solver
    span: float = 1.0                               # what the camera shows, relative to the start window
    color_by: str = "auto"                          # a key of render.color_modes.MODES, or "auto"
    palette: str | None = None                      # a name of render.palettes.PALETTES. None: the present one
    # Whether velocities and masses have nothing to do with the positions, within each disk or, if there are none, in the
    # whole scene. Then the positions alone can be sorted
    shuffled: bool = False


ATOMS = _by_count({"sigma": 40.0, "epsilon": 5000.0})


SCENES: Mapping[str, SceneSpec] = MappingProxyType({spec.key: spec for spec in (
    SceneSpec("two_disks", "Two galaxies", "Two turning galaxies fall past each other and tear out long tails", "disk",
              builders.two_disks, shuffled=True),
    SceneSpec("rectangle", "Even sheet", "Evenly spread and almost at rest: it falls together under its own weight", "density",
              builders.rectangle, shuffled=True),
    SceneSpec("spiral", "Spiral disk", "A galaxy with a dense core, whose two arms wind up as it turns", "swirl",
              builders.spiral, palette="Nebula"),
    SceneSpec("collapse", "Cold collapse", "Clumps at rest fall together, fly through each other and return", "attract",
              builders.collapse),
    SceneSpec("ring", "Ring", "A ring around a small core grows waves and throws arms inwards", "gravity", builders.ring,
              shuffled=True),
    SceneSpec("star_cloud", "Balanced gas cloud", "A slowly turning cloud whose pressure holds its own weight", "density",
              builders.star_cloud, params=_balanced(builders.CLOUD_SOUND, GRAVITY),
              gas="isothermal", counts=(4_000_000, 100_000_000), palette="Ice"),
    SceneSpec("charges", "Charges mix", "Turning arms of positive and negative charge fall into each other", "coulomb",
              builders.charges, potential="coulomb", params=_by_count(coulomb=GRAVITY), color_by="charge"),
    SceneSpec("plasma", "Hot plasma", "Streams of both charges pass through each other and bunch up", "coulomb",
              builders.plasma, potential="coulomb", params=_by_count(coulomb=4e6), color_by="charge"),
    SceneSpec("crystal", "Crystal and droplet", "A droplet of atoms hits a crystal at rest", "lj", builders.crystal,
              potential="lennard_jones", params=ATOMS, counts=(4000, 4000), nbody_count=4000,
              span=2.0, color_by="speed"),
    SceneSpec("melt", "Melting block", "One end of a crystal is hot: it melts and boils away", "lj", builders.melt,
              potential="lennard_jones", params=ATOMS, counts=(4000, 4000), nbody_count=4000,
              span=2.0, color_by="speed"),
    SceneSpec("springs", "Spring blobs", "Two turning blobs circle each other and fold themselves up", "spring", builders.springs,
              potential="harmonic", params=_by_count({"spring_k": 3.0, "gravity_range": 1500.0}), palette="Aurora"),
    SceneSpec("rain", "Gas under gravity", "A jet of gas falls on a star and splashes", "attract", builders.rain,
              params=_balanced(builders.STAR_SOUND, 2.0 * GRAVITY, polytropic_gamma=2.0),
              gas="polytropic", counts=(4_000_000, 100_000_000), nbody_count=None, span=2.6),
)})


def fitting_count(spec: SceneSpec, wanted: int, capacity: int, on_mesh: bool = True) -> int:
    """How many particles the scene gets if `wanted` are asked for. on_mesh: the solver has a field. 0: it cannot be shown with
    this one."""
    if not on_mesh and spec.nbody_count is None:
        return 0
    return max(0, min(wanted, capacity, spec.counts[1]))


def _wanted(engine, spec, count):
    if count is not None:
        return count
    return spec.counts[0] if engine.solver.has_field else spec.nbody_count or 0


def _refusal(engine, spec, count):
    """The Outcome if the scene cannot be shown, else None."""
    wanted = _wanted(engine, spec, count)
    if not engine.solver.has_field and spec.nbody_count is None:
        return Outcome(wanted, 0, f"{spec.label} needs the particle mesh")
    return None


def set_force(engine: SimulationEngine, potential: str, gas: str, params: Mapping[str, float]) -> list[str]:
    """Give an empty engine another force and gas, and every parameter of its own: those of params, and defaults for the
    others. Returns the keys of those that are beyond their configured range and were set to its end."""
    beyond = []
    for key, spec in engine.settings.params.items():
        if spec.owner == "engine":
            value = params.get(key, spec.default)
            if not math.isclose(engine.set_param(key, value), value, rel_tol=1e-6):
                beyond.append(key)
    engine.set_pressure_model(gas)
    if potential != engine.potential_type:
        engine.set_potential(potential)             # makes the kernel for these parameters
    else:
        engine.precompute_kernel()                  # whatever they were before: that kernel may still have been on its way
    return beyond


def fill_scene(engine: SimulationEngine, key: str, count: int | None = None, seed: int = 0) -> Outcome:
    """Replace the particles by those of a scene. Force, parameters and gas stay as they are: for a restart, for the start
    of the program with the user's settings, and for the tests, whose base scene is "rectangle"."""
    spec = SCENES[key]
    refusal = _refusal(engine, spec, count)
    if refusal is not None:
        return refusal
    wanted = _wanted(engine, spec, count)
    n = fitting_count(spec, wanted, engine.capacity(), engine.solver.has_field)
    engine.clear()
    potential, params = engine.potential, engine.force_params
    area = SceneArea(engine.universe_w / 2.0, engine.universe_h / 2.0,
                     min(engine.settings.width * spec.span, engine.universe_w),
                     min(engine.settings.height * spec.span, engine.universe_h), engine.universe_w, engine.universe_h,
                     potential, params, potential.strength(params, n), potential.speed_scale(params, n),
                     torch.Generator(engine.device).manual_seed(seed))
    disks = spec.build(engine.pos[:n], engine.vel[:n], engine.masses[:n], area)
    engine.num_active = n
    if engine.solver.has_field:             # in order from the start, or the first steps would take longer
        if spec.shuffled:
            for start, end in [(disk.start, disk.end) for disk in disks] or [(0, n)]:
                engine.particles.sort_new(start, end)
        else:
            engine.particles.sort()
    engine.orbits.disks.extend(disks)
    if n < wanted:
        most = f"{spec.label} has {n:,} particles at most" if n == spec.counts[1] else full(n, engine.capacity())
        return Outcome(wanted, n, most)
    return Outcome(wanted, n)


def load_scene(engine: SimulationEngine, key: str, count: int | None = None, seed: int = 0) -> Outcome:
    """Replace everything by a scene: force, parameters, gas, particles. The same seed gives the same particles on the same
    device. One edit: the caller records it for undo. Sets force, parameters and gas, then calls fill_scene."""
    spec = SCENES[key]
    refusal = _refusal(engine, spec, count)
    if refusal is not None:
        return refusal
    engine.clear()
    n = fitting_count(spec, _wanted(engine, spec, count), engine.capacity(), engine.solver.has_field)
    set_force(engine, spec.potential, spec.gas, spec.params(n))
    return fill_scene(engine, key, count, seed)
