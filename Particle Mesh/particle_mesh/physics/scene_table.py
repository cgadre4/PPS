"""
The scenes on offer, as a table: what each is called, the force, the parameters and the gas that it needs, how many
particles suit it and how it is best looked at. A new scene is a row here and a builder in scene_builders or
bound_scenes.
"""
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import TYPE_CHECKING, NamedTuple

import torch

from particle_mesh.kernels.interface import ROW_HEIGHT
from particle_mesh.physics import bound_scenes
from particle_mesh.physics import scene_builders as builders
from particle_mesh.physics.lattice import lay
from particle_mesh.physics.outcome import Outcome, full
from particle_mesh.physics.registry import CALM_COUNT, FINE_ATOMS, POTENTIALS, calmer
from particle_mesh.physics.scene_builders import Builder, SceneArea
from particle_mesh.physics.spawner import LJ_DISTANCE

if TYPE_CHECKING:
    from particle_mesh.physics.engine import SimulationEngine
    from particle_mesh.physics.solver import Solver

# The number of particles by scene and by the size of a cell of the mesh (None: there is no mesh) -> parameters by
# params.PARAMS key
SceneParams = Callable[[int, float | None], Mapping[str, float]]


def _by_count(fixed: Mapping[str, float] | None = None, **scales: float) -> SceneParams:
    """Parameters that are these numbers divided by the number of particles, so that a scene moves as fast with any. fixed:
    others, which do not depend on it."""
    return lambda count, cell: {**(fixed or {}), **{key: scale / max(count, 1) for key, scale in scales.items()}}


GRAVITY = 0.64e6            # G N: a million particles with the default G


def _balanced(sound: float, gravity: float, **fixed: float) -> SceneParams:
    """Gravity likewise, and the gas that holds a cloud of that size up with any number of particles. sound: its speed relative to
    sqrt(G N)."""
    return lambda count, cell: {"sound_speed": sound / calmer(math.sqrt(max(count, 1) / CALM_COUNT)),
                                "gravity": gravity / max(count, 1), **fixed}


@dataclass(frozen=True)
class SceneSpec:
    key: str
    label: str
    help: str
    icon: str                                       # of ui.kit.icons
    build: Builder
    potential: str = "gravity"                      # a key of registry.POTENTIALS
    params: SceneParams = _by_count(gravity=GRAVITY)       # all others of the engine get their defaults
    gas: str = "none"                               # a key of registry.GAS_MODELS
    counts: tuple[int, int] = (1_000_000, 100_000_000)      # a sensible number at the start, and the most
    nbody_count: int | None = 8_000                 # None: not with the exact solver
    suits: Callable[[float], int] | None = None     # instead of counts[0], if that depends on the size of a cell of the mesh
    span: float = 1.0                               # where the particles may be, relative to the start window
    walls: bool = False                             # whether it begins with walls around it: box.Box
    color_by: str = "auto"                          # a key of render.color_modes.MODES, or "auto"
    palette: str | None = None                      # a name of render.palettes.PALETTES. None: the user's
    # Whether velocities and masses have nothing to do with the positions, within each disk or, if there are none, in the
    # whole scene. Then the positions alone can be sorted
    shuffled: bool = False
    # How much of the world it takes, (width, height), around the middle, in a window of this width and height. world: the
    # geometric mean of the world's own. None: as much as span says
    takes: Callable[[float, float, float], tuple[float, float]] | None = None

    def extent(self, width: float, height: float, world: float) -> tuple[float, float]:
        """How much of the world the camera is to show, in a window of this size."""
        return self.takes(width, height, world) if self.takes else (width * self.span, height * self.span)


# Atoms as large as the crystal of the scenes allows, up to twice the default. The mesh has to have FINE_ATOMS cells for each
# (registry), or it heats them
CRYSTAL = 4000              # atoms of the default size


def _atom_size(cell):
    return 40.0 if cell is None else min(80.0, max(40.0, FINE_ATOMS * cell))


def _atoms(count, cell):
    """The crystal is no larger than one of CRYSTAL small atoms."""
    return {"sigma": max(40.0, min(_atom_size(cell), 40.0 * math.sqrt(CRYSTAL / max(count, 1)))), "epsilon": 5000.0}


def _atoms_for(cell):
    return round(CRYSTAL * (40.0 / _atom_size(cell)) ** 2)


# The area of these crystals. Larger atoms are fewer, so it is always the same
CRYSTAL_AREA = CRYSTAL * (40.0 * LJ_DISTANCE) ** 2 * ROW_HEIGHT


# The blobs of springs: particles, and what they are like
BLOBS = 12_000
BLOB_SPRINGS = {"stiffness": 20_000.0, "spacing": 12.0}

SCENES: Mapping[str, SceneSpec] = MappingProxyType({spec.key: spec for spec in (
    SceneSpec("two_disks", "Two galaxies", "Two turning galaxies fall past each other and tear out long tails", "galaxies",
              builders.two_disks, shuffled=True, takes=builders.two_disks_extent),
    SceneSpec("rectangle", "Even sheet", "Evenly spread and almost at rest: it falls together under its own weight", "sheet",
              builders.rectangle, shuffled=True),
    SceneSpec("spiral", "Spiral disk", "A galaxy with a dense core, whose two arms wind up as it turns", "disk",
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
    SceneSpec("plasma", "Hot plasma", "Streams of both charges pass through each other and bunch up", "arrows",
              builders.plasma, potential="coulomb", params=_by_count(coulomb=4e6), color_by="charge"),
    SceneSpec("crystal", "Crystal and droplet", "A droplet of atoms hits a crystal at rest. A coarse mesh heats it", "lj",
              bound_scenes.crystal, potential="lennard_jones", params=_atoms, counts=(CRYSTAL, CRYSTAL),
              nbody_count=CRYSTAL, suits=_atoms_for, span=2.0, color_by="speed",
              takes=lambda width, height, world: bound_scenes.crystal_extent(CRYSTAL_AREA)),
    SceneSpec("melt", "Melting block", "One end of a crystal is hot and boils away. A coarse mesh heats all of it", "repel",
              bound_scenes.melt, potential="lennard_jones", params=_atoms, counts=(CRYSTAL, CRYSTAL),
              nbody_count=CRYSTAL, suits=_atoms_for, span=2.0, walls=True, color_by="speed",
              takes=lambda width, height, world: bound_scenes.melt_extent(CRYSTAL_AREA)),
    SceneSpec("springs", "Spring blobs", "Soft bodies run into each other: they stick, and pieces fly off", "spring",
              bound_scenes.springs, potential="springs", params=lambda count, cell: BLOB_SPRINGS, counts=(BLOBS, BLOBS),
              nbody_count=BLOBS, suits=lambda cell: BLOBS, span=2.0, color_by="speed", palette="Aurora",
              takes=lambda width, height, world: bound_scenes.springs_extent(BLOBS, BLOB_SPRINGS["spacing"])),
    SceneSpec("rain", "Gas under gravity", "A jet of gas falls on a star and splashes", "throw", builders.rain,
              params=_balanced(builders.STAR_SOUND, 2.0 * GRAVITY, polytropic_gamma=2.0),
              gas="polytropic", counts=(4_000_000, 100_000_000), nbody_count=None, span=2.6,
              takes=builders.rain_extent, color_by="speed", palette="Ice"),
)})


# The numbers of particles that the user can choose from, by Solver.key
COUNTS: Mapping[str, tuple[int, ...]] = MappingProxyType({
    "pm": (1_000_000, 4_000_000, 16_000_000, 50_000_000, 100_000_000), "nbody": (2_000, 4_000, 8_000, 16_000, 25_000)})


class SceneChoice(NamedTuple):
    """A scene that has been chosen: the same choice gives the same particles on the same device."""
    key: str                # of SCENES
    count: int              # particles, or as many as fit
    seed: int = 0
    own: int = 0            # the number of a scene that the user has made since then. 0: it is as it was built


def refusal(solver: "Solver", spec: SceneSpec) -> str:
    """Why this solver cannot show the scene. "": it can."""
    return f"{spec.label} needs the particle mesh" if not solver.has_field and spec.nbody_count is None else ""


def suggested_count(engine: "SimulationEngine", spec: SceneSpec) -> int:
    """A sensible number of particles."""
    room = engine.capacity(spec.potential)
    if not engine.solver.has_field:
        return min(spec.nbody_count or 0, room)
    return min(spec.suits(engine.grid.cell_size) if spec.suits else spec.counts[0], room)


def count_for(engine: "SimulationEngine", spec: SceneSpec, chosen: int) -> int:
    """The number of particles of a scene if the user has chosen this one, or 0: none. Atoms have a number of their own."""
    return suggested_count(engine, spec) if spec.suits or chosen not in counts_on_offer(engine.solver) else chosen


def counts_on_offer(solver: "Solver") -> tuple[int, ...]:
    """Those of COUNTS that fit."""
    return tuple(count for count in COUNTS[solver.key] if count <= solver.capacity)


def scene_for(potential: str, solver: "Solver") -> SceneSpec:
    """The scene to offer for a force: the first one that has it."""
    return next(spec for spec in SCENES.values() if spec.potential == potential and not refusal(solver, spec))


def _fitting_count(engine, spec, wanted, force):
    """force: with which it is to be shown."""
    return max(0, min(wanted, engine.capacity(force), spec.counts[1]))


def set_force(engine: "SimulationEngine", potential: str, gas: str, params: Mapping[str, float]) -> list[str]:
    """Give an empty engine another force and gas, if it has any then, and every parameter of its own: those of params, and
    defaults for the others. Returns the keys of those that are beyond their configured range and were set to its end."""
    beyond = []
    for key, spec in engine.settings.params.items():
        if spec.owner == "engine":
            value = params.get(key, spec.default)
            if not math.isclose(engine.set_param(key, value), value, rel_tol=1e-6):
                beyond.append(key)
    if potential != engine.potential_type:
        engine.set_potential(potential)             # makes the kernel for these parameters
    else:
        engine.precompute_kernel()                  # whatever they were before: that kernel may still have been on its way
    engine.set_pressure_model(gas if engine.has_gas else "none")
    return beyond


def fill_scene(engine: "SimulationEngine", choice: SceneChoice) -> Outcome:
    """Replace the particles by those of a scene, and only them. Force, parameters, gas and walls stay as they are: for a restart,
    for the start of the program with the user's settings, and for the tests, whose base scene is "rectangle". With springs a
    scene of another force becomes one body (lattice.lay)."""
    spec = _spec(choice)
    if reason := refusal(engine.solver, spec):
        return Outcome(choice.count, 0, reason)
    near = POTENTIALS[spec.potential].near
    laid = engine.potential.near and not near
    # What becomes one body may have more particles before: each is only asked for the place that it is at
    n = _fitting_count(engine, spec, choice.count, spec.potential if laid else engine.potential_type)
    wide = near and engine.potential.near and n > (most := bound_scenes.most_springs(
        engine.spacing, engine.universe_w, engine.universe_h))
    if wide:
        n = most
    engine.clear()
    engine.scene = choice._replace(own=0)           # or a restart would keep it
    potential, params, ties = engine.potential, engine.force_params, engine.particles.ties
    area = SceneArea(engine.universe_w / 2.0, engine.universe_h / 2.0,
                     min(engine.settings.width * spec.span, engine.universe_w),
                     min(engine.settings.height * spec.span, engine.universe_h), engine.universe_w, engine.universe_h,
                     potential, params, potential.strength(params, n), potential.speed_scale(params, n), n,
                     torch.Generator(engine.device).manual_seed(choice.seed), None if ties is None or laid else ties[:n],
                     engine.editor.new_body if ties is not None else lambda: 1)
    disks = spec.build(engine.pos[:n], engine.vel[:n], engine.masses[:n], area)
    engine.num_active = n
    if laid:
        lay(engine, engine.pos[:n])
        disks = []
    if engine.solver.has_field:             # in order from the start, or the first steps would take longer
        if spec.shuffled and not laid:
            for start, end in [(disk.start, disk.end) for disk in disks] or [(0, n)]:
                engine.particles.sort_new(start, end)
        else:
            engine.particles.sort()
    engine.orbits.disks.extend(disks)
    engine.sorting.restart(engine.step_count)
    engine.box.enclose(engine)
    if laid:
        return Outcome(engine.num_active, engine.num_active)
    if wide:
        return Outcome(choice.count, n, f"With a spacing of {engine.spacing:g} there is only room for {n:,} particles")
    if n < choice.count:
        most = f"{spec.label} has {n:,} particles at most" if n == spec.counts[1] else full(n, engine.capacity())
        return Outcome(choice.count, n, most)
    return Outcome(choice.count, n)


def load_scene(engine: "SimulationEngine", choice: SceneChoice, keep_walls: bool = False) -> Outcome:
    """Replace everything by a scene: force, parameters, gas, walls, particles; the time starts again. One edit: the caller
    records it for undo. keep_walls: it gets the walls that there are now, whether it has some or not."""
    spec = _spec(choice)
    if reason := refusal(engine.solver, spec):
        return Outcome(choice.count, 0, reason)
    engine.clear()
    engine.walls, walls = spec.walls or keep_walls, (engine.box_size, engine.wall_bounce)
    set_force(engine, spec.potential, spec.gas, spec.params(
        _fitting_count(engine, spec, choice.count, spec.potential), engine.grid.cell_size if engine.solver.has_field else None))
    if keep_walls:
        engine.box_size, engine.wall_bounce = walls
    return fill_scene(engine, choice)


def start_scene(engine: "SimulationEngine", choice: SceneChoice) -> Outcome:
    """What the program begins with: with the configured parameters, unless the scene needs another force, a gas or walls."""
    spec = _spec(choice)
    same = (spec.potential, spec.gas, spec.walls) == (engine.potential_type, engine.pressure_model, engine.walls)
    if spec.suits and choice.count > spec.counts[1]:            # the configured number is not one for atoms
        choice = choice._replace(count=suggested_count(engine, spec))
    return (fill_scene if same else load_scene)(engine, choice)


def _spec(choice):
    if choice.key not in SCENES:
        raise ValueError(f"no scene {choice.key!r}: use one of {list(SCENES)}")
    return SCENES[choice.key]
