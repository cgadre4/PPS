"""The scenes: every row of the table loads, holds together for two seconds, and is what it says."""
import functools
import inspect
import math
from types import SimpleNamespace

import pytest
import torch

from particle_mesh.kernels.interface import ALIVE_MIN
from particle_mesh.physics import bound_scenes, orbits, scene_builders
from particle_mesh.physics.measurement import measure
from particle_mesh.physics.registry import FINE_ATOMS, GAS_MODELS, POTENTIALS
from particle_mesh.physics.scene_table import (
    COUNTS,
    SCENES,
    SceneChoice,
    counts_on_offer,
    fill_scene,
    load_scene,
    refusal,
    scene_for,
    start_scene,
    suggested_count,
)
from particle_mesh.physics.step_guard import StepGuard
from particle_mesh.render import color_modes
from particle_mesh.render.palettes import PALETTES
from particle_mesh.ui.kit.icons import ICONS
from support import DEVICE, TEST_SETTINGS, WORLD_H, WORLD_W, let_it_arrive, make_engine

DT = 1.0 / 120.0
COUNT, NBODY_COUNT = 20_000, 2_000
STEPS = 240
LATTICES = [key for key, spec in SCENES.items() if POTENTIALS[spec.potential].lattice]
ATOMS = [key for key in LATTICES if POTENTIALS[SCENES[key].potential].crowded]
EVERY = pytest.mark.parametrize("key", SCENES)
# Every scene with every solver that can show it
CASES = [(key, "pm") for key in SCENES] + [(key, "nbody") for key, spec in SCENES.items() if spec.nbody_count is not None]


def _loaded(key, solver="pm", count=None, seed=0):
    engine = make_engine(0, solver)
    if count is None:
        count = min(COUNT if solver == "pm" else NBODY_COUNT, SCENES[key].counts[1])
    outcome = load_scene(engine, SceneChoice(key, count, seed))
    assert outcome == (count, count, "", None) and engine.num_active == count
    return engine


def _live(engine):
    """(positions, speeds) of the particles on the mesh."""
    pos, vel = engine.pos[:engine.num_active], engine.vel[:engine.num_active]
    live = pos[:, 0] >= ALIVE_MIN
    return pos[live], vel[live].norm(dim=1)


def _median_radius(pos):
    return float((pos - pos.median(dim=0).values).norm(dim=1).median())


@functools.cache
def simulated(key, solver):
    """Two seconds of a scene: one run for all the checks."""
    engine, guard = _loaded(key, solver), StepGuard()
    result = SimpleNamespace(spec=SCENES[key], count=engine.num_active, radius=[_median_radius(_live(engine)[0])])
    engine.step(DT)                         # which gives painted disks their speeds
    result.speed = float(_live(engine)[1].median())
    result.said, result.turned = set(), 0.0
    for i in range(1, STEPS):
        engine.step(DT)
        let_it_arrive()
        guard.update(engine)
        result.said.add(guard.too_large)
        result.turned = max(result.turned, guard.turn, guard.way)
        if i == 60:
            result.crowding = engine.crowding.value
        if i % 40 == 0:
            result.radius.append(_median_radius(_live(engine)[0]))
    engine.settle()
    pos, speeds = _live(engine)
    result.left, result.scale = engine.live_count, engine.potential.speed_scale(engine.force_params, engine.live_count)
    result.finite = bool(torch.isfinite(pos).all() and torch.isfinite(speeds).all())
    result.speed_after = float(speeds.median())
    return result


@pytest.mark.parametrize("key,solver", CASES)
def test_a_scene_holds_together(key, solver):
    run = simulated(key, solver)
    assert run.left >= 0.99 * run.count and run.finite
    # As fast as at the start, or as things under this force are
    assert any(0.2 < run.speed_after / speed < 5.0 for speed in (run.speed, run.scale) if speed > 0.0)


@pytest.mark.parametrize("key,solver", CASES)
def test_a_step_is_short_enough_for_a_scene(key, solver):
    run = simulated(key, solver)
    assert run.said == {""} and (run.turned > 0.0) != POTENTIALS[run.spec.potential].near      # which cuts its steps itself


@pytest.mark.parametrize("key,solver", [case for case in CASES if case[0] in ATOMS])
def test_atoms_do_not_crowd(key, solver):
    assert simulated(key, solver).crowding == 1


@pytest.mark.parametrize("key,solver,part", [("star_cloud", "pm", 0.10), ("spiral", "pm", 0.15), ("spiral", "nbody", 0.15)])
def test_balanced_scenes_keep_their_size(key, solver, part):
    radius = simulated(key, solver).radius
    assert max(abs(r / radius[0] - 1.0) for r in radius) < part


def test_the_gas_under_gravity_stays_in_the_picture():
    """The jet heats the star. In ten seconds it filled the window evenly, and sank out of the middle of it."""
    engine = _loaded("rain", count=100_000)
    for _ in range(600):
        engine.step(1.0 / 60.0)
    engine.settle()
    pos, star = _live(engine)[0], scene_builders.STAR_RADIUS * math.sqrt(engine.universe_w * engine.universe_h)
    middle = pos.new_tensor((engine.universe_w / 2.0, engine.universe_h / 2.0))
    assert len(pos) == 100_000 and (pos.mean(dim=0) - middle).norm() < 0.2 * star
    assert (pos - middle).norm(dim=1).median() < 0.5 * star


# ---- the table

@EVERY
def test_a_row_of_the_table(key):
    spec = SCENES[key]
    assert spec.key == key and 0 < len(spec.label) <= 20 and spec.help.endswith(".") is False and spec.help
    assert spec.icon in ICONS and spec.potential in POTENTIALS and spec.gas in GAS_MODELS
    assert spec.color_by == color_modes.AUTO or spec.color_by in color_modes.MODES
    assert spec.palette is None or spec.palette in {palette.name for palette in PALETTES}
    assert 0 < spec.counts[0] <= spec.counts[1] and (spec.nbody_count is None or 0 < spec.nbody_count <= spec.counts[1])
    if color_modes.MODES.get(spec.color_by, color_modes.MODES["density"]).uses_charge:
        assert POTENTIALS[spec.potential].uses_charge


def test_the_table_as_a_whole():
    assert len(SCENES) >= 9 and {"two_disks", "rectangle"} <= SCENES.keys()
    assert len({spec.label for spec in SCENES.values()}) == len({spec.help for spec in SCENES.values()}) == len(SCENES)
    assert {spec.potential for spec in SCENES.values()} == set(POTENTIALS)
    assert {spec.gas for spec in SCENES.values()} == set(GAS_MODELS)


@EVERY
def test_the_parameters_are_real(key):
    """They exist, and a slider can show them. The smallest G is reached at 64 million particles."""
    spec, params = SCENES[key], TEST_SETTINGS.params
    for count in {1_000_000, *spec.counts, spec.nbody_count or 1_000_000}:
        for name, value in spec.params(count, 4.0).items():
            assert params[name].owner == "engine"
            assert params[name].low <= value <= params[name].high or (value < params[name].low and count > 60_000_000)


# ---- loading

@EVERY
def test_the_same_seed_gives_the_same_scene(key):
    first, again, other = (_loaded(key, count=3000, seed=seed) for seed in (5, 5, 6))
    n = first.num_active
    for name in ("pos", "vel", "masses"):
        assert torch.equal(getattr(first, name)[:n], getattr(again, name)[:n])
    same = [torch.equal(getattr(first, name)[:n], getattr(other, name)[:n]) for name in ("pos", "vel")]
    assert not all(same)
    assert first.orbits.disks == again.orbits.disks


@EVERY
def test_a_scene_lies_on_the_mesh_and_in_the_picture(key):
    engine, spec = _loaded(key), SCENES[key]
    offset = (engine.pos[:engine.num_active] - torch.tensor([WORLD_W / 2, WORLD_H / 2], device=DEVICE)).abs()
    reach = torch.tensor([TEST_SETTINGS.width, TEST_SETTINGS.height], device=DEVICE) * spec.span / 2.0
    assert float((offset <= reach).all(dim=1).float().mean()) > 0.97
    disks = engine.orbits.disks
    assert not disks or (disks[0].start == 0 and disks[-1].end == engine.num_active
                         and all(a.end == b.start for a, b in zip(disks, disks[1:], strict=False)))


@EVERY
def test_neutral_scenes_have_as_many_of_both_charges(key):
    engine = _loaded(key, count=3000)
    masses = engine.masses[:3000]
    assert int(masses.long().sum()) == 0 if SCENES[key].potential == "coulomb" else bool((masses == 1).all())


def test_loading_replaces_everything():
    """Whatever was set before. Then another scene with the same force and another atom size has its own kernel at once."""
    engine = make_engine(3000)
    engine.set_potential("coulomb")
    engine.set_pressure_model("polytropic")
    engine.walls = True
    for name in ("friction", "sigma", "gravity_range", "uniform_gravity_mag", "softening_length"):
        engine.set_param(name, 3.0)
    engine.step(DT)
    version = engine.scene_version
    for key in ("rectangle", LATTICES[0], "spiral"):
        load_scene(engine, SceneChoice(key, 2000))
        spec, params = SCENES[key], engine.settings.params
        assert engine.potential_type == spec.potential and engine.pressure_model == spec.gas and engine.walls == spec.walls
        wanted = {name: param.default for name, param in params.items() if param.owner == "engine"} | dict(spec.params(2000, 4.0))
        for name, value in wanted.items():
            assert getattr(engine, params[name].attribute) == pytest.approx(params[name].clamp(value))
        assert engine.scene_version > version and engine.sim_time == 0.0 and engine.num_active == 2000
        assert engine.solver.kernel_params == engine.potential.shape(engine.force_params)
        engine.step(DT)
        version = engine.scene_version


def test_loading_does_not_wait_for_an_old_kernel():
    """A slider has just been moved and moved back, and the kernel for the value in between is on its way or in use."""
    engine = make_engine(500)
    for steps in (1, 6):
        engine.set_param("gravity_range", 500.0)
        for _ in range(steps):
            engine.step(DT)
        engine.set_param("gravity_range", 1e9)
        load_scene(engine, SceneChoice("rectangle", 500))
        for _ in range(6):
            assert engine.solver.kernel_params == engine.potential.shape(engine.force_params)
            engine.step(DT)


@EVERY
@pytest.mark.parametrize("potential", POTENTIALS)
def test_filling_changes_no_force(key, potential):
    """A restart after the user has changed the force: any scene, any force."""
    engine = make_engine(0)
    engine.set_potential(potential)
    engine.set_param("gravity", 7.0)
    engine.set_pressure_model("isothermal")
    before = engine.force_params, engine.pressure, engine.solver.kernel_version
    outcome = fill_scene(engine, SceneChoice(key, 2000))
    assert outcome.done == engine.num_active
    # As springs a scene of another force has one particle for each place of the lattice
    assert engine.num_active == 2000 or engine.potential.near and SCENES[key].potential != potential and engine.num_active > 500
    assert (engine.force_params, engine.pressure, engine.solver.kernel_version) == before
    assert engine.potential_type == potential and (engine.potential.orbits or not engine.orbits.disks)
    charges = engine.masses[:engine.num_active]
    assert set(charges.tolist()) == ({1, -1} if engine.potential.uses_charge else {1})
    assert bool(torch.isfinite(engine.vel[:2000]).all())


@EVERY
def test_a_scene_starts_in_the_order_of_its_tiles(key):
    """Each disk by itself. Sorting them later takes longer than the first steps do."""
    engine = _loaded(key, count=4000)
    store = engine.particles
    keys = store.kernels.sort_keys(store.pos, 4000, store.grid.cell_size * store.tile, store.tiles_x, store.tiles_y).int()
    for start, end in [(disk.start, disk.end) for disk in engine.orbits.disks] or [(0, 4000)]:
        assert bool((keys[start:end].diff() >= 0).all())


@EVERY
def test_a_scene_can_be_larger_than_a_piece(key, monkeypatch):
    """In pieces it looks the same."""
    if key in LATTICES:
        pytest.skip("too small to be made in pieces")
    whole = _loaded(key, count=20_000)
    for module in (scene_builders, orbits):
        monkeypatch.setattr(module, "CHUNK", 700)
    pieces = _loaded(key, count=20_000)
    radii = []
    for engine in (whole, pieces):
        engine.step(1e-5)
        pos, speeds = _live(engine)
        radii.append((_median_radius(pos), float(speeds.median())))
    assert radii[0][0] == pytest.approx(radii[1][0], rel=0.03)
    assert radii[0][1] == pytest.approx(radii[1][1], rel=0.03, abs=1e-3)


@pytest.mark.parametrize("n", [0, 1, 2, 3])
@EVERY
def test_a_tiny_scene(key, n):
    engine = make_engine(0)
    load_scene(engine, SceneChoice(key, n))
    engine.step(DT)
    assert engine.num_active == n and bool(torch.isfinite(engine.vel[:n]).all() and torch.isfinite(engine.pos[:n]).all())


def test_what_does_not_fit_is_said():
    engine = make_engine(0, max_particles=1000)
    outcome = load_scene(engine, SceneChoice("spiral", 5000))
    assert outcome[:2] == (5000, 1000) and "1,000" in outcome.reason and engine.num_active == 1000
    atoms = SCENES[ATOMS[0]]
    outcome = load_scene(make_engine(0), SceneChoice(atoms.key, 10 * atoms.counts[1]))
    assert outcome.done == atoms.counts[1] and outcome.reason == f"{atoms.label} has {atoms.counts[1]:,} particles at most"


@pytest.mark.parametrize("key", ATOMS)
def test_large_atoms_stay_on_the_mesh(key):
    """A restart after the user has made them as large as they get."""
    engine = make_engine(0)
    engine.set_potential("lennard_jones")
    engine.set_param("sigma", 1e9)
    engine.precompute_kernel()
    fill_scene(engine, SceneChoice(key, SCENES[key].counts[0]))
    count = engine.num_active
    assert bool(engine.particles.inside(engine.pos[:count]).all())
    for _ in range(30):
        engine.step(DT)
    engine.settle()
    assert engine.num_active == count == SCENES[key].counts[0]


@pytest.mark.parametrize("key", ATOMS)
def test_atoms_suit_the_mesh(key):
    """20 cells or more for each, so that it does not heat them, and the crystal no larger than one of small atoms."""
    engine = make_engine(0)
    needed = FINE_ATOMS * engine.grid.cell_size
    assert 40.0 < needed <= 80.0                                        # the default would be too small here
    load_scene(engine, SceneChoice(key, suggested_count(engine, SCENES[key])))
    assert engine.sigma == needed and engine.num_active == round(4000 * (40.0 / needed) ** 2)
    size = engine.num_active * engine.sigma ** 2
    assert size == pytest.approx(4000 * 40.0 ** 2, rel=0.01)
    engine.step(DT)
    first = measure(engine, DT)
    for _ in range(480):
        engine.step(DT)
    last = measure(engine, DT)
    change = last.kinetic + last.potential - first.kinetic - first.potential
    assert abs(change) < 0.10 * last.kinetic
    exact = make_engine(0, "nbody")                                     # needs no cells
    load_scene(exact, SceneChoice(key, suggested_count(exact, SCENES[key])))
    assert exact.sigma == 40.0 and exact.num_active == min(4000, exact.capacity())


def test_a_start_with_atoms_takes_a_number_that_suits_them():
    """The configured one is for stars."""
    engine = make_engine(0)
    outcome = start_scene(engine, SceneChoice(LATTICES[0], 1_000_000))
    assert outcome.done == outcome.requested == suggested_count(engine, SCENES[LATTICES[0]]) and not outcome.reason


@pytest.mark.parametrize("load", [load_scene, fill_scene])
def test_a_scene_that_needs_the_mesh_leaves_everything_alone(load):
    engine = make_engine(500, "nbody")
    engine.set_param("gravity", 5.0)
    version = engine.scene_version
    key = next(key for key, spec in SCENES.items() if spec.nbody_count is None)
    scene = engine.scene
    outcome = load(engine, SceneChoice(key, 500))
    assert outcome.done == 0 and SCENES[key].label in outcome.reason and engine.scene == scene
    assert engine.num_active == 500 and engine.G == 5.0 and engine.scene_version == version


def test_what_the_user_can_choose_from():
    engines = make_engine(0, max_particles=5_000_000), make_engine(0, "nbody")
    mesh, pairs = (engine.solver for engine in engines)
    assert set(COUNTS) == {"pm", "nbody"}
    assert counts_on_offer(mesh) == (1_000_000, 4_000_000)
    assert counts_on_offer(pairs) == tuple(count for count in COUNTS["nbody"] if count <= pairs.capacity)
    for spec in SCENES.values():
        for engine in engines:
            if refusal(engine.solver, spec):
                assert engine.solver is pairs and spec.nbody_count is None
            else:
                assert 0 < suggested_count(engine, spec) <= engine.capacity()
    for potential in POTENTIALS:                    # every force has one, with either solver
        for solver in (mesh, pairs):
            spec = scene_for(potential, solver)
            assert spec.potential == potential and not refusal(solver, spec)


def test_the_same_choice_gives_the_same_scene():
    one, two, other = (_loaded("spiral", count=3000, seed=seed).pos[:3000] for seed in (5, 5, 6))
    assert torch.equal(one, two) and not torch.equal(one, other)


def test_the_builders_have_no_loop_over_particles():
    """And ask the device for nothing: .item(), .tolist() and float() of a tensor wait for it."""
    source = inspect.getsource(scene_builders) + inspect.getsource(bound_scenes)
    assert ".item()" not in source and ".tolist()" not in source and ".cpu()" not in source
