"""The scenes: every row of the table loads, holds together for two seconds, and is what it says."""
import functools
import inspect
from types import SimpleNamespace

import pytest
import torch

from particle_mesh.kernels.interface import ALIVE_MIN
from particle_mesh.physics import orbits, scene_builders, scenes
from particle_mesh.physics.registry import GAS_MODELS, POTENTIALS
from particle_mesh.physics.scene_table import SCENES, fill_scene, fitting_count, load_scene
from particle_mesh.render import color_modes
from particle_mesh.render.palettes import PALETTES
from particle_mesh.ui.kit.icons import ICONS
from support import DEVICE, TEST_SETTINGS, WORLD_H, WORLD_W, make_engine

DT = 1.0 / 120.0
COUNT, NBODY_COUNT = 20_000, 2_000
STEPS = 240
LATTICES = [key for key, spec in SCENES.items() if POTENTIALS[spec.potential].crowded]
EVERY = pytest.mark.parametrize("key", SCENES)
# Every scene with every solver that can show it
CASES = [(key, "pm") for key in SCENES] + [(key, "nbody") for key, spec in SCENES.items() if spec.nbody_count is not None]


def _loaded(key, solver="pm", count=None, seed=0):
    engine = make_engine(0, solver)
    if count is None:
        count = min(COUNT if solver == "pm" else NBODY_COUNT, SCENES[key].counts[1])
    outcome = load_scene(engine, key, count, seed)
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
    engine = _loaded(key, solver)
    result = SimpleNamespace(spec=SCENES[key], count=engine.num_active, radius=[_median_radius(_live(engine)[0])])
    engine.step(DT)                         # which gives painted disks their speeds
    result.speed = float(_live(engine)[1].median())
    for i in range(1, STEPS):
        engine.step(DT)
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


@pytest.mark.parametrize("key,solver", [case for case in CASES if case[0] in LATTICES])
def test_atoms_do_not_crowd(key, solver):
    assert simulated(key, solver).crowding == 1


@pytest.mark.parametrize("key,solver,part", [("star_cloud", "pm", 0.10), ("spiral", "pm", 0.15), ("spiral", "nbody", 0.15)])
def test_balanced_scenes_keep_their_size(key, solver, part):
    radius = simulated(key, solver).radius
    assert max(abs(r / radius[0] - 1.0) for r in radius) < part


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
        for name, value in spec.params(count).items():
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
    for name in ("friction", "sigma", "gravity_range", "uniform_gravity_mag", "softening_length"):
        engine.set_param(name, 3.0)
    engine.step(DT)
    version = engine.scene_version
    for key in ("rectangle", LATTICES[0], "spiral"):
        load_scene(engine, key, 2000)
        spec, params = SCENES[key], engine.settings.params
        assert engine.potential_type == spec.potential and engine.pressure_model == spec.gas
        wanted = {name: param.default for name, param in params.items() if param.owner == "engine"} | dict(spec.params(2000))
        for name, value in wanted.items():
            assert getattr(engine, params[name].attribute) == pytest.approx(params[name].clamp(value))
        assert engine.scene_version > version and engine.sim_time == 0.0 and engine.num_active == 2000
        assert engine.pm_solver.kernel_params == engine.potential.shape(engine.force_params)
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
        load_scene(engine, "rectangle", 500)
        for _ in range(6):
            assert engine.pm_solver.kernel_params == engine.potential.shape(engine.force_params)
            engine.step(DT)


@EVERY
@pytest.mark.parametrize("potential", POTENTIALS)
def test_filling_changes_no_force(key, potential):
    """A restart after the user has changed the force: any scene, any force."""
    engine = make_engine(0)
    engine.set_potential(potential)
    engine.set_param("gravity", 7.0)
    engine.set_pressure_model("isothermal")
    before = engine.force_params, engine.pressure, engine.pm_solver.kernel_version
    outcome = fill_scene(engine, key, 2000)
    assert outcome.done == engine.num_active == 2000
    assert (engine.force_params, engine.pressure, engine.pm_solver.kernel_version) == before
    assert engine.potential_type == potential and (engine.potential.orbits or not engine.orbits.disks)
    charges = engine.masses[:2000]
    assert set(charges.tolist()) == ({1, -1} if engine.potential.uses_charge else {1})
    assert bool(torch.isfinite(engine.vel[:2000]).all())


@pytest.mark.parametrize("key", ["two_disks", "rectangle"])
def test_the_two_old_scenes_are_the_same_as_before(key):
    engine = make_engine(0)
    params, n = engine.force_params, 5001
    area = scene_builders.SceneArea(
        WORLD_W / 2, WORLD_H / 2, 2880.0, 1800.0, WORLD_W, WORLD_H, engine.potential, params,
        engine.potential.strength(params, n), engine.potential.speed_scale(params, n), torch.Generator(DEVICE).manual_seed(3))
    (pos, vel), (old_pos, old_vel) = torch.full((2, 2, n, 2), 7.0, device=DEVICE)
    masses = torch.zeros(n, dtype=torch.int8, device=DEVICE)
    disks = SCENES[key].build(pos, vel, masses, area)
    old_area = scenes.StartArea(WORLD_W / 2, WORLD_H / 2, 2880.0, 1800.0, functools.partial(engine._circling_speed, n),
                                torch.Generator(DEVICE).manual_seed(3))
    assert getattr(scenes, key)(old_pos, old_vel, old_area) == disks and len(disks) == (2 if key == "two_disks" else 0)
    assert torch.equal(pos, old_pos) and torch.equal(vel, old_vel) and bool((masses == 1).all())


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
    for module in (scene_builders, scenes, orbits):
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
    load_scene(engine, key, n)
    engine.step(DT)
    assert engine.num_active == n and bool(torch.isfinite(engine.vel[:n]).all() and torch.isfinite(engine.pos[:n]).all())


def test_how_many_fit():
    spec, atoms = SCENES["spiral"], SCENES[LATTICES[0]]
    assert fitting_count(spec, 5_000_000, 4_000_000, "pm") == 4_000_000
    assert fitting_count(spec, 2_000_000, 4_000_000, "pm") == 2_000_000
    assert fitting_count(atoms, 5_000_000, 4_000_000, "pm") == atoms.counts[1]
    without = [spec for spec in SCENES.values() if spec.nbody_count is None]
    assert without and all(fitting_count(spec, 1000, 25_000, "nbody") == 0 for spec in without)


def test_what_does_not_fit_is_said():
    engine = make_engine(0, max_particles=1000)
    outcome = load_scene(engine, "spiral", 5000)
    assert outcome[:2] == (5000, 1000) and "1,000" in outcome.reason and engine.num_active == 1000
    atoms = SCENES[LATTICES[0]]
    outcome = load_scene(make_engine(0), atoms.key, 10 * atoms.counts[1])
    assert outcome.done == atoms.counts[1] and outcome.reason == f"{atoms.label} has {atoms.counts[1]:,} particles at most"


@pytest.mark.parametrize("key", LATTICES)
def test_large_atoms_stay_on_the_mesh(key):
    """A restart after the user has made them as large as they get."""
    engine = make_engine(0)
    engine.set_potential("lennard_jones")
    engine.set_param("sigma", 1e9)
    engine.precompute_kernel()
    fill_scene(engine, key)
    count = engine.num_active
    assert bool(engine.particles.inside(engine.pos[:count]).all())
    for _ in range(30):
        engine.step(DT)
    engine.settle()
    assert engine.num_active == count == SCENES[key].counts[0]


@pytest.mark.parametrize("load", [load_scene, fill_scene])
def test_a_scene_that_needs_the_mesh_leaves_everything_alone(load):
    engine = make_engine(500, "nbody")
    engine.set_param("gravity", 5.0)
    version = engine.scene_version
    key = next(key for key, spec in SCENES.items() if spec.nbody_count is None)
    outcome = load(engine, key)
    assert outcome.done == 0 and SCENES[key].label in outcome.reason
    assert engine.num_active == 500 and engine.G == 5.0 and engine.scene_version == version


def test_the_counts_without_a_wish():
    engine = make_engine(0, "nbody")
    assert load_scene(engine, "spiral").done == SCENES["spiral"].nbody_count


def test_the_builders_have_no_loop_over_particles():
    """And ask the device for nothing: .item(), .tolist() and float() of a tensor wait for it."""
    source = inspect.getsource(scene_builders)
    assert ".item()" not in source and ".tolist()" not in source and ".cpu()" not in source
