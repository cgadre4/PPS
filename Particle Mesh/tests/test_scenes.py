"""What the program starts with, and that a restart brings it back."""
import dataclasses
import math

import pytest
import torch

from particle_mesh.physics import orbits, scene_builders
from particle_mesh.physics.scene_table import SCENES, SceneChoice, fill_scene
from particle_mesh.settings import _OPTIONS, MESH_SCENES
from support import DEVICE, FIELD_FORCES, TEST_SETTINGS, WORLD_H, WORLD_W, force_law

DT = 1.0 / 120.0
WIDTH, HEIGHT = TEST_SETTINGS.width, TEST_SETTINGS.height
CENTRES = torch.tensor([[WORLD_W / 2 + side * 0.234 * WIDTH, WORLD_H / 2 + side * 0.153 * HEIGHT] for side in (-1, 1)],
                       device=DEVICE)
BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])
START_SCENES = "two_disks", "rectangle"
DEFAULTS = {key: spec.default for key, spec in TEST_SETTINGS.params.items()}


@pytest.fixture
def start(make_engine):
    def make(n=20000, solver="pm", **settings):
        engine = make_engine(n, solver, start_scene="two_disks", **settings)
        engine.precompute_kernel()
        return engine
    return make


def _halves(engine):
    """(positions, velocities) of the lower left disk and of the upper right one, whatever their order in the arrays."""
    n = engine.num_active
    return [(engine.pos[part], engine.vel[part]) for part in (slice(0, n // 2), slice(n // 2, n))]


def test_the_settings_offer_every_scene():
    assert _OPTIONS["start_scene"].choices == tuple(SCENES) and TEST_SETTINGS.start_scene == "two_disks"


@BOTH
def test_two_disks_that_turn_and_fall_past_each_other(start, solver):
    engine = start(solver=solver)
    n, expected = engine.num_active, 0.6 * math.sqrt(engine.G * 20000 / 4)
    assert n == 20000 and [disk.vel_mult for disk in engine.orbits.disks] == [1.0, 1.0]
    for (pos, _), centre in zip(_halves(engine), CENTRES, strict=True):
        r = (pos - centre).norm(dim=1)
        assert float(r.max()) <= 0.324 * HEIGHT and float(r.median()) == pytest.approx(0.150 * HEIGHT, rel=0.03)
        assert float((r > 0.31 * HEIGHT).float().mean()) < 0.01         # the soft edge of the brush: 4 % with a hard one
        assert float((pos.mean(dim=0) - centre).norm()) < 15.0
    # The same start without the way past each other. (The mean velocity of a disk would not do: the pull of the other one
    # makes its particles turn faster on one side than on the other)
    resting = start(solver=solver)
    resting.orbits.disks = [disk._replace(drift=(0.0, 0.0)) for disk in resting.orbits.disks]
    for each in (engine, resting):
        each.step(1e-5)
        assert not each.orbits
    for (pos, vel), (_, own), centre, sign in zip(_halves(engine), _halves(resting), CENTRES, (1.0, -1.0), strict=True):
        drift = torch.tensor([0.34, 0.94], device=DEVICE) * sign * expected
        assert float((vel - own - drift).abs().max()) < 0.01
        arm = pos - centre
        turning = arm[:, 1] * own[:, 0] - arm[:, 0] * own[:, 1]             # clockwise
        assert float((turning > 0).float().mean()) > 0.98


@BOTH
def test_the_start_holds_together(start, solver):
    engine = start(5000, solver)
    for _ in range(240):
        engine.step(DT)
    engine.settle()
    assert engine.num_active >= 4995


def test_a_scene_can_be_larger_than_a_piece(start, monkeypatch):
    """Filled and turned in pieces, the scene is the same."""
    whole = start(20001)
    monkeypatch.setattr(scene_builders, "CHUNK", 700)
    monkeypatch.setattr(orbits, "CHUNK", 700)
    pieces = start(20001)
    for engine in (whole, pieces):
        engine.step(1e-5)
        assert engine.num_active == 20001
        assert float(engine.vel[:20001].norm(dim=1).min()) > 0.0
    radii = [torch.cat([(pos - c).norm(dim=1) for (pos, _), c in zip(_halves(e), CENTRES, strict=True)]) for e in (whole, pieces)]
    assert float(radii[0].median()) == pytest.approx(float(radii[1].median()), rel=0.03)
    speeds = [float(engine.vel[:20001].norm(dim=1).median()) for engine in (whole, pieces)]
    assert speeds[0] == pytest.approx(speeds[1], rel=0.03)


@BOTH
@pytest.mark.parametrize("scene", START_SCENES)
def test_a_restart_brings_it_back(make_engine, solver, scene):
    engine = make_engine(5000, solver, start_scene=scene)
    engine.precompute_kernel()
    before, disks = engine.pos[:5000].clone(), list(engine.orbits.disks)
    for _ in range(3):
        engine.step(DT)
    engine.restart()
    assert torch.equal(engine.pos[:5000], before) and engine.orbits.disks == disks
    engine.step(DT)
    assert not engine.orbits


@BOTH
def test_a_restart_brings_back_the_last_scene(make_engine, solver):
    engine = make_engine(5000, solver)
    other = make_engine(5000, solver, start_scene="two_disks")
    fill_scene(engine, SceneChoice("two_disks", 5000))
    assert torch.equal(engine.pos[:5000], other.pos[:5000]) and engine.scene == other.scene
    engine.step(DT)
    engine.restart()
    assert torch.equal(engine.pos[:5000], other.pos[:5000]) and len(engine.orbits.disks) == 2
    with pytest.raises(ValueError, match="no scene 'three'"):
        fill_scene(engine, SceneChoice("three", 5000))
    assert engine.num_active == 5000


def test_a_start_with_a_scene_that_needs_more(make_engine):
    """It brings its force and its gas. The plain ones have what is configured."""
    for key in ("star_cloud", "crystal", "two_disks"):
        engine, spec = make_engine(3000, start_scene=key), SCENES[key]
        assert (engine.potential_type, engine.pressure_model, engine.num_active) == (spec.potential, spec.gas, 3000)
        assert engine.sound_speed == pytest.approx({**DEFAULTS, **spec.params(3000, 4.0)}["sound_speed"])
        assert (engine.G == 0.64) is (key != "star_cloud")
        engine.step(DT)


def test_the_mesh_scenes_are_refused_without_a_mesh():
    assert {key for key, spec in SCENES.items() if spec.nbody_count is None} == set(MESH_SCENES)
    with pytest.raises(ValueError, match="needs the particle mesh"):
        dataclasses.replace(TEST_SETTINGS, solver="nbody", start_scene="rain")


@pytest.mark.parametrize("scene", START_SCENES)
def test_a_scene_starts_in_the_order_of_its_tiles(make_engine, scene):
    """Each disk by itself. Sorting them later takes longer than the first step does."""
    engine = make_engine(5000, start_scene=scene)
    for begin in (lambda: None, engine.restart):
        begin()
        store = engine.particles
        keys = store.kernels.sort_keys(store.pos, 5000, store.grid.cell_size * store.tile, store.tiles_x, store.tiles_y)
        for part in keys.int().split([2500, 2500] if scene == "two_disks" else [5000]):
            assert bool((part.diff() >= 0).all())


@pytest.mark.parametrize("potential", FIELD_FORCES)
def test_a_restart_under_another_force(start, potential):
    """Disks turn only where there are orbits; their way past each other is slower than a circle would be."""
    engine = start(5000)
    engine.set_potential(potential)
    engine.restart()
    assert len(engine.orbits.disks) == (2 if engine.potential.orbits else 0)
    if engine.potential.orbits:
        distance = float((CENTRES[1] - CENTRES[0]).norm())
        params = engine.force_params         # from the half of all particles
        pull = 2500 * engine.potential.strength(params, 5000) * force_law(potential, distance, params.unit())
        speed = math.hypot(*engine.orbits.disks[0].drift) / math.hypot(0.34, 0.94)
        assert speed == pytest.approx(0.6 * math.sqrt(pull * distance / 2), rel=1e-3)
    else:
        assert float(engine.vel[:5000].abs().max()) <= 5.0
    engine.step(DT)
    engine.settle()
    assert engine.num_active == 5000


@pytest.mark.parametrize("n", [0, 1, 2])
@BOTH
def test_a_tiny_start(start, n, solver):
    engine = start(n, solver)
    engine.step(DT)
    assert engine.num_active == n and bool(torch.isfinite(engine.vel[:n]).all())


def test_the_galaxies_of_nbody_meet(start):
    """With the default settings, in the first seconds: with the gravity of a million particles 8,000 of them stood still."""
    engine = start(solver="nbody", nbody_initial_particles=8000)
    before = _distance(engine)
    for _ in range(240):
        engine.step(DT)
    engine.settle()
    assert engine.num_active > 7900
    assert _distance(engine) < 0.5 * before


def _distance(engine):
    (left, _), (right, _) = _halves(engine)
    return float((left.median(dim=0).values - right.median(dim=0).values).norm())
