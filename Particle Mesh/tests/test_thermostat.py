"""Atoms that are kept at a temperature (physics.thermostat): how warm they get, what becomes of the crystal, and whom it leaves
alone."""
import math

import pytest
import torch

from particle_mesh.kernels.interface import HELD, PARKED, TAKE
from particle_mesh.physics import thermostat
from particle_mesh.physics.conservation import _reasons, _scene_of
from particle_mesh.physics.registry import POTENTIALS
from particle_mesh.physics.scene_table import SceneChoice, load_scene
from particle_mesh.ui.edits import SECTIONS
from support import DEVICE, WORLD_H, WORLD_W, add_disk, choose_force, make_session

SIGMA, EPSILON = 80.0, 4000.0           # 20 cells of this mesh
DT = 1.0 / 120.0
BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])


def atoms(make_engine, solver, radius=1400.0, box=3600.0):
    """(an engine with a crystal at rest in the middle of a box, how many atoms that are)"""
    engine = make_engine(0, solver)
    engine.set_param("sigma", SIGMA)
    engine.set_param("epsilon", EPSILON)
    engine.set_potential("lennard_jones")
    engine.walls = True
    engine.set_param("box_size", box)
    engine.step(0.0)
    add_disk(engine, WORLD_W / 2, WORLD_H / 2, radius)
    return engine, engine.num_active


def test_only_atoms_have_one():
    assert [key for key, potential in POTENTIALS.items() if "temperature" in potential.params] == ["lennard_jones"]
    assert POTENTIALS["lennard_jones"].params[0] == "epsilon", "solver_switch takes the first one for the strength"


@BOTH
@pytest.mark.parametrize("temperature,friction,stays",
                         [(0.1, 0.0, True), (1.0, 0.0, None), (1.0, 1.0, None), (2.0, 0.0, False)])
def test_they_get_as_warm_as_asked(make_engine, solver, temperature, friction, stays):
    """Within 15 seconds from rest, also against a drag. Cold ones stay a crystal; hot ones have left their places by then."""
    engine, n = atoms(make_engine, solver)
    engine.set_param("temperature", temperature)
    engine.set_param("friction", friction)
    begun, rows = engine.pos[:n].clone(), engine.particles.track(torch.arange(n, device=DEVICE))
    warm = []
    for step in range(1800):
        engine.step(DT)
        if step >= 1200:
            warm.append(engine.vel[:n].square().sum(dim=1).mean() / 2.0)
    assert engine.live_count == n > 800
    assert float(torch.stack(warm).mean()) == pytest.approx(temperature * EPSILON, rel=0.1)
    way = float((engine.pos[rows.index] - begun).norm(dim=1).median())
    assert stays is None or (way < 0.5 * SIGMA if stays else way > 2.0 * SIGMA)


@BOTH
def test_held_and_parked_ones_are_left_alone(make_engine, solver):
    engine, n = atoms(make_engine, solver, radius=500.0)
    engine.vel[:n] = 20.0
    engine.pos[:3], engine.vel[:3] = PARKED, 0.0
    engine.kernels.hold(engine.particles, TAKE, WORLD_W / 2, WORLD_H / 2, 200.0)
    engine.particles.held_from = HELD
    before, place = engine.vel[:n].clone(), engine.pos[:n].clone()
    engine.set_param("temperature", 2.0)
    thermostat.apply(engine, 0.1)
    left = (engine.pos[:n, 0] == PARKED) | (before[:, 0] >= HELD)
    assert 10 < int(left.sum()) < n - 20 and torch.equal(engine.pos[:n], place)
    assert torch.equal(engine.vel[:n][left], before[left]) and bool((engine.vel[:n][~left] != before[~left]).any(dim=1).all())


@BOTH
def test_off_it_changes_nothing(make_engine, solver, monkeypatch):
    """Not a bit, and no number of the random generator is used up."""
    ends = []
    for patched in (False, True):
        if patched:
            monkeypatch.setattr(thermostat, "acts", lambda engine: False)
        engine, n = atoms(make_engine, solver, radius=200.0)
        engine.kernels.hold(engine.particles, TAKE, 0.0, 0.0, 1.0)          # nobody
        state = torch.get_rng_state()
        for _ in range(5):
            engine.step(DT)
        assert torch.equal(torch.get_rng_state(), state)
        ends.append((engine.pos[:n].clone(), engine.vel[:n].clone()))
    assert all(map(torch.equal, *ends))


def test_it_does_nothing_to_another_force(make_engine):
    engine = make_engine(100)
    engine.set_param("temperature", 1.0)
    assert not thermostat.acts(engine)
    engine.set_potential("lennard_jones")
    assert thermostat.acts(engine)


def test_no_step_is_too_long_for_it(make_engine):
    """They have the temperature then, whatever speed they had."""
    engine = make_engine(20_000)
    engine.vel[:20_000] = 1e4
    engine.set_param("temperature", 0.5)
    thermostat.apply(engine, 1e4)
    assert float(engine.vel[:20_000].square().mean()) == pytest.approx(0.5 * engine.epsilon, rel=0.03)


def test_what_it_changes_is_not_compared(make_engine):
    engine = make_engine(100)
    engine.set_potential("lennard_jones")
    scene = _scene_of(engine)
    assert _reasons(engine) == ("", "")
    engine.set_param("temperature", 0.3)
    assert _scene_of(engine) != scene and _reasons(engine) == ("temperature changes it", "temperature changes it")
    engine.set_param("friction", 0.3)
    assert _reasons(engine)[0] == "friction and temperature change it"


def test_it_is_a_setting_like_the_others(make_engine):
    """Its text, one undo per change, the reset of its section, and a scene that puts it back."""
    session = make_session(make_engine(100))
    choose_force(session, "lennard_jones")
    spec, engine = session.settings.param("temperature"), session.engine
    assert (spec.text(0.0), spec.text(0.4), spec.parse("off")) == ("Off", "0.4 x bond", 0.0)
    assert "temperature" in SECTIONS["force"](session)
    session.edits.change("temperature", 0.4)
    assert engine.temperature == 0.4 and session.edits.differs("force")
    session.undo()
    assert engine.temperature == 0.0
    session.redo()
    assert engine.temperature == 0.4
    session.reset_section("force", "Force")
    assert engine.temperature == 0.0
    session.edits.change("temperature", 0.4)
    session.restart()
    assert engine.temperature == 0.4, "T keeps the settings"
    session.load_scene("rectangle", 100)
    assert engine.temperature == 0.0
    session.undo()
    session.finish_change()                 # the other force comes some frames later
    assert engine.temperature == 0.4 and engine.potential_type == "lennard_jones"


def test_a_file_knows_it(make_engine, tmp_path):
    from particle_mesh.physics import state_io
    engine = make_engine(0)
    load_scene(engine, SceneChoice("crystal", 500))
    engine.set_param("temperature", 0.7)
    state_io.write(state_io.collect(engine, {}), str(tmp_path / "warm.npz"))
    saved = state_io.read(str(tmp_path / "warm.npz"))
    engine.set_param("temperature", 0.0)
    state_io.restore(engine, saved)
    assert math.isclose(engine.temperature, 0.7)
    old = saved._replace(params={key: value for key, value in saved.params.items() if key != "temperature"})
    state_io.restore(engine, old)
    assert engine.temperature == 0.0, "a file from before"
