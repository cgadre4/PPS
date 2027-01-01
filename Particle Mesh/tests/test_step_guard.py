"""The warning about a time step that is too long: silent where the energy is conserved, there where it is not. That
it is silent in every scene is in test_scene_table.py, which computes them."""
import pytest
import torch

from particle_mesh.physics import step_guard
from particle_mesh.physics.conservation import measure
from particle_mesh.physics.pins import Pin
from particle_mesh.physics.scene_table import SCENES, SceneChoice, load_scene, suggested_count
from particle_mesh.physics.step_guard import EVERY, MOST_OF_AN_ATOM, MOST_TURN, TOO_LARGE, StepGuard
from support import DEVICE, WORLD_H, WORLD_W, add_disk, let_it_arrive

DT = 1.0 / 120.0
SOLVERS = pytest.mark.parametrize("solver", ["pm", "nbody"])


def follow(engine, guard, steps, dt=DT):
    """What the guard says in each of these steps."""
    said = []
    for _ in range(steps):
        engine.step(dt)
        let_it_arrive()
        guard.update(engine)
        said.append(guard.too_large)
    return said


def energy(engine, dt):
    found = measure(engine, dt)
    return found.kinetic + found.potential, found.kinetic


@SOLVERS
def test_a_dense_disk_is_too_much_for_a_long_step(make_engine, solver):
    """And the energy shows it."""
    engine, guard = make_engine(0, solver), StepGuard()
    engine.set_param("gravity", 100.0)
    engine.precompute_kernel()
    add_disk(engine, WORLD_W / 2, WORLD_H / 2, 100.0, count=2000)
    follow(engine, guard, EVERY + 2)
    before, _ = energy(engine, DT)
    said = follow(engine, guard, 3)
    assert not any(said) and 0.0 < guard.turn < MOST_TURN
    said = follow(engine, guard, 1, 6.0 * DT)
    assert said == [TOO_LARGE] and guard.turn > MOST_TURN               # at once, not with the next look
    follow(engine, guard, 2 * EVERY, 6.0 * DT)
    after, moving = energy(engine, 6.0 * DT)
    assert abs(after - before) > 0.05 * moving


@SOLVERS
def test_atoms_must_not_jump_into_each_other(make_engine, solver):
    engine, guard = make_engine(0, solver), StepGuard()
    load_scene(engine, SceneChoice("crystal", suggested_count(engine, SCENES["crystal"])))
    assert not any(follow(engine, guard, 5)) and 0.0 < guard.way < MOST_OF_AN_ATOM and guard.turn == 0.0
    said = follow(engine, guard, 1, 6.0 * DT)
    assert said == [TOO_LARGE] and guard.way > MOST_OF_AN_ATOM


def test_a_pin_is_as_wide_as_the_step_asks_for(make_engine):
    engine, guard = make_engine(0), StepGuard()
    engine.pins.add(Pin(WORLD_W / 2, WORLD_H / 2, 1e6), engine.potential)
    add_disk(engine, WORLD_W / 2 + 200.0, WORLD_H / 2, 50.0, count=500)
    assert not any(follow(engine, guard, EVERY + 5, 4.0 * DT)) and guard.fast > 0.0 and guard.turn == 0.0


def test_when_it_looks(make_engine, monkeypatch):
    """Every EVERY steps, not while paused, not without particles, and anew in another scene."""
    looks, look = [], step_guard._look
    monkeypatch.setattr(step_guard, "_look", lambda engine: looks.append(engine.step_count) or look(engine))
    engine, guard = make_engine(500), StepGuard()
    follow(engine, guard, 3 * EVERY + 1)
    assert looks == [EVERY + 1, 2 * EVERY + 1, 3 * EVERY + 1]           # the first call finds a scene that is new to it
    for _ in range(200):
        guard.update(engine)
    assert len(looks) == 3 and guard.fast > 0.0
    engine.clear()
    guard.update(engine)
    assert guard.fast == 0.0 and guard.too_large == ""
    follow(engine, guard, 2 * EVERY)
    assert len(looks) == 3


def test_the_warning_does_not_flicker(make_engine):
    """It comes above the limit and goes well below it."""
    engine, guard = make_engine(0), StepGuard()
    load_scene(engine, SceneChoice("crystal", 500))
    follow(engine, guard, 5)
    usual = DT * MOST_OF_AN_ATOM / guard.way                # with this step it is at the limit
    guard._next = 10 ** 9                                   # no other look, for exact numbers
    for part, warns in ((0.95, False), (1.05, True), (0.95, True), (0.85, True), (0.75, False), (0.95, False)):
        assert bool(follow(engine, guard, 1, part * usual)[0]) == warns, part


@SOLVERS
def test_those_that_have_left_do_not_count(make_engine, solver):
    engine = make_engine(400, solver)
    engine.vel[:400] = torch.tensor([1.0, 0.0], device=DEVICE)
    engine.pos[:100, 0], engine.vel[:100, 0] = WORLD_W - 1.0, 1e5
    for _ in range(3):              # exact forces drop them once their number has arrived
        engine.step(DT)
        let_it_arrive()
    fast, pull = step_guard._look(engine).tolist()
    assert fast < 1e4 and pull < 1e6


def test_those_that_came_during_a_pause_are_not_pulled_yet(make_engine):
    engine = make_engine(100, "nbody")
    engine.step(DT)
    add_disk(engine, 0.5 * WORLD_W, 0.5 * WORLD_H, 100.0, 50)
    assert len(list(step_guard.warm_up(engine))) == 1
    assert not torch.stack(engine.solver.pull_on(engine.particles, slice(100, 150))).any()
