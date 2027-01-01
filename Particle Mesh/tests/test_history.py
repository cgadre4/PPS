"""Undo and redo: exactly the arrays from before, within the memory budget, for every kind of edit."""
import numpy as np
import pytest
import taichi as ti
import torch

from fakes import Hands
from particle_mesh.physics import snapshots
from particle_mesh.physics.history import MAX_SNAPSHOTS, History
from particle_mesh.physics.scene_table import SceneChoice, fill_scene
from particle_mesh.ui import commands
from support import WORLD_H, WORLD_W, add_disk, depths, make_session

DT = 1e-3
CENTRE = WORLD_W / 2, WORLD_H / 2
BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])


def state(engine):
    """Everything about the particles, exactly."""
    n = engine.num_active
    return (engine.pos[:n].clone(), engine.vel[:n].clone(), engine.masses[:n].clone(), engine.particles.escaped.clone(),
            torch.tensor([engine.live_count, engine.sim_time]), (engine.potential_type, engine.scene))


def same(a, b):
    return a[-1] == b[-1] and all(map(torch.equal, a[:-1], b[:-1]))


def history(engine, count=100.0):
    """With room for this many snapshots of the present."""
    return History(engine, int(count * snapshots.snapshot_bytes(engine)))


EDITS = {
    "paint": lambda engine: add_disk(engine, *CENTRE, 200.0, count=500, vel_mult=1.0),
    "erase": lambda engine: engine.editor.remove_particles(*CENTRE, 500.0),
    "picture": lambda engine: engine.editor.add_points(np.full((50, 2), 1000.0, dtype=np.float32)),
    "coulomb": lambda engine: engine.set_potential("coulomb"),
    "lennard_jones": lambda engine: engine.set_potential("lennard_jones"),
    "clear": lambda engine: engine.clear(),
    "restart": lambda engine: engine.restart(),
    "scene": lambda engine: fill_scene(engine, SceneChoice("two_disks", 2000)),
}


@BOTH
@pytest.mark.parametrize("edit", EDITS)
def test_undo_and_redo_are_exact(make_engine, solver, edit):
    engine = make_engine(2000, solver)
    engine.precompute_kernel()
    for _ in range(3):
        engine.step(DT)
    past = history(engine)
    before = state(engine)
    assert past.record(edit) and same(state(engine), before)
    EDITS[edit](engine)
    engine.refresh(DT)
    after = state(engine)
    assert not same(after, before)
    for steps in (0, 5):                            # also if time has gone on since then
        for _ in range(steps):
            engine.step(DT)
        present = state(engine)
        undone = past.undo()
        assert undone[:3] == (edit, pytest.approx(3 * DT), True) and same(state(engine), before)
        assert depths(past) == (0, 1)
        assert past.redo().label == edit and same(state(engine), present) and depths(past) == (1, 0)
    engine.step(DT)
    assert engine.num_active == 0 or bool(torch.isfinite(engine.pos[:engine.num_active]).all())


def test_restart_is_the_same_scene(make_engine):
    for potential in ("gravity", "coulomb"):
        engine = make_engine(3000)
        start = state(engine)[:2]
        engine.set_potential(potential)
        engine.restart()
        masses = engine.masses[:3000].clone()
        engine.step(DT)
        torch.rand(10, device=engine.device)
        engine.restart()
        assert all(map(torch.equal, state(engine)[:2], start)) and torch.equal(engine.masses[:3000], masses)
        assert engine.potential_type == potential and engine.sim_time == 0.0


def test_a_snapshot_with_parked_particles(make_engine):
    engine = make_engine(3000)
    if not engine.solver.parks:
        pytest.skip("these kernels delete at once")
    engine.precompute_kernel()
    engine.editor.remove_particles(*CENTRE, 800.0)
    engine.step(DT)
    past = history(engine)
    before = state(engine)
    escaped = int(engine.particles.escaped)
    assert escaped > 0
    past.record("clear")
    engine.clear()
    assert engine.live_count == engine.num_active == 0
    past.undo()
    assert same(state(engine), before)
    engine.settle()
    assert engine.num_active == 3000 - escaped


def test_undo_in_the_middle_of_a_sort(make_engine):
    """The sort that had begun belongs to other particles, and the next one comes at once."""
    engine = make_engine(3000)
    engine.precompute_kernel()
    engine.sorting.interval = 50
    engine.step(DT)
    past = history(engine)
    past.record("paint")
    EDITS["paint"](engine)
    engine.particles.begin_sort()
    past.undo()
    assert not engine.particles.sorting
    before = engine.pos[:3000, 0].double().sum()
    engine.step(1e-9)
    assert engine.sorting.last == engine.step_count - 1
    engine.step(1e-9)
    engine.step(1e-9)
    assert float(engine.pos[:3000, 0].double().sum()) == pytest.approx(float(before), rel=1e-6)


def test_the_crowding_goes_back_too(make_engine):
    engine = make_engine(5000)
    engine.set_potential("lennard_jones")
    engine.step(DT)
    before = float(engine.crowding._held)
    past = history(engine)
    past.record("clear")
    engine.clear()
    engine.step(DT)
    assert float(engine.crowding._held) == 1.0
    past.undo()
    assert float(engine.crowding._held) == before > 1.0


@pytest.mark.parametrize("released", [True, False])
def test_undo_of_an_erase_brings_the_crowding_back(brush, released):
    """Also in the middle of the drag, whose end measures it anew. The force would jump up otherwise."""
    session = brush()
    engine = session.engine
    engine.set_potential("lennard_jones")
    engine.step(DT)
    engine.crowding._held = torch.full_like(engine.crowding._held, 500.0)       # the scene was much denser once
    brush(ti.ui.RMB)
    brush(ti.ui.RMB)
    if released:
        brush()
        assert float(engine.crowding._held) < 100.0
    brush("u", *[ti.ui.RMB] * (not released))
    assert float(engine.crowding._held) == 500.0
    brush(*[ti.ui.RMB] * (not released))
    assert float(engine.crowding._held) == 500.0


def test_a_new_edit_ends_redo(make_engine):
    engine = make_engine(100)
    past = history(engine)
    past.record("a")
    past.undo()
    assert depths(past) == (0, 1)
    past.record("b")
    assert depths(past) == (1, 0) and past.redo() is None
    assert past.undo().label == "b" and past.undo() is None


def test_the_budget(make_engine):
    """The oldest go first, and one snapshot that fits is always kept."""
    engine = make_engine(100)
    past = history(engine, 3.5)
    for label in "abcde":
        assert past.record(label)
    assert depths(past) == (3, 0)
    # The first undo needs room for the present, which costs the oldest one; the next only move from list to list
    assert [past.undo().label for _ in range(2)] == ["e", "d"] and past.undo() is None and depths(past) == (0, 2)
    past = history(engine)
    for label in range(30):
        past.record(str(label))
    assert depths(past) == (MAX_SNAPSHOTS, 0)


def test_undo_without_room_for_the_way_back(make_engine):
    engine = make_engine(1000)
    past = history(engine, 1.5)
    before = state(engine)
    past.record("clear")
    EDITS["paint"](engine)
    assert past.undo() == ("clear", 0.0, False, {}, "") and same(state(engine), before) and depths(past) == (0, 0)
    # An empty scene is no trouble
    past.record("clear")
    engine.clear()
    assert past.undo().reversible and past.redo().reversible and engine.num_active == 0


def test_too_many_particles(make_engine, monkeypatch):
    engine = make_engine(1000)
    past = history(engine, 1.5)
    past.record("a")
    EDITS["paint"](engine)
    EDITS["paint"](engine)
    assert not past.record("b") and depths(past) == (0, 0)

    # The device is full although the budget is not: earlier levels make room, once
    past, snapshot, full = history(engine), snapshots.snapshot, [False, True, False]

    def failing(engine):
        if full.pop(0):
            raise torch.OutOfMemoryError("full")
        return snapshot(engine)
    monkeypatch.setattr(snapshots, "snapshot", failing)
    assert past.record("a") and past.record("b") and depths(past) == (1, 0)
    full[:] = [True]
    assert past.undo() == ("b", 0.0, False, {}, "")


# ---- through the session

def test_the_session_says_what_it_did(make_engine):
    session = make_session(make_engine(1000))
    engine, history_ = session.engine, session.history

    def says(command):
        commands.run(session, command)
        session.finish_change()
        return session.notices.current.text
    assert says("undo") == "Undo: nothing to undo" and says("redo") == "Redo: nothing to redo"
    engine.sim_time = 12.41
    assert says("clear").startswith("Cleared") and engine.num_active == 0
    assert says("clear") == "There are no particles"            # and that is no edit
    assert says("undo") == "Undone: clear (back to 12.4 s). Ctrl+Y brings it back" and engine.num_active == 1000
    assert says("redo") == "Redone: clear" and says("restart") == "Started again" and engine.num_active == 1000
    commands.run(session, "potential.gravity")                  # the present one
    assert depths(history_) == (2, 0)
    says("potential.coulomb")
    assert depths(history_) == (3, 0)
    says("undo")
    assert engine.potential_type == "gravity"
    engine.set_param("gravity", 2.0)
    session.notices.say("the one before")
    assert says("scene.two_disks") == "the one before"          # the card of the scene says it
    assert engine.scene.key == "two_disks" and engine.G == 0.64
    assert says("undo").startswith("Undone: scene") and engine.scene.key == "rectangle" and engine.G == 2.0
    assert says("redo") == "Redone: scene" and engine.scene.key == "two_disks" and engine.G == 0.64
    session.controls.ui_open = False
    assert says("scene.two_disks") == "Two galaxies"            # no card is there


def test_undo_is_off_is_said_once(make_engine):
    session = make_session(make_engine(1000))
    session.history.budget = 10
    session.record("erase")
    assert session.notices.current.text == "Undo is off: 1000 particles need 17 kB"
    session.notices.say("something else")
    session.record("erase")
    assert session.notices.current.text == "something else"


@pytest.fixture
def brush(make_engine):
    """frame(*keys, cursor=...): a frame of input, with a real engine and the real tools."""
    session = make_session(make_engine(1000))
    hands = Hands(session)

    def frame(*held, cursor=(0.5, 0.5)):
        hands.frame(held, cursor)
        session.engine.step(DT)
        return session
    return frame


@pytest.mark.parametrize("button", [ti.ui.LMB, ti.ui.RMB])
def test_a_drag_is_one_edit(brush, button):
    before = state(brush().engine)
    for _ in range(3):
        brush(button)
    brush(button, cursor=(0.05, 0.5))               # across the panel and back
    session = brush(button)
    assert depths(session.history) == (1, 0)
    brush()
    brush(button)
    assert depths(session.history) == (2, 0)
    session.undo()
    session.undo()
    assert same(state(session.engine), before)


def test_a_brush_beside_the_mesh_is_no_edit(brush):
    session = brush()
    session.camera.cam_x = 1e6
    brush(ti.ui.LMB)
    assert depths(session.history) == (0, 0)


def test_undo_ends_the_stroke(brush):
    session = brush()
    n = session.engine.num_active
    brush(ti.ui.LMB)
    brush(ti.ui.LMB)
    assert session.engine.num_active > n
    brush(ti.ui.LMB, "u")
    brush(ti.ui.LMB)
    assert session.engine.num_active == n
    brush()
    brush(ti.ui.LMB)
    assert session.engine.num_active > n


def test_the_field_is_that_of_the_atoms_that_come_back(make_engine):
    """Two scenes of the same force with atoms of another size. With the field of the others for a few steps they fly apart."""
    engine = make_engine(0)
    session = make_session(engine)
    session.load_scene("crystal", 2000)
    session.load_scene("crystal", 1000)
    small, large = session.history._undo[-1].before["sigma"], engine.sigma
    assert small < large
    for change, sigma in ((session.undo, small), (session.redo, large), (session.undo, small)):
        builds = engine.solver.kernel_version
        change()
        session.finish_change()
        assert engine.sigma == engine.solver.kernel_params.sigma == sigma and engine.solver.kernel_version == builds + 1
    session.record("painting")
    builds = engine.solver.kernel_version
    session.undo()
    assert engine.solver.kernel_version == builds, "the same force needs no other one"
