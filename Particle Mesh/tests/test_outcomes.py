"""Nothing fails silently: what does not work, or only in part, is said."""
import numpy as np
import pytest
import taichi as ti
import torch

from fakes import FakeClock, Hands
from particle_mesh.physics import editor
from particle_mesh.runtime.device import Readback
from particle_mesh.ui.session import FIRST_STEPS
from support import DEVICE, SlowEvent, add_all, dense_disk, depths, let_it_arrive, make_session

DT = 1e-3
LMB, RMB = ti.ui.LMB, ti.ui.RMB
BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])


@pytest.fixture
def app(make_engine):
    """app(...) -> (session, frame): frame(*keys) runs one frame with the brush in the middle of the window, and returns
    the notice."""
    def make(n=1000, solver="pm", **settings):
        session = make_session(make_engine(n, solver, **settings))
        hands = Hands(session, clock=FakeClock(1.0 / 120.0))

        def frame(*held):
            hands.frame(held)
            session.engine.step(DT)
            return session.notices.current.text if session.notices.current else None
        return session, frame
    return make


@BOTH
def test_what_works_needs_no_words(app, solver):
    session, frame = app(solver=solver)
    assert frame(LMB) is None and frame() is None and frame(RMB) is None


def test_the_hint_for_beginners_goes_once_they_have_begun(app):
    session, frame = app()
    session.notices.say(FIRST_STEPS, seconds=99.0)
    assert frame() == frame(ti.ui.MMB) == FIRST_STEPS               # to pan is not to use a tool
    assert frame() == FIRST_STEPS and frame(RMB) is None


def test_no_room_left(app):
    session, frame = app(n=0, solver="nbody", nbody_max_particles=2000)
    session.set_param("spawn_rate", 20.0)
    for _ in range(300):
        text = frame(LMB)
        if text is not None:
            break
        session.engine.editor.spawn(torch.full((session.engine.editor.free_slots(100), 2), 1000.0, device=DEVICE))
    assert text == "Full: 2,000 of 2,000. Erase or clear to add more"


def test_what_does_not_fit_is_nothing_to_undo(app):
    """Clicks into a full scene must not push the last real edits out of the history."""
    session, frame = app(n=2000, solver="nbody", nbody_max_particles=2000)
    frame(RMB)
    frame()
    left = session.engine.num_active
    assert left < 2000 and depths(session.history) == (1, 0)
    frame(LMB)
    frame()
    add_all(session.engine, np.full((2000, 2), 1000.0))
    assert session.engine.num_active == 2000 and depths(session.history) == (2, 0)
    for _ in range(3):
        assert frame(LMB, LMB).startswith("Full: ")
        frame()
    assert depths(session.history) == (2, 0)
    session.undo()
    assert depths(session.history) == (1, 1) and session.engine.num_active == left


@BOTH
def test_beside_the_mesh(app, solver):
    session, frame = app(solver=solver)
    session.camera.cam_x = 1e6
    assert frame(LMB) == "Outside the world"
    session.notices.say("")
    frame()
    assert frame(RMB) == "Outside the world" and depths(session.history) == (0, 0)


@BOTH
def test_nothing_to_erase(app, solver):
    session, frame = app(n=0, solver=solver)
    assert frame(RMB) == "There are no particles" and depths(session.history) == (0, 0)


@BOTH
def test_no_free_place_for_a_crystal(app, solver):
    """How many places are free is known a few frames later."""
    session, frame = app(n=0, solver=solver)
    session.set_potential("lennard_jones")
    engine, camera = session.engine, session.camera
    x, y = camera.screen_to_world(camera.width / 2, camera.height / 2)
    dense_disk(engine, x, y, 400.0, 20000)
    frame(LMB)
    for _ in range(10):
        let_it_arrive()         # under load, frames without a picture are faster than the device
        text = frame()
    assert text == "No free room here: particles are closer than one atom size. Clear first, or lower the atom size"
    engine.clear()
    session.notices.say("")
    frame(LMB)
    assert not any(frame() for _ in range(10)) and engine.num_active > 20


def test_a_readback_does_not_wait():
    source = torch.tensor(7, device=DEVICE)
    readback = Readback(source)
    source += 1
    while (value := readback.poll()) is None:
        pass
    assert value == 7


# ---- arrays of points

def _wait_for_the_copy(engine):
    """The stand-ins do not know when it has really been made. On a CPU it has, and there is no event."""
    if engine.editor._points_sent is not None:
        engine.editor._points_sent.synchronize()


def test_points_in_pieces(app, monkeypatch):
    """Through one piece of memory, which is not touched before the device has read it."""
    monkeypatch.setattr(editor, "PIECE", 400)
    session, _ = app(n=0, max_particles=1000)
    engine, points = session.engine, np.random.default_rng(0).random((1200, 2), np.float32) * 1000.0
    assert engine.editor.add_points(points) == (1200, 400, "", None)
    _wait_for_the_copy(engine)
    engine.editor._points_sent = SlowEvent(1)
    assert engine.editor.add_points(points[400:]) == (800, 0, "", None) and engine.num_active == 400
    assert engine.editor.add_points(points[400:]).done == 400
    _wait_for_the_copy(engine)
    engine.editor._points_sent = slow = SlowEvent(9)
    last = engine.editor.add_points(points[800:], wait=True)
    assert slow.waited and last == (400, 200, "Full: 1,000 of 1,000. Erase or clear to add more", None)
    assert np.array_equal(engine.pos[:1000].cpu().numpy(), points[:1000]) and not engine.vel[:1000].any()
