"""Nothing fails silently: what does not work, or only in part, is said."""
import numpy as np
import pytest
import taichi as ti
import torch
from PIL import Image

from particle_mesh.runtime.device import Readback
from particle_mesh.ui.image_loader import ImageError, Images, load_image_particles
from particle_mesh.ui.input import InputController
from particle_mesh.ui.painter import Painter
from support import DEVICE, WORLD_H, WORLD_W, dense_disk, make_session
from test_controls import FakeClock, FakeWindow

DT = 1e-3
LMB, RMB = ti.ui.LMB, ti.ui.RMB
BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])


@pytest.fixture
def app(make_engine):
    """app(...) -> (session, frame): frame(*keys) runs one frame with the brush in the middle of the window, and returns
    the notice."""
    def make(n=1000, solver="pm", **settings):
        session = make_session(make_engine(n, solver, **settings))
        window = FakeWindow()
        controller, painter = InputController(window, clock=FakeClock(1.0 / 120.0)), Painter(session)

        def frame(*held):
            window.held = set(held)
            painter.frame(controller.process(session))
            session.engine.step(DT)
            return session.notices.current.text if session.notices.current else None
        return session, frame
    return make


@BOTH
def test_what_works_needs_no_words(app, solver):
    session, frame = app(solver=solver)
    assert frame(LMB) is None and frame() is None and frame(RMB) is None


def test_no_room_left(app):
    session, frame = app(n=0, solver="nbody", nbody_max_particles=2000)
    session.set_param("spawn_rate", 20.0)
    for _ in range(300):
        text = frame(LMB)
        if text is not None:
            break
        session.engine.spawn(torch.full((session.engine.free_slots(100), 2), 1000.0, device=DEVICE))
    assert text == "Full: 2,000 of 2,000. Erase or clear to add more"


def test_what_does_not_fit_is_nothing_to_undo(app):
    """Clicks into a full scene must not push the last real edits out of the history."""
    session, frame = app(n=2000, solver="nbody", nbody_max_particles=2000)
    frame(RMB)
    frame()
    left = session.engine.num_active
    assert left < 2000 and session.history.depths == (1, 0)
    frame(LMB)
    frame()
    session.engine.load_particles_from_array(np.full((2000, 2), 1000.0, dtype=np.float32))
    assert session.engine.num_active == 2000 and session.history.depths == (2, 0)
    for _ in range(3):
        assert frame(LMB, LMB).startswith("Full: ")
        frame()
        assert _spawn(session, np.full((5, 2), 1000.0, dtype=np.float32)).startswith("galaxy.png: Full: ")
    assert session.history.depths == (2, 0)
    session.undo()
    assert session.history.depths == (1, 1) and session.engine.num_active == left


@BOTH
def test_beside_the_mesh(app, solver):
    session, frame = app(solver=solver)
    session.camera.cam_x = 1e6
    assert frame(LMB) == "Outside the mesh"
    session.notices.say("")
    frame()
    assert frame(RMB) == "Outside the mesh" and session.history.depths == (0, 0)


@BOTH
def test_nothing_to_erase(app, solver):
    session, frame = app(n=0, solver=solver)
    assert frame(RMB) == "There are no particles" and session.history.depths == (0, 0)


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
        text = frame()
    assert text == "No free room here: particles are closer than sigma. Clear first or lower sigma"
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


# ---- images

def _spawn(session, points):
    session.images = Images(scan=lambda: [], load=lambda *a: points)
    session.spawn_image("folder/galaxy.png")
    return session.notices.current.text


def test_an_image_that_does_not_fit_is_thinned_out(app):
    """A random choice, not its first rows."""
    session, _ = app(n=0, solver="nbody", nbody_max_particles=1000)
    y, x = np.mgrid[0:100, 0:100].reshape(2, -1)
    points = np.stack((x * 10.0, y * 10.0), axis=1).astype(np.float32)
    assert _spawn(session, points[:500]) == "galaxy.png: 500 particles"
    assert _spawn(session, points) == "galaxy.png: 500 of 10,000 points, thinned out to fit"
    pos = session.engine.pos[500:1000]
    assert float(pos[:, 1].min()) < 100.0 and float(pos[:, 1].max()) > 900.0
    assert len(torch.unique(pos, dim=0)) == 500
    assert _spawn(session, points) == "galaxy.png: Full: 1,000 of 1,000. Erase or clear to add more"
    assert _spawn(session, points[:0]) == "galaxy.png: no particles. It is too dark, or beside the mesh"
    session.engine.clear()
    assert _spawn(session, points + 1e6) == "galaxy.png: Outside the mesh"


def test_a_broken_image(app, tmp_path):
    session, _ = app()
    session.images = Images(scan=lambda: [])
    (tmp_path / "text.png").write_text("no picture")
    Image.fromarray(np.random.randint(0, 255, (50, 50, 3), dtype=np.uint8)).save(tmp_path / "whole.png")
    (tmp_path / "cut.png").write_bytes((tmp_path / "whole.png").read_bytes()[:3000])
    for name, reason in (("text.png", "not a picture"), ("missing.png", "No such file"), ("cut.png", "truncated")):
        session.spawn_image(str(tmp_path / name))
        text = session.notices.current.text
        assert text.startswith(f"{name} cannot be read: ") and reason in text
        with pytest.raises(ImageError):
            load_image_particles(str(tmp_path / name), 0.0, 0.0, 1.0, 1.0, 400, 300, WORLD_W, WORLD_H)
    assert session.engine.num_active == 1000 and session.history.depths == (0, 0)


def test_only_the_part_on_the_mesh_is_loaded(tmp_path):
    path = tmp_path / "white.png"
    Image.new("L", (40, 30), 255).save(path)
    points = load_image_particles(str(path), -200.0, WORLD_H - 150.0, 1.0, 2.0, 400, 300, WORLD_W, WORLD_H)
    assert len(points) == pytest.approx(200 * 150 * 2, rel=0.01) and points.dtype == np.float32
    assert points.min() >= 0.0 and points[:, 0].max() < 200.0 and points[:, 1].max() < WORLD_H
    assert points[:, 1].min() == pytest.approx(WORLD_H - 150.0, abs=1.0)
