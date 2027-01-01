"""Sizes and start values come from the settings object that is passed in, never from anything global."""
import ast
import dataclasses
import gc
import os
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from particle_mesh import app as A
from particle_mesh.app import build_app
from particle_mesh.geometry import GridSpec, ViewSpec
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.settings import ConfigError
from particle_mesh.ui import win32
from particle_mesh.ui.dialogs import NO_DIALOGS
from particle_mesh.ui.image_loader import ImageLoader
from particle_mesh.ui.kit.events import PointerState
from particle_mesh.ui.pictures import Pictures
from particle_mesh.ui.router import Input
from support import TEST_SETTINGS, make_engine, make_session
from test_layering import MODULES
from test_presenter import PublicCanvas

SMALL = dataclasses.replace(TEST_SETTINGS, width=640, height=360, grid_w=512, grid_h=512, max_particles=5000,
                            nbody_max_particles=300, initial_particles=2000, nbody_initial_particles=2000,
                            fps_target=50.0)


class FakeWindow:
    """Enough of a window to build an app around. (GGUI allows one window per process.)"""

    def __init__(self, title, res, **kwargs):
        self.res, self.canvas, self.shown = res, PublicCanvas(), 0

    def get_canvas(self):
        return self.canvas

    def show(self):
        self.shown += 1


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_the_app_is_as_big_as_its_settings(solver):
    app = build_app(dataclasses.replace(SMALL, solver=solver), window_factory=FakeWindow)
    engine, renderer, camera = app.engine, app.mesh_renderer, app.camera
    capacity = 5000 if solver == "pm" else 300
    assert app.window.res == (camera.width, camera.height) == (640, 360)
    assert app.session.step_dt == 0.02 and app.controls.fps_cap == 50.0
    assert engine.grid == GridSpec(512, 512, 4.0)
    assert (engine.universe_w, engine.universe_h) == (2048, 2048) == engine.particles.size
    assert len(engine.pos) == len(engine.masses) == engine.capacity() == capacity
    assert engine.num_active == min(2000, capacity)
    if solver == "pm":
        assert engine.solver.density_grid.shape == (512, 512)
        assert engine.solver.phi_pad.shape == (512, 1024)
    assert renderer.picture == ViewSpec(640, 360)
    assert (renderer._presenter.view_w, renderer._presenter.view_h) == (640, 360)


@pytest.mark.parametrize("motion", [True, False])
def test_the_app_moves_things_only_if_it_may(motion):
    app = build_app(dataclasses.replace(SMALL, motion=motion), window_factory=FakeWindow)
    assert app.camera.glides == app.app_ui.ui.moves == motion


def test_nothing_but_the_program_itself_opens_a_dialog():
    """Without being told, an app has none. In a test the real ones do not open either, whoever has them."""
    session = build_app(SMALL, window_factory=FakeWindow).session
    assert session.pictures.loader.dialogs is NO_DIALOGS is ImageLoader().dialogs is Pictures().loader.dialogs
    assert make_session(session.engine, pictures=None).pictures.loader.dialogs is NO_DIALOGS
    with pytest.raises(AssertionError, match="a test reached a real dialog"):
        win32.DIALOGS.open(None, "Choose", "Pictures", ("*.png",))


def test_the_program_itself_has_the_real_dialogs_and_folders(monkeypatch, tmp_path):
    monkeypatch.setenv("PPS_USER_FILE", str(tmp_path / "mine.json"))
    given = []
    monkeypatch.setattr(A, "build_app", lambda *_, **options: given.append(options) or SimpleNamespace(run=lambda: None))
    A.main(TEST_SETTINGS)
    assert given[0]["dialogs"] is win32.DIALOGS and given[0]["user_file"].path == str(tmp_path / "mine.json")
    assert given[0]["pictures_folder"].endswith("Particle Mesh") and not os.listdir(tmp_path)
    monkeypatch.delenv("PPS_USER_FILE")
    monkeypatch.setenv("APPDATA", str(tmp_path))
    assert A.user_file_path().endswith("settings.json") and os.path.isabs(A.user_file_path())
    assert _modules_that_name("DIALOGS") == {"particle_mesh.app", "particle_mesh.ui.win32"}


@pytest.mark.parametrize("crash", [False, True])
def test_the_window_asks_before_it_closes_over_something(crash):
    """Also after a frame of 20 s. When the program is over, or has crashed, nobody asks any more."""
    app = build_app(SMALL, window_factory=FakeWindow, warm_up=False)
    now, closes, detached, session = [0.0], [], [], app.session
    session.clock = session.notices._clock = lambda: now[0]
    app.reader.read = lambda: Input(PointerState(300.0, 200.0), seconds=0.01)
    app.hook = SimpleNamespace(take_close=lambda: closes.pop() if closes else False, detach=lambda: detached.append(1))
    app.window.running = session.edited = True

    def frame(seconds, close=True):
        now[0] += seconds
        closes[:] = [close]
        app.frame()
        return app.window.running
    assert frame(0.01, close=False) and not session.notices.current.text.startswith("This scene")
    assert frame(20.0) and "Quit again to close it" in session.notices.current.text
    assert frame(20.0), "the question was long ago"
    if crash:
        def broken():
            raise RuntimeError
        app.frame = broken
        with pytest.raises(RuntimeError):
            app.run()
    else:
        assert not frame(1.0)
        app.run()
    assert detached == [1] and app.hook is None


def test_energy_is_only_added_up_for_who_looks():
    app = build_app(SMALL, window_factory=FakeWindow, warm_up=False)
    app.reader.read = lambda: Input(PointerState(300.0, 200.0), seconds=0.01)
    looked, app.session.conservation.update = [], lambda engine, now: looked.append(engine)
    for opened, expected in ((False, 0), (True, 3), (False, 3)):
        app.app_ui._parts.opened = {"details"} if opened else set()
        app.app_ui._follow()
        for _ in range(3):
            app.frame()
        assert len(looked) == expected


def test_the_app_starts_with_the_configured_cell_sizes():
    app = build_app(dataclasses.replace(SMALL, physics_multiplier=2, render_multiplier=4, fps_cap=0.0),
                    window_factory=FakeWindow)
    assert app.engine.physics_multiplier == 2 and app.engine.grid == GridSpec(256, 256, 8.0)
    assert app.mesh_renderer.picture == ViewSpec(640, 360, 4) and app.mesh_renderer._presenter.view_w == 160
    assert app.window.res == (640, 360) and app.controls.fps_cap == 0.0
    app.engine.step(1e-3, app.mesh_renderer.window(app.camera))


@pytest.mark.parametrize("warm_up", [True, False])
def test_the_window_says_what_it_waits_for(warm_up):
    """Before anything is compiled."""
    windows, seen = [], []

    def window(*args, **kwargs):
        windows.append(FakeWindow(*args, **kwargs))
        return windows[0]

    def engine(settings):
        seen.extend((windows[0].shown, *windows[0].canvas.images))
        return SimulationEngine(settings)
    app = build_app(SMALL, window_factory=window, engine_factory=engine, warm_up=warm_up)
    if not warm_up:
        assert seen == [0] and not list(app.warming)
        return
    left = len(list(app.warming))
    assert left > 10, "the first picture should not wait for all of it"
    shown, image = seen
    lit = np.argwhere(image.max(axis=2) > 120)                          # of the texts on the card
    assert shown == 1 and image.shape == (640, 360, 3) and len(lit) > 100
    assert abs(lit.min(axis=0) + lit.max(axis=0) - (640, 360)).max() < 24 and not image[:100].any()


@pytest.mark.parametrize("first_start", [False, True])
def test_the_kernels_that_have_to_be_compiled_are_behind_the_start_card(monkeypatch, first_start):
    monkeypatch.setattr(A, "FIRST_START", -1.0 if first_start else 1e9)
    app = build_app(SMALL, window_factory=FakeWindow, warm_up=True)
    assert ("a stroke of the brush" in set(app.warming)) == (not first_start)


def test_cards_of_another_size_wait_until_nobody_needs_the_old_ones():
    app = build_app(dataclasses.replace(SMALL, width=1280, height=720), window_factory=FakeWindow)
    app.app_ui.draw(app.interface, 0.0)
    before, texture = app.app_ui, app.interface

    def frames(first):
        for i in range(first, first + 300):
            app._change_ui_scale(i / 60.0)
    app.router.process(Input(PointerState(640.0, 300.0, left=True)))
    app.controls.ui_scale = 0.8
    frames(1)
    assert app.app_ui is before and app._next[0].complete, "the cards changed under a hand that is painting"
    app.router.process(Input(PointerState(640.0, 300.0)))
    before.ui.open_overlay()
    frames(301)
    assert app.app_ui is before
    before.ui.close_overlay()
    frames(601)
    assert app.app_ui is not before and app.interface is not texture and app._next is None
    assert app.app_ui.ui.scale == 0.8 and app.router._layers == (app.app_ui, app.canvas_layer)
    app.controls.ui_scale = 1.0
    app._change_ui_scale(20.0)
    app.controls.ui_scale = 0.8                         # changed again before they were there
    app._change_ui_scale(20.0)
    assert app._next is None


def test_the_first_frames_do_not_count_for_the_frame_rate(monkeypatch):
    """They take most of a second, and "1 FPS" is the first thing one would read."""
    app = build_app(SMALL, window_factory=FakeWindow)
    clock = [100.0]
    monkeypatch.setattr(A.time, "time", lambda: clock[0])
    monkeypatch.setattr(app.reader, "read", lambda: Input(PointerState(-1.0, -1.0, time=clock[0])))
    for seconds in (0.7, 0.7, 0.7, *[0.02] * 40):
        app.frame()
        assert app.session.fps == 0.0 or app.session.fps == pytest.approx(50.0, rel=0.05)
        clock[0] += seconds
    assert app.session.fps


def test_a_mistake_in_the_configuration_needs_no_traceback(monkeypatch):
    def load():
        raise ConfigError(["display.WIDTH: 3 is not a width"])
    monkeypatch.setattr(A, "load_settings", load)
    with pytest.raises(SystemExit) as caught:
        A.main()
    # Python prints such a text to stderr and exits with code 1
    assert caught.value.code == "config.json has 1 problem:\n  display.WIDTH: 3 is not a width"


# Two meshes over worlds of different sizes, and other start counts: whatever they shared would show
FINE = dict(n=3000, grid_w=512, grid_h=512, physics_cell_size=2.0, width=400, height=300)
COARSE = dict(n=2000, grid_w=256, grid_h=128, physics_cell_size=8.0, width=700, height=500)


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_an_engine_goes_with_the_last_that_holds_it(solver):
    """At once, not when Python looks for circles: it can be as large as the memory."""
    gc.collect()
    gc.disable()
    try:
        engine = make_engine(1000, solver)
        engine.step(1e-3)
        engine.editor.remove_particles(0.0, 0.0, 100.0)
        gone = weakref.ref(engine), weakref.ref(engine.solver), weakref.ref(engine.pos)
        del engine
        assert [ref() for ref in gone] == [None] * 3
    finally:
        gc.enable()


@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_engines_do_not_disturb_each_other(backend):
    def start(sizes):
        engine = make_engine(kernel_backend=backend, max_particles=4000, **sizes)
        engine.set_potential("gravity")
        engine.set_pressure_model("isothermal")
        return engine

    def advance(*engines):
        for _ in range(20):
            for engine in engines:
                engine.step(0.01)
        return [(engine.num_active, engine.pos.clone(), engine.vel.clone()) for engine in engines]

    alone = advance(start(FINE)) + advance(start(COARSE))
    start_positions = start(FINE).pos.clone(), start(COARSE).pos.clone()
    together = advance(start(FINE), start(COARSE))
    for (n, pos, vel), (n2, pos2, vel2), before in zip(alone, together, start_positions, strict=True):
        assert n == n2 > 0
        # Only as equal as two runs on a GPU are: the order in which it adds floats differs
        assert (pos[:n] - pos2[:n]).abs().max() < 1e-2 and (vel[:n] - vel2[:n]).abs().max() < 1e-1
        assert (pos[:n] - before[:n]).abs().median() > 0.1      # they did move


def _modules_that_name(wanted):
    """The modules in whose code this name occurs."""
    found = set()
    for module, path in MODULES:
        for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
            name = node.id if isinstance(node, ast.Name) else node.attr if isinstance(node, ast.Attribute) else \
                node.name if isinstance(node, ast.alias) else None
            if name == wanted:
                found.add(module)
    return found


def test_only_the_app_loads_the_settings():
    """Everything below app.py is given its settings."""
    assert _modules_that_name("load_settings") == {"particle_mesh.app"}


def test_a_given_device_is_used():
    engine = make_engine(100, device=torch.device("cpu"), grid_w=64, grid_h=64, width=320, height=200)
    engine.step(0.01)
    assert engine.pos.device == engine.solver.phi_pad.device == torch.device("cpu")
