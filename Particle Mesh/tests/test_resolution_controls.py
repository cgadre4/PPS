"""The panel's resolution and frame rate buttons, through the real App.frame: what is asked for is announced in one frame
and done in the next."""
import dataclasses

import pytest

from fakes import FakeImGui, FakeWindow
from particle_mesh import app as A
from particle_mesh.app import build_app
from particle_mesh.geometry import ViewSpec
from particle_mesh.physics.outcome import Outcome
from support import GRID, TEST_SETTINGS
from test_presenter import PublicCanvas

SETTINGS = dataclasses.replace(TEST_SETTINGS, initial_particles=5000)
NOTICE = "Preparing the mesh..."


class Window(FakeWindow):
    """A window that draws nothing, with a panel whose buttons a script presses."""

    def __init__(self, title, res, **kwargs):
        super().__init__()
        self.cursor = (0.6, 0.5)
        self.canvas, self.gui, self.shown = PublicCanvas(), FakeImGui({}), 0
        self.canvas.lines = self.canvas.triangles = lambda *args, **kwargs: None    # brush ring and "show panel" arrow

    def get_canvas(self):
        return self.canvas

    def get_gui(self):
        return self.gui

    def show(self):
        self.shown += 1


@pytest.fixture
def start():
    """start(**settings): an app, and a function that runs one frame of it and returns the panel's text."""
    def make(**overrides):
        app = build_app(dataclasses.replace(SETTINGS, **overrides), window_factory=Window)

        def frame(*press):
            app.window.gui.press, app.window.gui.texts = set(press), []
            app.frame()
            return app.window.gui.texts
        return app, frame
    return make


def _sizes(app):
    return app.engine.physics_multiplier, app.mesh_renderer.render_multiplier


@pytest.mark.parametrize("kernels", ["auto", "torch"])
def test_a_click_is_announced_before_it_blocks(start, kernels):
    app, frame = start(kernel_backend=kernels)
    assert "Physics mesh: 2048 x 2048, cell 4 (x1)" in frame() and "Picture: 2880 x 1800 (x1)" in frame()
    assert NOTICE not in frame("Physics x4", "Render x2")           # the click: nothing happens yet
    assert _sizes(app) == (1, 1)
    assert NOTICE in frame() and _sizes(app) == (1, 1)              # the notice is on the screen...
    texts = frame()                                                 # ... while this frame does it, first of all
    assert _sizes(app) == (4, 2) and app.engine.grid == GRID.coarsened(4)
    assert app.mesh_renderer.picture == ViewSpec(2880, 1800, 2)
    assert "Physics mesh: 512 x 512, cell 16 (x4)" in texts and "Picture: 1440 x 900 (x2)" in texts and NOTICE not in texts
    assert app.window.canvas.images[-1].shape[:2] == (2880, 1800)       # the cards do not get coarser
    frame()
    assert _sizes(app) == (4, 2) and app.engine.num_active == 5000


def test_the_last_click_counts(start):
    app, frame = start()
    frame("Physics x2")
    frame("Physics x8", "Render x4")                # while the notice is drawn
    frame()
    assert _sizes(app) == (8, 4)
    frame("Physics x1")
    frame()
    frame()
    assert _sizes(app) == (1, 4)


def test_it_does_not_wait_for_a_hidden_panel(start):
    app, frame = start()
    frame("Physics x2")
    app.controls.ui_open = False
    frame()
    frame()
    assert _sizes(app) == (2, 1)


def test_the_panel_says_why_a_mesh_cannot_be_had(start, monkeypatch):
    app, frame = start(physics_multiplier=2)

    monkeypatch.setattr(app.engine, "set_physics_multiplier",
                        lambda multiplier: Outcome(multiplier, 2, "No 2048 x 2048 mesh: not enough memory"))
    frame("Physics x1", "Render x2")
    frame()
    reason = "Not changed. No 2048 x 2048 mesh: not enough memory"
    assert reason in frame() and reason in frame()
    assert _sizes(app) == (2, 2)                    # the other request is granted all the same
    monkeypatch.undo()
    frame("Physics x1")
    frame()
    texts = frame()
    assert reason not in texts and "Physics mesh 2048 x 2048" in texts and _sizes(app) == (1, 2)


def test_only_what_the_mesh_allows_is_offered(start):
    app, frame = start(grid_w=100, grid_h=200)
    buttons = []
    app.window.gui.checkbox = lambda label, value: buttons.append(label) or value
    frame()
    assert [label for label in buttons if label.startswith("Physics")] == ["Physics x1", "Physics x2", "Physics x4"]
    assert [label for label in buttons if label.startswith("Render")] == ["Render x1", "Render x2", "Render x4"]


def test_nbody_has_only_render_cells(start):
    app, frame = start(solver="nbody", nbody_initial_particles=0)
    buttons = []
    app.window.gui.checkbox = lambda label, value: buttons.append(label) or value
    assert not any("mesh" in line for line in frame())
    assert [label for label in buttons if label.startswith(("Physics", "Render"))] == ["Render x1", "Render x2", "Render x4"]


# ---------------------------------------------------------------------- the frame rate cap

class Clock:
    """Stands in for the time module. Every sleep takes `late` seconds longer than asked for."""

    def __init__(self, late=0.0):
        self.now, self.slept, self.late = 0.0, [], late

    def time(self):
        return self.now

    perf_counter = time

    def sleep(self, seconds):
        self.slept.append(seconds)
        self.now += seconds + self.late


def _frame_ends(monkeypatch, clock, work, caps):
    """When each frame ends, waiting included. work: seconds of work per frame; caps: the cap after each."""
    monkeypatch.setattr(A, "time", clock)
    limiter, ends = A.FrameLimiter(), []
    for seconds, cap in zip(work, caps, strict=True):
        clock.now += seconds
        limiter.wait(cap)
        ends.append(clock.now)
    return ends


@pytest.mark.parametrize("cap", [120.0, 240.0])
def test_the_cap_is_reached_although_sleeps_take_too_long(monkeypatch, cap):
    ends = _frame_ends(monkeypatch, Clock(late=3e-4), [2e-3] * 200, [cap] * 200)
    assert 199 / (ends[-1] - ends[0]) == pytest.approx(cap, rel=0.002)


def test_a_slow_frame_is_not_followed_by_a_burst(monkeypatch):
    ends = _frame_ends(monkeypatch, Clock(), [1e-3] * 3 + [0.5] + [1e-3] * 4, [100.0] * 8)
    lengths = [b - a for a, b in zip(ends, ends[1:], strict=False)]
    assert lengths == pytest.approx([0.01, 0.01, 0.5, 1e-3, 9e-3, 0.01, 0.01])


def test_another_cap_starts_a_new_schedule(monkeypatch):
    """Frames that ran without a cap, or with another one, are neither made up for nor waited for."""
    ends = _frame_ends(monkeypatch, Clock(), [1e-3] * 9, [100.0] * 3 + [0.0] * 3 + [200.0] * 3)
    lengths = [b - a for a, b in zip(ends, ends[1:], strict=False)]
    assert lengths == pytest.approx([0.01, 0.01, 1e-3, 1e-3, 1e-3, 1e-3, 0.005, 0.005])


@pytest.mark.parametrize("button,wait", [(None, 1 / 120), ("At most 240 FPS", 1 / 240), ("No limit", None),
                                         ("At most 120 FPS", 1 / 120)])
def test_the_cap_limits_the_frame_rate_but_not_the_time_step(start, monkeypatch, button, wait):
    app, frame = start()
    clock = Clock()
    monkeypatch.setattr(A, "time", clock)
    frame(*([button] if button else []))
    steps = []
    step = app.engine.step

    def recorded(dt, window):
        steps.append(dt)
        clock.now += 1e-3                           # what a frame takes
        app.window.running = len(steps) < 3
        return step(dt, window)
    monkeypatch.setattr(app.engine, "step", recorded)
    app.run()
    assert steps == [1 / 120] * 3
    assert clock.slept == pytest.approx([] if wait is None else [wait - 1e-3] * 2)      # the first one sets the schedule


def test_only_the_caps_on_offer_can_be_set(start):
    app, _ = start()
    with pytest.raises(ValueError, match="FPS cap"):
        app.session.set_fps_cap(75.0)
    assert app.controls.fps_cap == 120.0


@pytest.mark.parametrize("settings,offered,active", [
    ({}, ["At most 120 FPS", "At most 240 FPS", "No limit"], 120.0),
    ({"fps_cap": 0.0}, ["At most 120 FPS", "At most 240 FPS", "No limit"], 0.0),
    ({"fps_cap": 90.0, "fps_target": 60.0}, ["At most 60 FPS", "At most 90 FPS", "At most 240 FPS", "No limit"], 90.0)])
def test_the_caps_on_offer(start, settings, offered, active):
    app, frame = start(**settings)
    assert app.controls.fps_cap == active
    buttons = []
    app.window.gui.checkbox = lambda label, value: buttons.append(label) or value
    app.session.fps = 100.0
    assert f"Frame rate: 100.0 FPS ({f'at most {active:g}' if active else 'no limit'})" in frame()
    assert [label for label in buttons if label.startswith(("At most", "No limit"))] == offered
