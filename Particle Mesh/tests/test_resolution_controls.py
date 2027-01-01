"""The choices of the resolution and the frame rate, through the real App.frame: what is asked for is announced in one frame
and done in the next."""
import dataclasses
import time

import pytest
import taichi as ti

from fakes import FakeWindow
from particle_mesh import app as A
from particle_mesh.app import build_app
from particle_mesh.geometry import ViewSpec
from particle_mesh.physics.outcome import Outcome
from particle_mesh.ui import commands
from particle_mesh.ui.menus import frame_rates
from particle_mesh.ui.router import Tap
from support import GRID, TEST_SETTINGS
from test_presenter import PublicCanvas

SETTINGS = dataclasses.replace(TEST_SETTINGS, initial_particles=5000)


class Window(FakeWindow):
    """A window that draws nothing."""

    def __init__(self, title, res, **kwargs):
        super().__init__()
        self.cursor = (0.6, 0.5)
        self.canvas, self.shown = PublicCanvas(), 0

    def get_canvas(self):
        return self.canvas

    def show(self):
        self.shown += 1


@pytest.fixture
def start():
    """start(**settings): an app, and a function that runs these commands and one frame, and returns the sizes that the
    settings show."""
    def make(**overrides):
        app = build_app(dataclasses.replace(SETTINGS, **overrides), window_factory=Window)

        def frame(*ids):
            for id_ in ids:
                commands.run(app.session, id_)
            app.frame()
            app.app_ui._parts.readings._texts.clear()               # they are read again now and then
            app.app_ui.inspector.refresh()
            return tuple(widget.text() for widget in app.app_ui.inspector.widgets if widget.key.endswith(".size"))
        return app, frame
    return make


@pytest.fixture(scope="module")
def one_app():
    """For the tests that change nothing but the frame rate."""
    return build_app(SETTINGS, window_factory=Window)


@pytest.fixture
def shared(one_app):
    cap, one_app.opening = one_app.controls.fps_cap, False
    yield one_app
    one_app.controls.fps_cap, one_app.window.running = cap, True


def _sizes(app):
    return app.engine.physics_multiplier, app.mesh_renderer.render_multiplier


@pytest.mark.parametrize("kernels", ["auto", "torch"])
def test_a_click_is_announced_before_it_blocks(start, kernels):
    app, frame = start(kernel_backend=kernels)
    assert frame() == ("2048 x 2048, cell 4 (x1)", "2880 x 1800 (x1)")
    assert frame("physics.x4", "render.x2") == ("Preparing...", "Preparing...") and _sizes(app) == (1, 1)       # the click
    texts = frame()                                                 # while that is on the screen, first of all in this frame
    assert _sizes(app) == (4, 2) and app.engine.grid == GRID.coarsened(4)
    assert app.mesh_renderer.picture == ViewSpec(2880, 1800, 2)
    assert texts == ("512 x 512, cell 16 (x4)", "1440 x 900 (x2)")
    assert app.window.canvas.images[-1].shape[:2] == (2880, 1800)       # the cards do not get coarser
    assert _sizes(app) == (4, 2) and app.engine.num_active == 5000


def test_the_last_click_counts(start):
    app, frame = start()
    commands.run(app.session, "physics.x2")
    frame("physics.x8", "render.x4")
    frame()
    assert _sizes(app) == (8, 4)
    frame("physics.x1")
    frame()
    assert _sizes(app) == (1, 4)


def test_it_does_not_wait_for_a_hidden_panel(start):
    app, frame = start()
    app.controls.ui_open = False
    frame("physics.x2")
    frame()
    assert _sizes(app) == (2, 1)


def test_it_says_why_a_mesh_cannot_be_had(start, monkeypatch):
    app, frame = start(physics_multiplier=2)

    monkeypatch.setattr(app.engine, "set_physics_multiplier",
                        lambda multiplier: Outcome(multiplier, 2, "No 2048 x 2048 mesh: not enough memory"))
    frame("physics.x1", "render.x2")
    frame()
    notice = app.session.notices.current
    assert (notice.text, notice.level) == ("Not changed. No 2048 x 2048 mesh: not enough memory", "error")
    assert _sizes(app) == (2, 2)                    # the other request is granted all the same
    monkeypatch.undo()
    frame("physics.x1")
    frame()
    assert app.session.notices.current.text == "Physics mesh 2048 x 2048" and _sizes(app) == (1, 2)


@pytest.fixture
def slow_solver(start, monkeypatch):
    """An app whose solver could be faster from 6000 particles on, unless it fails, and what has been done."""
    app, frame = start()
    solver, done = app.engine.solver, []
    monkeypatch.setattr(type(solver), "faster_from", property(lambda _: 6000), raising=False)
    monkeypatch.setattr(type(solver), "prepare_faster", lambda _: done.append(app.window.shown))
    clock = Clock()
    clock.now = 1000.0
    monkeypatch.setattr(A, "time", clock)
    return app, frame, clock, done


def test_a_faster_solver_is_announced_before_it_blocks(slow_solver):
    app, frame, clock, done = slow_solver
    message = "Preparing a faster solver"

    def told():
        return any(notice.text.startswith(message) for notice in app.session.notices.showing)
    app.engine.num_active = 7000                    # they have been painted: nobody is held up for that
    frame()
    clock.now += 10.0
    frame()
    assert not told() and not done
    app.engine.scene_version += 1                   # another scene, but there is a hand on something
    app.router._owner = app.canvas_layer
    app._prepare_faster(clock.now)
    assert not told()
    app.router._owner = None
    frame()
    assert told() and not done
    clock.now += A.FASTER_AFTER + 0.01
    app.router._owner = app.canvas_layer
    app._prepare_faster(clock.now)
    assert not done
    app.router._owner = None
    frame()
    frame()
    assert len(done) == 1


def test_few_particles_wait_for_no_faster_solver(slow_solver, monkeypatch):
    app, frame, clock, done = slow_solver
    app.engine.scene_version += 1
    frame()
    clock.now += 10.0
    frame()
    assert not done and not any("faster" in notice.text for notice in app.session.notices.showing)
    app.engine.num_active = 7000
    app.engine.scene_version += 1

    def fail(_):
        raise RuntimeError("no memory")
    monkeypatch.setattr(type(app.engine.solver), "prepare_faster", fail)
    frame()
    clock.now += 1.0
    frame()
    assert app.session.notices.current.text == "No faster solver: RuntimeError: no memory"


def test_the_rest_is_prepared_between_frames_while_nobody_works(start, monkeypatch):
    app, frame = start()
    monkeypatch.setattr(A.time, "time", lambda: 100.0)        # the frame that counts the last half second prepares nothing
    done, busy = [], [False]
    app._fps_frames = -1 - A.WARM_UP_FRAMES             # as after the start
    app.warming = (done.append(i) or str(i) for i in range(5))
    app.app_ui.takes_keys = lambda: busy[0]
    for _ in range(4 + A.WARM_UP_FRAMES):
        frame()
    assert done == [0, 1, 2], "the first frames are not to be held up"
    busy[0] = True
    frame()
    assert len(done) == 3
    app.controls.resolution.physics = 2                 # its solver is another one: everything for the old one ends before
    frame()
    frame()
    assert len(done) == 5 and _sizes(app) == (2, 1)


def test_the_scene_begins_when_everything_is_prepared(start):
    """It would jerk meanwhile. Who does something does not wait for it."""
    app, frame = start()
    parts = app.warming = iter([str(i) for i in range(4)])
    assert app.opening
    for _ in range(A.WARM_UP_FRAMES + 5):                # one step, so that there is a picture; then the parts
        frame()
        assert app.engine.step_count == 1
    assert next(parts, None) is None and not app.session.playback.paused
    frame()
    assert app.engine.step_count == 2
    app, frame = start()
    frame()
    frame()
    app.window.held = {"g"}
    frame()
    assert app.engine.step_count == 2 and next(app.warming)


def test_space_pauses_while_the_rest_is_prepared(start):
    """It counts when it is let go soon, and the kernel that a part loads can take longer than that."""
    app, frame = start()
    app._fps_frames, slow = 1, []
    app.warming = (slow.append(time.sleep(2 * Tap.SECONDS)) or "a slow one" for _ in range(3))
    frame()
    assert len(slow) == 1
    for held in {ti.ui.SPACE}, set():
        app.window.held = held
        frame()
    assert app.session.playback.paused
    frame()
    assert len(slow) == 2


def _offered(app, kind):
    return [option.label for option in app.app_ui.ui.find(f"{kind}.cells").options if option.enabled()]


def test_only_what_the_mesh_allows_is_offered(start):
    app, frame = start(grid_w=100, grid_h=200)
    frame()
    assert (_offered(app, "physics"), _offered(app, "render")) == (["x1", "x2", "x4"], ["x1", "x2", "x4"])


def test_nbody_has_only_render_cells(start):
    app, frame = start(solver="nbody", nbody_initial_particles=0)
    assert len(frame()) == 1 and _offered(app, "render") == ["x1", "x2", "x4"]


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


@pytest.mark.parametrize("cap,wait", [(None, 1 / 120), (240.0, 1 / 240), (0.0, None), (120.0, 1 / 120)])
def test_the_cap_limits_the_frame_rate_but_not_the_time_step(shared, monkeypatch, cap, wait):
    app, clock = shared, Clock()
    monkeypatch.setattr(A, "time", clock)
    app.frame()
    if cap is not None:
        app.session.set_fps_cap(cap)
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


def test_only_the_caps_on_offer_can_be_set(shared):
    with pytest.raises(ValueError, match="FPS cap"):
        shared.session.set_fps_cap(75.0)
    assert shared.controls.fps_cap == 120.0


@pytest.mark.parametrize("settings,offered,active", [
    ({}, ["At most 120 FPS", "At most 240 FPS", "No limit"], 120.0),
    ({"fps_cap": 0.0}, ["At most 120 FPS", "At most 240 FPS", "No limit"], 0.0),
    ({"fps_cap": 90.0, "fps_target": 60.0}, ["At most 60 FPS", "At most 90 FPS", "At most 240 FPS", "No limit"], 90.0)])
def test_the_caps_on_offer(start, settings, offered, active):
    app, _ = start(**settings)
    assert app.controls.fps_cap == active
    rows = frame_rates(app.session)
    assert [row.label for row in rows] == offered
    assert [row.label for row in rows if row.active()] == [f"At most {active:g} FPS" if active else "No limit"]


def _shown(app):
    """Which of the things that only one solver has are on the cards."""
    app.frame()
    there = {widget.key for panel in app.app_ui.ui.panels for widget in panel.widgets}
    return tuple(key in there for key in ("view", "gas.kind", "physics.cells"))


@pytest.mark.parametrize("first,then", [("pm", "nbody"), ("nbody", "pm")])
def test_everything_follows_another_solver(start, first, then):
    app, frame = start(solver=first, glass=True)
    mesh = first == "pm"
    app.warming = (str(i) for i in range(1000))             # it is not through yet
    frame()
    assert _shown(app) == (mesh,) * 3
    app.view.show_field = mesh
    app.session.set_solver(then)
    frame()
    assert app.engine.settings.solver == first and "Getting ready" in app.session.notices.current.text
    frame()
    assert app.engine.settings.solver == then and app.session.notices.current.text.startswith(app.engine.solver.label)
    assert _shown(app) == (not mesh,) * 3 and not app.view.show_field
    assert next(app.warming) not in map(str, range(1000))   # what the new one needs, and not the rest of the old
    for _ in range(3):
        frame()
    app.session.undo()
    frame()
    frame()
    assert app.engine.settings.solver == first and _shown(app) == (mesh,) * 3


def test_the_glass_belongs_to_the_mesh(start, monkeypatch):
    app, frame = start()
    asked = []
    monkeypatch.setattr(app.mesh_renderer, "set_solver_mode", asked.append)
    app.session.set_solver("nbody")
    frame()
    frame()
    app.session.set_solver("pm")
    frame()
    frame()
    assert asked == [False, app.engine.device.type == "cuda"]
