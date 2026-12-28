"""InputController, KeyEdges and the panel, driven by a scripted fake window and a fake ImGui (no GGUI)."""
import ctypes
import math
from types import SimpleNamespace

import numpy as np
import pytest
import taichi as ti

from particle_mesh.params import PARAMS
from particle_mesh.physics import registry
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.ui.commands import ZOOM_STEP
from particle_mesh.ui.gestures import Gesture, PanelGuard
from particle_mesh.ui.image_loader import Images
from particle_mesh.ui.input import (
    COMMAND_KEYS,
    HELD_KEYS,
    KEY_ZOOM_RATE,
    MAX_KEY_DT,
    WHEEL_ZOOM_STEP,
    InputController,
    KeyEdges,
)
from particle_mesh.ui.panel import Panel, forget_windows
from particle_mesh.ui.win32 import KeyPress
from support import TEST_SETTINGS, WORLD_H, WORLD_W, make_session

W, H = 1000, 500
BRUSH = TEST_SETTINGS.param("brush_radius")
LIMITS = BRUSH.low, BRUSH.high
LMB, RMB, MMB, CTRL, SPACE = ti.ui.LMB, ti.ui.RMB, ti.ui.MMB, ti.ui.CTRL, ti.ui.SPACE
PANEL, SCENE = (0.1, 0.5), (0.5, 0.5)


class FakeWindow:
    def __init__(self):
        self.held = set()
        self.cursor = (0.5, 0.5)
        self.events = []
        self.running = True

    def is_pressed(self, key):
        return key in self.held

    def get_cursor_pos(self):
        return self.cursor

    def get_events(self):
        events, self.events = self.events, []
        return events


class FakeEngine:
    def __init__(self, solver="pm"):
        self.solver = SimpleNamespace(has_field=solver == "pm")
        self.num_active = self.live_count = 0
        self.erased = 0             # strokes that have ended

    def end_erasing(self):
        self.erased += 1


class FakeClock:
    """Scripted frame clock: every call advances by `step` seconds (120 FPS by default)."""

    def __init__(self, step=1.0 / 120.0):
        self.t = 0.0
        self.step = step

    def __call__(self):
        self.t += self.step
        return self.t


@pytest.fixture
def rig():
    window = FakeWindow()
    camera = SimulationCamera(W, H, 8192, 8192)
    wheel = SimpleNamespace(notches=0.0)

    def take():
        n, wheel.notches = wheel.notches, 0.0
        return n

    clock = FakeClock()
    engine = FakeEngine()
    session = make_session(engine, camera=camera, clock=clock)
    controller = InputController(window, wheel=take, clock=clock)

    def frame(held=(), cursor=None, notches=0.0):
        window.held = set(held)
        if cursor is not None:
            window.cursor = cursor
        wheel.notches += notches
        return controller.process(session)

    def settle():
        """The camera arrives."""
        while camera.gliding:
            frame()

    return SimpleNamespace(window=window, camera=camera, controls=session.controls, engine=engine, view=session.view,
                           frame=frame, settle=settle, clock=clock, wheel=wheel, session=session)


def test_key_edges_rising_edge_only():
    w = FakeWindow()
    k = KeyEdges(w, ('a',))
    w.held = {'a'}
    k.update()
    assert k.pressed('a') and k.held('a')
    k.update()
    assert not k.pressed('a') and k.held('a')
    w.held = set()
    k.update()
    assert not k.pressed('a') and not k.held('a')


def test_toggles_fire_once_per_press(rig):
    rig.frame(held={'p', 'f', ti.ui.RIGHT})
    rig.frame(held={'p', 'f', ti.ui.RIGHT})
    assert rig.view.show_potential and rig.view.show_field and rig.view.palette == 1
    rig.frame(held={ti.ui.LEFT})
    assert rig.view.palette == 0


def test_pm_only_toggles_ignored_in_nbody(rig):
    rig.engine.solver.has_field = False
    rig.frame(held={'p', 'f'})
    assert not rig.view.show_potential and not rig.view.show_field


def test_m_toggles_panel_and_arrow_click_reopens(rig):
    rig.frame(held={'m'})
    assert not rig.controls.ui_open
    rig.frame(held=(), cursor=(0.02, 0.97))
    assert not rig.controls.ui_open
    assert not rig.frame(held={ti.ui.LMB}, cursor=(0.02, 0.97)).spawn   # the arrow is a UI element while it is there
    assert rig.controls.ui_open


def test_the_second_escape_quits(rig):
    """The first one only asks, unless it finds something to cancel."""
    def escape():
        intent = rig.frame(held={ti.ui.ESCAPE})
        assert intent is not None                   # the frame still completes
        rig.frame()
        return rig.session.quit
    assert not escape() and rig.session.notices.current.text == "Press Esc again to quit"
    rig.clock.t += 2.1                              # too late: it asks again
    assert rig.session.notices.current is None and not escape()
    assert rig.session.notices.current.text == "Press Esc again to quit"
    assert escape()


def test_escape_first_cancels_whatever_there_is(rig):
    """And what it cancelled is no reason to quit at the next one."""
    def escape(*buttons):
        rig.frame(held={ti.ui.ESCAPE, *buttons}, cursor=SCENE)
        rig.frame(held=set(buttons))
        return rig.session.quit
    rig.controls.help_open = True
    assert not escape()
    assert not rig.controls.help_open
    assert not escape() and rig.session.notices.current.text == "Press Esc again to quit"
    rig.controls.help_open = True
    assert rig.frame(held={LMB}, cursor=SCENE).spawn
    assert not escape(LMB)                          # ends the stroke, with the button still down...
    assert not rig.frame(held={LMB}).spawn and rig.controls.help_open
    rig.frame()
    assert rig.frame(held={LMB}).spawn              # ...and the next press starts another one
    rig.frame()
    assert not escape() and not rig.controls.help_open
    assert not escape()
    assert escape()


def test_help_that_cannot_be_seen_does_not_count(rig):
    """M hid the panel, and the list with it."""
    def tap(key):
        rig.frame(held={key})
        rig.frame()
        return rig.controls.ui_open, rig.controls.help_open
    assert tap("h") == (True, True) and tap("m") == (False, True)
    assert tap("h") == (True, True) and tap("h") == (True, False)
    tap("h")
    tap("m")
    tap(ti.ui.ESCAPE)
    assert rig.session.notices.current.text == "Press Esc again to quit"


def test_ctrl_q_quits_and_q_does_not(rig):
    rig.frame(held={"q"})
    rig.frame()
    assert not rig.session.quit
    rig.frame(held={ti.ui.CTRL, "q"})
    assert rig.session.quit


def test_what_is_typed_into_a_slider_runs_no_command(rig):
    """ImGui opens a text field on Ctrl + click and sees the same keys as we do."""
    def tap(key):
        z = rig.camera.zoom
        rig.frame(held={key})
        rig.frame()
        return rig.view.show_field or rig.session.quit or rig.camera.zoom != z or rig.session.notices.current is not None
    rig.frame(held={ti.ui.CTRL})
    rig.frame(held={ti.ui.CTRL, LMB}, cursor=PANEL)
    rig.frame()
    assert not any(map(tap, ("f", ti.ui.TAB, ti.ui.UP, ti.ui.RIGHT, ti.ui.RETURN)))
    assert tap("f")                                 # Enter was the end of it
    rig.view.show_field = False
    rig.frame(held={ti.ui.CTRL, LMB}, cursor=PANEL)
    rig.frame()
    assert not tap(ti.ui.ESCAPE)                    # this one closed the text field
    rig.frame(held={ti.ui.CTRL, LMB}, cursor=PANEL)
    rig.frame()
    rig.frame(held={LMB}, cursor=PANEL)             # so does a click anywhere
    rig.frame()
    assert tap("f")
    rig.view.show_field = False
    rig.frame(held={ti.ui.CTRL, LMB}, cursor=SCENE)     # a zoom drag, no text field
    rig.frame()
    assert tap("f")


def test_tab_opens_a_text_field_only_while_the_panel_has_the_focus(rig):
    """As in ImGui: after the panel appeared or was clicked, and not after a click on the scene."""
    def typed():
        for key in (ti.ui.TAB, "f"):
            rig.frame(held={key})
            rig.frame()
        shown, rig.view.show_field = rig.view.show_field, False
        rig.frame(held={ti.ui.RETURN})
        rig.frame()
        return not shown
    assert typed() and typed()                      # it has it from the start
    rig.frame(held={MMB}, cursor=SCENE)
    rig.frame()
    assert not typed()
    rig.frame(held={LMB}, cursor=PANEL)
    rig.frame()
    assert typed()
    for open_ in (False, True):
        rig.frame(held={"m"}, cursor=SCENE)
        rig.frame()
        assert rig.controls.ui_open == open_ and typed() == open_


def test_the_right_ctrl_key_is_one_too():
    """GGUI only knows the left one."""
    window, session = FakeWindow(), make_session(FakeEngine())
    hook = SimpleNamespace(ctrl=True, keys=[], take_wheel=lambda: 0.0, take_text=lambda: "", ctrl_held=lambda: hook.ctrl)
    hook.take_keys = lambda: hook.keys
    controller = InputController(window, hook)
    window.held, window.cursor = {LMB}, PANEL
    controller.process(session)
    hook.ctrl, hook.keys, window.held = False, [KeyPress("n")], set()
    controller.process(session)
    assert not session.playback.paused              # it was typed into the text field
    hook.ctrl, hook.keys, window.held, window.cursor = True, [], {LMB}, SCENE
    assert not controller.process(session).spawn and session.gesture.owner is Gesture.ZOOM


def test_a_hook_reports_every_key_once():
    """With one, no command key is read from GGUI as well."""
    window, engine = FakeWindow(), FakeEngine()
    hook = SimpleNamespace(keys=[], text="", take_wheel=lambda: 0.0, ctrl_held=lambda: False)
    hook.take_keys = lambda: [hook.keys.pop(0) for _ in range(len(hook.keys))]
    hook.take_text = lambda: hook.text
    session, controller = make_session(engine), InputController(window, hook)
    assert set(controller.keys.keys) == set(HELD_KEYS)
    assert set(InputController(window).keys.keys) == set(HELD_KEYS) | set(COMMAND_KEYS)
    window.held = {"f"}
    hook.keys = [KeyPress("f"), KeyPress("f", repeat=True)]
    controller.process(session)
    controller.process(session)
    assert session.view.show_field                  # once
    hook.keys = [KeyPress("f", ctrl=True)]          # not a chord of ours
    controller.process(session)
    assert session.view.show_field and not session.controls.help_open
    hook.text = "?"
    controller.process(session)
    assert session.controls.help_open


@pytest.mark.parametrize("pan_keys", [{ti.ui.SPACE, ti.ui.LMB}, {ti.ui.MMB}])
def test_pan_drag(rig, pan_keys):
    ref = SimulationCamera(W, H, 8192, 8192)
    rig.frame(held=pan_keys, cursor=(0.5, 0.5))                # first frame only latches
    assert (rig.camera.cam_x, rig.camera.cam_y) == (ref.cam_x, ref.cam_y)
    intent = rig.frame(held=pan_keys, cursor=(0.6, 0.4))
    ref.pan((0.6 - 0.5) * W, (0.4 - 0.5) * H)
    assert (rig.camera.cam_x, rig.camera.cam_y) == pytest.approx((ref.cam_x, ref.cam_y))
    assert not intent.spawn


def test_ctrl_lmb_zoom_about_drag_start(rig):
    ref = SimulationCamera(W, H, 8192, 8192)
    rig.frame(held={ti.ui.CTRL, ti.ui.LMB}, cursor=(0.3, 0.5))       # press latches the anchor
    intent = rig.frame(held={ti.ui.CTRL, ti.ui.LMB}, cursor=(0.3, 0.6))
    rig.frame(held={ti.ui.CTRL, ti.ui.LMB}, cursor=(0.35, 0.7))     # anchor stays where the drag started
    ref.zoom_around_mouse(0.3 * W, 0.5 * H, math.exp((0.6 - 0.5) * 5.0))
    ref.zoom_around_mouse(0.3 * W, 0.5 * H, math.exp((0.7 - 0.6) * 5.0))
    assert rig.camera.zoom == pytest.approx(ref.zoom)
    assert (rig.camera.cam_x, rig.camera.cam_y) == pytest.approx((ref.cam_x, ref.cam_y))
    assert not intent.spawn                                             # Ctrl+LMB never spawns


def test_ctrl_rmb_resizes_brush_with_clamp(rig):
    r0 = rig.controls.radius
    z0 = rig.camera.zoom
    rig.frame(held={ti.ui.CTRL, ti.ui.RMB}, cursor=(0.5, 0.5))
    intent = rig.frame(held={ti.ui.CTRL, ti.ui.RMB}, cursor=(0.5, 0.55))
    assert rig.controls.radius == pytest.approx(min(LIMITS[1], r0 * math.exp(0.05 * 5.0)))
    assert not intent.erase and rig.camera.zoom == z0                   # Ctrl+RMB never erases or zooms
    rig.frame(held={ti.ui.CTRL, ti.ui.RMB}, cursor=(0.5, 5.0))
    assert rig.controls.radius == LIMITS[1]
    rig.frame(held={ti.ui.CTRL, ti.ui.RMB}, cursor=(0.5, -5.0))
    assert rig.controls.radius == LIMITS[0]


def test_brush_ring_stays_put_while_resizing(rig):
    """During a Ctrl+RMB resize the ring is drawn where the drag started, not at the moving cursor."""
    assert rig.frame(cursor=(0.4, 0.5)).ring_norm == (0.4, 0.5)                       # follows the cursor
    assert rig.frame(held={ti.ui.CTRL, ti.ui.RMB}, cursor=(0.6, 0.5)).ring_norm == (0.6, 0.5)
    assert rig.frame(held={ti.ui.CTRL, ti.ui.RMB}, cursor=(0.62, 0.6)).ring_norm == (0.6, 0.5)
    assert rig.frame(held={ti.ui.CTRL, ti.ui.RMB}, cursor=(0.7, 0.8)).ring_norm == (0.6, 0.5)
    assert rig.frame(cursor=(0.7, 0.8)).ring_norm == (0.7, 0.8)                       # released: follows again


def test_z_no_longer_steers_the_view(rig):
    z0, r0 = rig.camera.zoom, rig.controls.radius
    rig.frame(held={'z', ti.ui.LMB}, cursor=(0.5, 0.5))
    intent = rig.frame(held={'z', ti.ui.LMB}, cursor=(0.5, 0.6))
    assert rig.camera.zoom == z0 and rig.controls.radius == r0 and intent.spawn


def test_spawn_and_erase_respect_panel(rig):
    assert not rig.frame(held={ti.ui.LMB}, cursor=(0.1, 0.5)).spawn      # over the panel
    rig.frame()
    intent = rig.frame(held={ti.ui.LMB}, cursor=(0.5, 0.5))
    assert intent.spawn and not intent.erase
    c = rig.controls
    assert intent.spawn_count == max(1, int(math.pi * c.radius ** 2 * c.spawn_density))
    assert intent.world_radius == pytest.approx(c.radius / rig.camera.zoom)
    assert (intent.world_x, intent.world_y) == pytest.approx(rig.camera.screen_to_world(0.5 * W, 0.5 * H))
    intent = rig.frame(held={ti.ui.RMB}, cursor=(0.5, 0.5))
    assert intent.erase and not intent.spawn
    rig.frame()
    assert not rig.frame(held={ti.ui.RMB, ti.ui.CTRL}, cursor=(0.5, 0.5)).erase      # Ctrl steers the brush size


def test_a_stroke_knows_its_first_frame_and_its_end(rig):
    """held: not the first frame of the press. The engine hears of the end of an erase stroke once."""
    def frame(*buttons):
        before = rig.engine.erased
        intent = rig.frame(held=set(buttons), cursor=(0.5, 0.5))
        return intent.spawn, intent.erase, intent.held, rig.engine.erased - before == 1
    frame()
    assert [frame(LMB) for _ in range(3)] == [(True, False, False, False), (True, False, True, False), (True, False, True, False)]
    assert not frame()[3]
    assert [frame(RMB) for _ in range(2)] == [(False, True, False, False), (False, True, True, False)]
    assert frame()[3] and not frame()[3]
    frame(RMB)
    assert frame(LMB) == (True, False, False, True)         # one stroke right after the other
    frame()
    frame(RMB)
    assert frame(RMB, ti.ui.ESCAPE) == (False, False, True, True) and not frame(RMB)[3] and not frame()[3]


# ---- a gesture belongs to whoever got the press



@pytest.mark.parametrize("button,action", [(LMB, "spawn"), (RMB, "erase")])
def test_slider_drag_past_the_panel_edge_does_not_paint(rig, button, action):
    frames = [rig.frame(held={button}, cursor=(x, 0.5)) for x in (0.1, 0.14, 0.3, 0.5)]
    assert not any(f.spawn or f.erase for f in frames)
    rig.frame()
    assert getattr(rig.frame(held={button}), action)


def test_releasing_space_first_does_not_paint(rig):
    rig.frame(held={SPACE, LMB}, cursor=SCENE)
    rig.frame(held={SPACE, LMB}, cursor=(0.6, 0.5))
    x = rig.camera.cam_x
    assert not rig.frame(held={LMB}, cursor=(0.7, 0.5)).spawn
    assert rig.camera.cam_x != x                                    # still panning
    rig.frame()
    assert rig.frame(held={LMB}).spawn


@pytest.mark.parametrize("button,read", [(LMB, lambda r: r.camera.zoom), (RMB, lambda r: r.controls.radius)],
                         ids=["zoom", "brush size"])
def test_releasing_ctrl_first_continues_the_drag(rig, button, read):
    rig.frame(held={CTRL, button}, cursor=SCENE)
    rig.frame(held={CTRL, button}, cursor=(0.5, 0.52))
    before = read(rig)
    intent = rig.frame(held={button}, cursor=(0.5, 0.54))
    assert not intent.spawn and not intent.erase
    assert read(rig) == pytest.approx(before * math.exp(0.02 * 5.0))


@pytest.mark.parametrize("held", [{CTRL, LMB}, {CTRL, RMB}, {MMB}, {SPACE, LMB}],
                         ids=["zoom", "brush size", "middle", "space"])
def test_view_drags_that_start_on_the_panel_do_nothing(rig, held):
    cam = rig.camera
    before = (cam.cam_x, cam.cam_y, cam.zoom, rig.controls.radius)
    for cursor in (PANEL, (0.12, 0.6), (0.5, 0.7), (0.8, 0.2)):
        intent = rig.frame(held=held, cursor=cursor)
        assert not intent.spawn and not intent.erase
    assert (cam.cam_x, cam.cam_y, cam.zoom, rig.controls.radius) == before


def test_arrow_click_dragged_away_opens_the_panel_and_nothing_else(rig):
    rig.controls.ui_open = False
    for x in (0.02, 0.1, 0.5):
        assert not rig.frame(held={LMB}, cursor=(x, 0.97)).spawn
        assert rig.controls.ui_open


def test_a_brush_drag_pauses_over_the_panel(rig):
    assert [rig.frame(held={LMB}, cursor=c).spawn for c in (SCENE, PANEL, SCENE)] == [True, False, True]


def test_ctrl_during_an_erase_does_not_interrupt_it(rig):
    r0 = rig.controls.radius
    rig.frame(held={RMB}, cursor=SCENE)
    assert rig.frame(held={RMB, CTRL}, cursor=(0.5, 0.6)).erase and rig.controls.radius == r0


def test_other_buttons_need_a_press_of_their_own(rig):
    rig.frame(held={LMB}, cursor=SCENE)
    intent = rig.frame(held={LMB, RMB})
    assert intent.spawn and not intent.erase
    intent = rig.frame(held={RMB})                                  # held since before the spawn ended
    assert not intent.spawn and not intent.erase
    rig.frame()
    assert rig.frame(held={RMB}).erase


def test_one_gesture_ends_and_the_next_starts_in_the_same_frame(rig):
    assert rig.frame(held={LMB}, cursor=SCENE).spawn
    intent = rig.frame(held={RMB})
    assert intent.erase and not intent.spawn


def test_zoom_out_stops_at_the_mesh_size(rig):
    """It goes on until all of the mesh is in view (drag or arrow keys)."""
    cam = rig.camera
    assert cam.min_zoom == pytest.approx(0.95 * H / 8192)      # a wide window
    for _ in range(5):
        rig.frame(held={ti.ui.CTRL, ti.ui.LMB}, cursor=(0.5, 1.0))
        rig.frame(held={ti.ui.CTRL, ti.ui.LMB}, cursor=(0.5, 0.0))
        rig.frame()
    assert cam.zoom == pytest.approx(cam.min_zoom)
    assert 8192 * cam.zoom <= min(2 * W, H)                # all of it is in view
    for _ in range(50):
        rig.frame(held={ti.ui.DOWN})
    assert cam.zoom == pytest.approx(cam.min_zoom)
    for _ in range(5):
        rig.frame(held={ti.ui.CTRL, ti.ui.LMB}, cursor=(0.5, 0.0))
        rig.frame(held={ti.ui.CTRL, ti.ui.LMB}, cursor=(0.5, 1.0))
        rig.frame()
    assert cam.zoom == cam.max_zoom


def test_camera_ignores_bad_zoom_factors():
    cam = SimulationCamera(W, H, 8192, 8192)
    before = (cam.cam_x, cam.cam_y, cam.zoom)
    for factor in (0.0, -2.0, float("nan"), float("inf")):
        cam.zoom_around_mouse(10.0, 10.0, factor)
    assert (cam.cam_x, cam.cam_y, cam.zoom) == before


def test_reset_shows_no_more_than_the_mesh():
    cam = SimulationCamera(W, H, 400, 400)                 # mesh smaller than the window
    assert cam.zoom == pytest.approx(W / 400) and cam.min_zoom < cam.zoom
    assert cam.cam_x == pytest.approx(0.0) and cam.cam_y == pytest.approx((400 - H / cam.zoom) / 2)


def test_keyboard_zoom(rig):
    z0 = rig.camera.zoom
    rig.frame(held={ti.ui.UP})
    assert rig.camera.zoom == pytest.approx(z0 * 1.02)            # 1.02x per frame at 120 FPS, as before
    rig.frame(held={ti.ui.DOWN})
    assert rig.camera.zoom == pytest.approx(z0)


@pytest.mark.parametrize("fps", [30.0, 120.0, 240.0])
def test_keyboard_zoom_is_frame_rate_independent(rig, fps):
    """One second of holding Up zooms by the same factor at any frame rate (it was 1.02x per frame)."""
    rig.clock.step = 1.0 / fps
    rig.frame()                                                    # latch the clock
    z0 = rig.camera.zoom
    for _ in range(int(fps)):
        rig.frame(held={ti.ui.UP})
    assert rig.camera.zoom == pytest.approx(z0 * math.exp(KEY_ZOOM_RATE))


def test_keyboard_zoom_ignores_long_stalls(rig):
    rig.frame()
    z0 = rig.camera.zoom
    rig.clock.step = 5.0                                           # a 5 s hitch must not jump the zoom
    rig.frame(held={ti.ui.UP})
    assert rig.camera.zoom == pytest.approx(z0 * math.exp(KEY_ZOOM_RATE * MAX_KEY_DT))


def test_wheel_zooms_towards_the_cursor(rig):
    ref = SimulationCamera(W, H, 8192, 8192)
    under = ref.screen_to_world(0.7 * W, 0.3 * H)
    for _ in range(3):              # on the way there, too, the point under the cursor stays and the brush is where it is seen
        intent = rig.frame(cursor=(0.7, 0.3), notches=2.0 if not rig.camera.gliding else 0.0)
        assert rig.camera.gliding
        assert rig.camera.screen_to_world(0.7 * W, 0.3 * H) == pytest.approx(under)
        assert (intent.world_x, intent.world_y) == rig.camera.screen_to_world(0.7 * W, 0.3 * H)
        assert intent.world_radius == rig.controls.radius / rig.camera.zoom
    rig.settle()
    intent = rig.frame()
    ref.zoom_around_mouse(0.7 * W, 0.3 * H, WHEEL_ZOOM_STEP ** 2)
    assert rig.camera.zoom == pytest.approx(ref.zoom)
    assert (rig.camera.cam_x, rig.camera.cam_y) == pytest.approx((ref.cam_x, ref.cam_y))
    # the world point under the cursor stays put, and the brush maps through the new zoom
    assert (intent.world_x, intent.world_y) == pytest.approx(rig.camera.screen_to_world(0.7 * W, 0.3 * H))
    rig.frame(cursor=(0.7, 0.3), notches=-2.0)
    rig.settle()
    assert rig.camera.zoom == pytest.approx(SimulationCamera(W, H, 8192, 8192).zoom)
    assert not intent.spawn and not intent.erase


@pytest.mark.parametrize("fps", [60.0, 240.0])
@pytest.mark.parametrize("speed", [0.0, 0.3])
@pytest.mark.parametrize("held", [{MMB}, {SPACE, LMB}], ids=["middle", "space"])
def test_the_wheel_zooms_during_a_pan(rig, held, speed, fps):
    """All the way, and the point under the cursor stays under it. speed: of the drag, in window widths per second."""
    rig.clock.step = 1.0 / fps
    x = 0.4
    rig.frame(held=held, cursor=(x, 0.5))
    under = rig.camera.screen_to_world(x * W, 0.5 * H)
    for i in range(int(fps)):
        x += speed / fps
        rig.frame(held=held, cursor=(x, 0.5), notches=1.0 if i < 5 else 0.0)
        assert rig.camera.screen_to_world(x * W, 0.5 * H) == pytest.approx(under)
    assert rig.camera.zoom == pytest.approx(WHEEL_ZOOM_STEP ** 5) and not rig.camera.gliding


@pytest.mark.parametrize("held", [{MMB}, {CTRL, LMB}], ids=["pan", "zoom"])
def test_a_drag_that_is_held_still_does_not_stop_a_reset(rig, held):
    rig.camera.zoom_around_mouse(500.0, 250.0, 50.0)
    rig.frame(held=held, cursor=SCENE)
    for _ in range(60):
        rig.frame(held={"r", *held} - {CTRL})         # which may be let go before the button
    assert rig.camera.zoom == 1.0


def test_wheel_over_the_panel_does_not_zoom(rig):
    z0 = rig.camera.zoom
    rig.frame(cursor=(0.05, 0.5), notches=3.0)                     # over the panel: ImGui scrolls instead
    rig.frame(cursor=(0.6, 0.5))                                   # the notches were consumed, not deferred
    assert rig.camera.zoom == z0


def test_wheel_respects_zoom_limits(rig):
    rig.frame(cursor=(0.6, 0.5), notches=-100.0)
    rig.settle()
    assert rig.camera.zoom == pytest.approx(rig.camera.min_zoom)
    rig.frame(cursor=(0.6, 0.5), notches=1000.0)
    rig.settle()
    assert rig.camera.zoom == rig.camera.max_zoom


def test_r_resets_camera(rig):
    rig.camera.pan(100.0, 50.0)
    rig.frame(held={'r'})
    rig.settle()
    ref = SimulationCamera(W, H, 8192, 8192)
    ref.free_area = (TEST_SETTINGS.ui_width * W, 0.0, W, H)         # beside the panel
    ref.reset()
    assert (rig.camera.cam_x, rig.camera.cam_y, rig.camera.zoom) == (ref.cam_x, ref.cam_y, ref.zoom)


class FakeImGui:
    """Records sliders and returns scripted values; buttons and checkboxes in `press` report a click. A slider goes by its label or, if
    that has one, by the name after ###."""

    def __init__(self, values, press=()):
        self.values = values
        self.press = set(press)
        self.sliders = []
        self.texts = []

    def begin(self, *a):
        pass

    def end(self):
        pass

    def text(self, line):
        self.texts.append(line)

    def button(self, label):
        return label in self.press

    def checkbox(self, label, value):
        return value != (label in self.press)

    def slider_float(self, label, value, lo, hi):
        name = label.split("###")[-1]
        self.sliders.append(name)
        return self.values.get(name, value)


def _panel(make_engine, **options):
    """(session, render): a real engine, and a function that draws the panel with a fake ImGui and returns that."""
    session = make_session(make_engine(0), **options)

    def render(gui):
        Panel().render(gui, session)
        return gui
    return session, render


def test_panel_writes_controls_in_place(make_engine):
    session, render = _panel(make_engine)
    render(FakeImGui({"brush_radius": 2.0, "spawn_velocity": -1.0, "spawn_density": -0.5, "time_scale": 0.5}))
    controls = session.controls
    assert (controls.radius, controls.spawn_vel, controls.spawn_density, controls.time_scale) == pytest.approx(
        (100.0, -1.0, 10.0 ** -0.5, 10.0 ** 0.5))           # those with a logarithmic scale slide by the exponent


def test_panel_zoom_slider_and_buttons(make_engine):
    session, render = _panel(make_engine)
    cam, ui_w = session.camera, TEST_SETTINGS.ui_width
    centre = (ui_w + (1 - ui_w) / 2) * cam.width, cam.height / 2
    world_before = cam.screen_to_world(*centre)
    render(FakeImGui({"Zoom (log2)": 3.0}))
    assert cam.zoom == pytest.approx(8.0)
    assert cam.screen_to_world(*centre) == pytest.approx(world_before)     # zooms about the scene centre
    render(FakeImGui({}, press={"Zoom In"}))
    session.move_camera(1.0)
    assert cam.zoom == pytest.approx(8.0 * ZOOM_STEP)
    render(FakeImGui({}, press={"Zoom Out"}))
    session.move_camera(1.0)
    assert cam.zoom == pytest.approx(8.0)
    render(FakeImGui({"Zoom (log2)": -100.0}))
    assert cam.zoom == pytest.approx(cam.min_zoom)


def test_panel_in_lennard_jones_mode(make_engine):
    """It says when a dense scene weakens the force."""
    session, render = _panel(make_engine)
    engine = session.engine
    engine.set_potential("lennard_jones")
    texts = render(FakeImGui({"epsilon": 3.0})).texts
    assert engine.epsilon == pytest.approx(1000.0)
    assert not any("Dense scene" in line for line in texts)
    engine.crowding._seen.value = 190
    texts = render(FakeImGui({"sigma": 80.0})).texts
    assert engine.sigma == 80.0
    assert "Dense scene: force divided by 190" in texts


def test_the_panel_lists_the_keys_on_demand(make_engine):
    session, render = _panel(make_engine)
    assert not any("Esc" in line for line in render(FakeImGui({})).texts)
    render(FakeImGui({}, press={"Keys"}))
    texts = render(FakeImGui({})).texts
    assert "Esc: Cancel" in texts and "Left button: Paint" in texts
    render(FakeImGui({}, press={"Keys"}))
    assert not session.controls.help_open


def test_the_panel_says_what_a_command_did(make_engine):
    session, render = _panel(make_engine)
    session.notices.say("Something happened")
    assert render(FakeImGui({})).texts[0] == "Something happened"


def test_images_are_offered_by_name(make_engine):
    files, loaded = ["b.png"], []
    images = Images(browse=lambda: ("C:/x/c.png", "c.png"), scan=lambda: list(files), load=lambda path, *a: loaded.append(path) or [])
    session, render = _panel(make_engine, images=images)
    render(FakeImGui({}, press={"Spawn b.png", "Browse Image (Explorer)..."}))
    files[:] = ["a.png", "c.png"]
    render(FakeImGui({}, press={"Spawn c.png", "Rescan Images"}))
    assert loaded == ["b.png", "C:/x/c.png"] and session.engine.num_active == 0
    assert images.offered == [("C:/x/c.png", "c.png"), ("a.png", "a.png")]


class Float32Gui(FakeImGui):
    """Returns every value as ImGui does, which works in float32 and rounds what is dragged to three decimals
    (SliderBehaviorT in imgui_widgets.cpp)."""

    def slider_float(self, label, value, lo, hi):
        new = super().slider_float(label, value, lo, hi)
        return ctypes.c_float(new if new == value else float(f"{new:.3f}")).value


def test_untouched_panel_zoom_slider_never_drifts(make_engine):
    """ImGui returns the slider value as a float32; an untouched slider must leave the camera alone."""
    session, render = _panel(make_engine)
    cam = session.camera
    cam.zoom_around_mouse(123.0, 45.0, 1.2345678)
    before = (cam.cam_x, cam.cam_y, cam.zoom)
    for _ in range(20):
        render(Float32Gui({}))
    assert (cam.cam_x, cam.cam_y, cam.zoom) == before


def test_untouched_sliders_never_drift(make_engine):
    """Every value is one that float32 cannot hold, and stays exactly that until its slider moves."""
    session, render = _panel(make_engine)
    engine = session.engine
    engine.pressure_model = "polytropic"
    targets = [(session._owners[spec.owner], spec.attribute) for spec in PARAMS.values()]
    for target, name in targets:
        setattr(target, name, 1.1)
    seen = set()
    for potential in registry.POTENTIALS:
        engine.potential_type = potential
        for _ in range(3):
            seen |= set(render(Float32Gui({})).sliders)
    assert seen == {*PARAMS, "Zoom (log2)"}
    assert [getattr(target, name) for target, name in targets] == [1.1] * len(targets)


def test_the_panel_shows_what_the_engine_has(make_engine):
    """The engine's values are the only ones: what a command or a test sets is neither hidden nor overwritten."""
    session, render = _panel(make_engine)
    engine = session.engine
    render(Float32Gui({}))
    engine.G, engine.friction, engine.softening_length = 7.7, 0.3, 2.2
    render(Float32Gui({}))
    assert (engine.G, engine.friction, engine.softening_length) == (7.7, 0.3, 2.2)
    render(Float32Gui({"gravity": 0.5, "friction": 0.25}))
    assert (engine.G, engine.friction, engine.softening_length) == (10 ** 0.5, 0.25, 2.2)
    render(Float32Gui({"softening_length": 3.0}))
    assert engine.softening_length == 3.0


@pytest.mark.parametrize("key", PARAMS)
def test_the_ends_of_a_slider_are_exact(make_engine, key):
    """ImGui's log10(8192) is 3.913, and that would be a force range of 8184.65 instead of none."""
    session, render = _panel(make_engine)
    session.engine.pressure_model = "polytropic"
    session.engine.potential_type = next((kind for kind, row in registry.POTENTIALS.items() if key in row.params), "gravity")
    spec = PARAMS[key]
    owner = session._owners[spec.owner]
    scale = math.log10 if spec.scale == "log" else float
    for end in (spec.low, spec.high):
        setattr(owner, spec.attribute, spec.from_unit(0.3))
        render(Float32Gui({key: scale(end)}))
        assert getattr(owner, spec.attribute) == end


def test_a_number_that_is_typed_stays_in_the_range(make_engine):
    """ImGui limits only what is dragged. On a logarithmic slider the number is an exponent, so 500 was an overflow."""
    session, render = _panel(make_engine)
    render(FakeImGui({"brush_radius": 500.0, "gravity_range": 4000.0, "time_scale": -1e30, "friction": math.inf,
                      "Zoom (log2)": 5000.0}))
    assert [session.param(key) for key in ("brush_radius", "gravity_range", "time_scale", "friction")] == [
        1000.0, 8192.0, 0.01, 5.0]
    assert session.camera.zoom == session.camera.max_zoom
    render(FakeImGui({"Zoom (log2)": -5000.0}))
    assert session.camera.zoom == pytest.approx(session.camera.min_zoom)


def test_the_label_shows_what_a_logarithmic_slider_stands_for(make_engine):
    _, render = _panel(make_engine)
    labels = []
    imgui = FakeImGui({})
    imgui.slider_float = lambda label, value, low, high: labels.append(label) or value
    render(imgui)
    assert {"Gravity: 0.64###gravity", "Force range: off###gravity_range", "Drag###friction"} <= set(labels)


# ---------------------------------------------------------------------- the panel's place

WIDTH, HEIGHT = 400.0, 1000.0
TITLE, CORNER, SLIDER = (200.0, 10.0), (395.0, 995.0), (200.0, 500.0)


@pytest.mark.parametrize("grabbed,dropped,moved", [
    (TITLE, (700.0, 300.0), True),              # dragged away
    (TITLE, TITLE, True),                       # folded up
    (CORNER, (900.0, 500.0), True),             # resized
    (SLIDER, (900.0, 500.0), False),            # a slider, pulled beyond its end
    (SLIDER, TITLE, False),
    ((700.0, 10.0), TITLE, False),              # a brush stroke
    ((395.0, 500.0), (395.0, 900.0), False)])   # the scroll bar
def test_a_panel_that_may_have_moved_is_replaced(grabbed, dropped, moved):
    guard = PanelGuard()

    def frame(pressed, held, at):
        guard.update(pressed, held, *at, WIDTH, HEIGHT, True)
        return guard.number
    assert frame(True, True, grabbed) == frame(False, True, dropped) == 0       # not while it is being dragged
    assert frame(False, False, dropped) == frame(False, False, dropped) == moved


def test_showing_the_panel_repairs_it():
    guard, numbers = PanelGuard(), []
    for is_open in (True, True, False, False, True, True, False, True):
        guard.update(False, False, *SLIDER, WIDTH, HEIGHT, is_open)
        numbers.append(guard.number)
    assert numbers == [0, 0, 0, 0, 1, 1, 1, 2]
    # Hidden while it is held by its title, and shown again: two reasons, but no name is ever used twice
    for pressed, held, is_open in ((True, True, True), (False, True, False), (False, True, True), (False, False, True)):
        guard.update(pressed, held, *TITLE, WIDTH, HEIGHT, is_open)
        numbers.append(guard.number)
    assert numbers == sorted(numbers) and numbers[-1] == 4


def test_the_controller_knows_where_the_title_is(rig):
    """The cursor counts from below, the panel from above."""
    for cursor, number in (((0.1, 0.999), 1), ((0.1, 0.001), 1), ((0.1, 0.5), 1), ((0.5, 0.999), 1)):
        rig.frame(held={LMB}, cursor=cursor)
        assert rig.frame(cursor=cursor).panel_number == number


def test_the_panel_uses_the_name_it_is_given(make_engine):
    session, _ = _panel(make_engine)
    names, gui = [], FakeImGui({})
    gui.begin = lambda name, *a: names.append(name)
    Panel().render(gui, session)
    Panel().render(gui, session, 3)
    assert names == ["Simulation Controls##0", "Simulation Controls##3"]


def test_the_panel_is_forgotten_between_runs(tmp_path):
    path = tmp_path / "imgui.ini"
    other = "[Window][Debug##Default]\nPos=60,60\nSize=400,400\nCollapsed=0\n\n"
    mine = "[Window][Simulation Controls{}]\nPos=9,9\nSize=576,2160\nCollapsed=1\n\n"
    path.write_text(mine.format("") + other + mine.format("##0") + mine.format("##12").rstrip())
    forget_windows(str(path))
    assert path.read_text() == other
    forget_windows(str(path))
    forget_windows(str(tmp_path / "missing.ini"))
    assert path.read_text() == other and len(list(tmp_path.iterdir())) == 1


def test_fit_shows_all_particles(make_engine):
    session = make_session(make_engine(5000))
    camera = session.camera
    before = camera.zoom, camera.cam_x, camera.cam_y
    session.fit()
    session._extent.wait()
    session.move_camera(0.05)
    assert camera.gliding and session.notices.current.text == "View fits the particles"
    session.move_camera(1.0)
    assert (camera.zoom, camera.cam_x, camera.cam_y) != before
    left, bottom, _, _ = camera.free_area
    corners = np.array([camera.screen_to_world(left, bottom), camera.screen_to_world(camera.width, camera.height)])
    inside = ((session.engine.pos[:5000].cpu().numpy() - corners[0]) * (corners[1] - session.engine.pos[:5000].cpu().numpy()) > 0)
    assert inside.all(axis=1).mean() > 0.97


def test_fit_without_particles_says_so(rig):
    rig.frame(held={'g'})
    rig.frame()
    assert rig.session.notices.current.text == "There are no particles to show" and not rig.camera.gliding


@pytest.mark.parametrize("known", [True, False])
def test_fit_after_everything_was_erased_says_so(make_engine, known):
    """While paused, erased particles keep their slots. known: whether their number has arrived."""
    session = make_session(make_engine(2000))
    engine = session.engine
    engine.remove_particles(WORLD_W / 2, WORLD_H / 2, 10000.0)
    while known and engine.live_count:
        engine.refresh(1e-3)
    session.fit()
    if session._extent is not None:
        assert not known
        session._extent.wait()
        session.move_camera(0.01)
    assert session.notices.current.text == "There are no particles to show" and not session.camera.gliding
