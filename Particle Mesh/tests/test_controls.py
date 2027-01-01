"""The input reader, the layers and the camera behind them, driven by a scripted fake window (no GGUI)."""
import math

import numpy as np
import pytest
import taichi as ti

from fakes import CTRL, LMB, MMB, PANEL, RMB, SCENE, SHIFT, SPACE, FakeEngine, FakeHook, FakeWindow, H, Hands, ToolNotes, W
from particle_mesh.physics.outcome import Outcome
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.ui import commands
from particle_mesh.ui.canvas_layer import KEY_ZOOM_RATE, RING_COLORS, WHEEL_ZOOM_STEP, Gesture
from particle_mesh.ui.input import COMMAND_KEYS, HELD_KEYS, MAX_KEY_DT, InputReader, KeyEdges
from particle_mesh.ui.kit.events import KeyPress, Wheel
from particle_mesh.ui.readouts import brush_count
from particle_mesh.ui.tools import TOOLS
from support import TEST_SETTINGS, WORLD_H, WORLD_W, depths, make_session

BRUSH = TEST_SETTINGS.param("brush_radius")
LIMITS = BRUSH.low, BRUSH.high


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


def test_m_hides_the_panels_and_says_once_how_to_get_them_back(rig):
    hint, notices = "Press M to show the panels", rig.session.notices
    for is_open in (False, True, False):
        rig.frame(held={'m'})
        rig.frame()
        assert rig.controls.ui_open == is_open
        assert [notice.text for notice in notices.showing] == ([hint] if rig.clock.t < 4.0 else [])
        rig.clock.t += 5.0
    assert rig.frame(held={LMB}, cursor=PANEL).spawn        # it is not in the way any more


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
    rig.controls.page = "help"
    assert not escape()
    assert not rig.controls.page
    assert not escape() and rig.session.notices.current.text == "Press Esc again to quit"
    rig.controls.page = "help"
    assert rig.frame(held={LMB}, cursor=SCENE).spawn
    assert not escape(LMB)                          # ends the stroke, with the button still down...
    assert not rig.frame(held={LMB}).spawn and rig.controls.page
    rig.frame()
    assert rig.frame(held={LMB}).spawn              # ...and the next press starts another one
    rig.frame()
    assert not escape() and not rig.controls.page
    assert not escape()
    assert escape()


def test_escape_warns_if_the_scene_is_not_saved(rig):
    """It closed a painted scene without a word about that."""
    session = rig.session
    session.edited, session.engine.live_count = True, 10
    session.cancel()
    assert session.notices.current.text == "This scene is not saved: Ctrl+S saves it. Press Esc again to quit"
    assert not session.quit
    session.cancel()
    assert session.quit


def test_quitting_asks_once_if_something_would_be_lost(rig):
    session, now = rig.session, [100.0]
    session.clock = lambda: now[0]

    def quits():
        session.quit = False
        commands.run(session, "quit")
        return session.quit
    session.history.record, session.engine.restart = lambda edit: True, lambda: Outcome(0, 0)
    session.engine.num_active = session.engine.live_count = 10
    assert quits()
    session.record("paint")
    assert not quits() and "not saved" in session.notices.current.text
    now[0] += 7.0
    assert not quits()
    now[0] += 5.0
    assert quits()
    session.restart()
    now[0] += 60.0
    assert quits()                                  # it can be made again at any time
    session.record("paint")
    session.engine.num_active = session.engine.live_count = 0
    assert quits()


def test_ctrl_q_quits_and_q_does_not(rig):
    rig.frame(held={"q"})
    rig.frame()
    assert not rig.session.quit
    rig.frame(held={ti.ui.CTRL, "q"})
    assert rig.session.quit


def test_what_a_panel_wants_runs_no_command(rig):
    """While a number is being typed, for example."""
    rig.hands.panel.wants_keys = True
    rig.frame(held={"f", ti.ui.UP})
    assert not rig.view.show_field and rig.camera.zoom == 1.0
    rig.hands.panel.wants_keys = False
    rig.frame(held={ti.ui.UP})
    assert rig.camera.zoom == 1.0                   # held since then: it needs a press of its own
    rig.frame()
    rig.frame(held={"f", ti.ui.UP})
    assert rig.view.show_field and rig.camera.zoom > 1.0


def test_the_right_ctrl_key_is_one_too():
    """GGUI only knows the left one."""
    session, hook = make_session(FakeEngine()), FakeHook()
    hands = Hands(session, hook, ToolNotes())
    hook.ctrl = True
    hands.frame({LMB}, PANEL)
    state, active = hands.panel.seen
    assert state.ctrl and state.left and active
    hands.frame(())
    assert not hands.frame({LMB}, SCENE).spawn and hands.canvas.gesture.owner is Gesture.ZOOM


def test_a_hook_reports_every_key_once():
    """With one, no command key is read from GGUI as well."""
    session, hook = make_session(FakeEngine()), FakeHook()
    hands = Hands(session, hook, ToolNotes())
    assert set(hands.reader.keys.keys) == set(HELD_KEYS)
    assert set(InputReader(FakeWindow(), W, H).keys.keys) == set(HELD_KEYS) | set(COMMAND_KEYS)
    hook.keys = [KeyPress("f"), KeyPress("f", repeat=True)]
    hands.frame({"f"})
    hands.frame()
    assert session.view.show_field                  # once
    hook.keys = [KeyPress("f", ctrl=True)]          # not a chord of ours
    hands.frame()
    assert session.view.show_field and not session.controls.page
    hook.text = "?"
    hands.frame()
    assert session.controls.page


def test_the_reader_counts_from_above():
    """And hands on what was typed, the wheel and that the window has lost the focus."""
    hook, window = FakeHook(), FakeWindow()
    window.cursor, window.held, window.events = (0.25, 0.9), {RMB, SPACE, ti.ui.UP}, ["something"]
    hook.text, hook.wheel, hook.lost_focus = "12", Wheel(2.0, 1.0), True
    ticks = iter((5.0, 5.02, 9.0))
    reader = InputReader(window, W, H, hook, clock=lambda: next(ticks))
    frame = reader.read()
    assert frame.pointer == (250.0, pytest.approx(50.0), False, True, False, False, False, (2.0, 1.0, 0.0), 5.0, True)
    assert frame[1:] == ((), "12", True, False, 1.0 / 120.0, True) and not window.events
    frame = reader.read()
    assert (frame.text, frame.pointer.wheel, frame.lost_focus) == ("", Wheel(), False) and frame.seconds == pytest.approx(0.02)
    assert reader.read().seconds == MAX_KEY_DT


def test_a_window_that_loses_the_focus_lets_go(rig):
    """Space was held for a moment, but that was no tap."""
    session, hook = make_session(FakeEngine()), FakeHook()
    hands = Hands(session, hook, ToolNotes())
    hook.keys = [KeyPress("space")]
    hands.frame({SPACE})
    assert hands.frame({LMB, SPACE}, SCENE).spawn is False
    hands.frame(())
    hands.frame({LMB})
    hook.keys = [KeyPress("space"), KeyPress("up")]
    assert hands.frame({LMB, SPACE, ti.ui.UP}).spawn and hands.router.owner is hands.canvas and hands.router.free("up")
    hook.lost_focus = True
    assert not hands.frame({LMB, SPACE, ti.ui.UP}).spawn and hands.router.owner is None and not hands.router.free("up")
    hands.frame(())
    assert hands.canvas.gesture.owner is None and not session.playback.paused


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
    def ring(held, cursor):
        rig.frame(held=held, cursor=cursor)
        assert rig.hands.canvas.ring.radius == rig.controls.radius
        x, y = rig.hands.canvas.ring.centre
        return x / W, 1.0 - y / H
    rig.frame()
    assert ring((), (0.4, 0.5)) == pytest.approx((0.4, 0.5))                  # follows the cursor
    assert ring({ti.ui.CTRL, ti.ui.RMB}, (0.6, 0.5)) == pytest.approx((0.6, 0.5))
    assert ring({ti.ui.CTRL, ti.ui.RMB}, (0.62, 0.6)) == pytest.approx((0.6, 0.5))
    assert ring({ti.ui.CTRL, ti.ui.RMB}, (0.7, 0.8)) == pytest.approx((0.6, 0.5))
    assert ring((), (0.7, 0.8)) == pytest.approx((0.7, 0.8))                  # released: follows again


def test_the_ring_is_there_only_where_the_brush_would_work(rig):
    """Not before the mouse was moved, not over a panel, and not while the view moves."""
    canvas = rig.hands.canvas

    def there(*held, at=SCENE):
        rig.frame(held=held, cursor=at)
        return canvas.ring is not None
    assert not there() and there(at=(0.4, 0.5)) and there()
    assert not there(at=PANEL) and there(LMB, at=(0.6, 0.5)) and not there(LMB, at=PANEL) and there()
    assert not there(MMB) and there() and not there(CTRL, LMB) and there()
    assert there(CTRL, RMB) and there(CTRL, RMB, at=PANEL)          # it stays where the resize began


def test_the_ring_warns_when_nothing_can_be_added(rig):
    def color(*held):
        rig.frame(held=held, cursor=(0.5, 0.4 + 0.1 * len(held)))
        return next(name for name, value in RING_COLORS.items() if value == rig.hands.canvas.ring.color)
    rig.frame()
    assert color() == "accent"
    rig.session.tell(Outcome(10, 0, "The brush is outside the mesh"))
    rig.session.tell(Outcome(0, 0))                 # between two disks of a stroke
    assert color() == "warning" and color(RMB) == "danger" and color() == "warning"
    rig.clock.t += 5.0                              # nobody says so any more
    assert color() == "accent"
    rig.session.tell(Outcome(10, 0, "The brush is outside the mesh"))
    rig.session.tell(Outcome(10, 10, ""))
    assert color() == "accent"
    rig.engine.editor.is_full = True
    assert color() == "warning"


def test_a_resize_says_how_large_the_brush_is(rig):
    """And what a click would add. Below the ring, where the pointer is not."""
    canvas = rig.hands.canvas
    rig.controls.radius, rig.controls.spawn_density = 100.0, 1.0
    rig.frame()
    rig.frame(cursor=(0.4, 0.5))
    assert canvas.tag is None
    rig.frame(held={CTRL, RMB})
    assert canvas.tag == ("100 px, 31.4 k particles", 0.4 * W, pytest.approx(0.5 * H + 100.0 + 0.02 * H))
    rig.frame()
    assert canvas.tag is None
    rig.controls.tool = "erase"
    rig.frame(held={CTRL, RMB})
    assert canvas.tag[0] == "100 px"


@pytest.mark.parametrize("tool,amount,size", [
    ("paint", "spawn_density", "brush_radius"), ("throw", "spawn_density", "brush_radius"),
    ("picture", "spawn_density", "picture_size"), ("attract", "tool_strength", "brush_radius"),
    ("drag", "tool_strength", "brush_radius"), ("erase", None, "brush_radius"), ("pin", None, "pin_mass"), ("move", None, None)])
def test_the_wheel_with_a_key_changes_the_tool(rig, tool, amount, size):
    """By factors, so that a fine wheel goes as far as a coarse one; and the pointer says for a moment what came of it."""
    session, canvas = rig.session, rig.hands.canvas
    rig.controls.tool, rig.controls.grab = tool, "drag"
    rig.frame(cursor=(0.4, 0.5))
    zoom = rig.camera.zoom
    for key, param, factor, what in ((CTRL, amount, 1.3, "density"), (SHIFT, size, 1.2, "size")):
        if param is None:
            rig.frame({key}, notches=1.0)
            assert canvas.tag[0] == f"{TOOLS[tool].label} has no {what}"
            continue
        spec = session.settings.param(param)
        before = session.param(param)
        rig.frame({key}, notches=-1.0)
        assert session.param(param) == pytest.approx(before / factor)
        for _ in range(4):
            rig.frame({key}, notches=0.25)
        assert session.param(param) == pytest.approx(before)
        assert canvas.tag[0].startswith(f"{spec.label} {spec.text(before)}")
        assert canvas.tag[0].endswith(" particles") == (TOOLS[tool].adds is not None and tool != "picture")
        for notches, end in ((99.0, spec.high), (-99.0, spec.low)):
            rig.frame({key}, notches=notches)
            assert session.param(param) == end
    assert rig.camera.zoom == zoom and depths(session.history) == (0, 0)
    rig.clock.t += 1.0
    rig.frame()
    assert canvas.tag is None


def test_ctrl_goes_before_shift(rig):
    rig.frame(cursor=(0.4, 0.5))
    density, radius = rig.controls.spawn_density, rig.controls.radius
    rig.frame({CTRL, SHIFT}, notches=-2.0)
    assert rig.controls.spawn_density < density and rig.controls.radius == radius


def test_the_wheel_says_why_nothing_changes(rig):
    rig.frame(cursor=(0.4, 0.5))
    rig.controls.tool = "drag"                      # which holds: how hard, nobody asks
    strength = rig.controls.tool_strength
    rig.frame({CTRL}, notches=1.0)
    assert rig.controls.tool_strength == strength and rig.hands.canvas.tag[0] == "Grab has no strength now"


def test_the_wheel_with_a_key_over_a_card_does_nothing(rig):
    rig.frame(cursor=PANEL)
    before = rig.controls.spawn_density, rig.controls.radius, rig.camera.zoom
    for key in (CTRL, SHIFT):
        rig.frame({key}, notches=3.0)
    assert (rig.controls.spawn_density, rig.controls.radius, rig.camera.zoom) == before and rig.hands.canvas.tag is None


def test_the_wheel_with_a_key_while_the_view_moves(rig):
    rig.frame(cursor=(0.4, 0.5))
    rig.frame({MMB})
    corner, radius = rig.camera.cam_x, rig.controls.radius
    rig.frame({MMB, SHIFT}, cursor=(0.5, 0.5), notches=1.0)
    assert rig.camera.cam_x != corner and rig.controls.radius == pytest.approx(1.2 * radius)
    assert rig.hands.canvas.ring is None and rig.hands.canvas.tag == (
        f"Radius {1.2 * radius:g} px, {brush_count(rig.session)}", 0.5 * W, pytest.approx(0.52 * H))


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
    x, y = rig.camera.screen_to_world(0.5 * W, 0.5 * H)
    assert intent.spot == (x, y, c.radius / rig.camera.zoom)
    intent = rig.frame(held={ti.ui.RMB}, cursor=(0.5, 0.5))
    assert intent.erase and not intent.spawn
    rig.frame()
    assert not rig.frame(held={ti.ui.RMB, ti.ui.CTRL}, cursor=(0.5, 0.5)).erase      # Ctrl steers the brush size


def test_a_tool_knows_its_first_frame_and_its_end(rig):
    def frame(*buttons):
        return rig.frame(held=set(buttons), cursor=(0.5, 0.5)).calls
    frame()
    assert [frame(LMB) for _ in range(3)] == [[("paint", "begin")], [("paint", "move")], [("paint", "move")]]
    assert frame() == [("paint", "end")] and frame() == []
    assert [frame(RMB) for _ in range(2)] == [[("erase", "begin")], [("erase", "move")]]
    assert frame(LMB) == [("erase", "end"), ("paint", "begin")]         # one right after the other
    assert frame(LMB, ti.ui.ESCAPE) == [("paint", "cancel")] and frame(LMB) == [] == frame()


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
        spot = rig.frame(cursor=(0.7, 0.3), held={LMB}, notches=2.0 if not rig.camera.gliding else 0.0).spot
        assert rig.camera.gliding
        assert rig.camera.screen_to_world(0.7 * W, 0.3 * H) == pytest.approx(under)
        assert spot[:2] == pytest.approx(rig.camera.screen_to_world(0.7 * W, 0.3 * H))
        assert spot.radius == rig.controls.radius / rig.camera.zoom
    rig.settle()
    ref.zoom_around_mouse(0.7 * W, 0.3 * H, WHEEL_ZOOM_STEP ** 2)
    assert rig.camera.zoom == pytest.approx(ref.zoom)
    assert (rig.camera.cam_x, rig.camera.cam_y) == pytest.approx((ref.cam_x, ref.cam_y))
    rig.frame(cursor=(0.7, 0.3), notches=-2.0)
    rig.settle()
    assert rig.camera.zoom == pytest.approx(SimulationCamera(W, H, 8192, 8192).zoom)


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
    assert rig.camera.zoom == pytest.approx(0.85)     # what the panel leaves of the window


def test_wheel_over_the_panel_does_not_zoom(rig):
    z0 = rig.camera.zoom
    rig.frame(cursor=(0.05, 0.5), notches=3.0)                     # over the panel, which may scroll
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
    ref.free_area = (0.15 * W, 0.0, W, H)                           # beside the panel
    ref.reset(show=(W, H))                                          # the even sheet fills a window
    assert (rig.camera.cam_x, rig.camera.cam_y, rig.camera.zoom) == (ref.cam_x, ref.cam_y, ref.zoom)


def test_another_scene_is_shown_and_a_restart_leaves_the_view_alone(make_engine):
    """Who watches a place start again does not want to look for it again."""
    session = make_session(make_engine(1000))
    camera = session.camera
    camera.glides = False
    camera.go_to(3000.0, 3000.0, 4.0)
    before = camera.zoom, camera.cam_x, camera.cam_y
    session.restart()
    assert (camera.zoom, camera.cam_x, camera.cam_y) == before
    session.load_scene("two_disks", 1000)
    assert camera.zoom == 1.0 and camera.screen_to_world(*camera.middle) == pytest.approx((camera.universe_w / 2,) * 2)


def test_fit_shows_all_particles(make_engine):
    session = make_session(make_engine(5000))
    camera = session.camera
    before = camera.zoom, camera.cam_x, camera.cam_y
    session.sight.fit()
    session.sight._extent.wait()
    session.sight.move(0.05)
    assert camera.gliding and session.notices.current.text == "View fits the particles"
    session.sight.move(1.0)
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
    engine.editor.remove_particles(WORLD_W / 2, WORLD_H / 2, 10000.0)
    while known and engine.live_count:
        engine.refresh(1e-3)
    session.sight.fit()
    if session.sight._extent is not None:
        assert not known
        session.sight._extent.wait()
        session.sight.move(0.01)
    assert session.notices.current.text == "There are no particles to show" and not session.camera.gliding
