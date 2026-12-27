"""InputController / KeyEdges / Controls / panel API, driven by a scripted fake window (no GGUI)."""
import ctypes
import math
from types import SimpleNamespace

import pytest
import taichi as ti

from particle_mesh.params import PARAMS
from particle_mesh.physics import registry
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.colormap import Palettes
from particle_mesh.render.themes import THEMES
from particle_mesh.ui.input import KEY_ZOOM_RATE, MAX_KEY_DT, WHEEL_ZOOM_STEP, InputController, KeyEdges
from particle_mesh.ui.panel import PANEL_ZOOM_STEP, SimulationGUI
from particle_mesh.ui.state import Controls
from particle_mesh.view_state import ViewState
from support import TEST_SETTINGS

W, H = 1000, 500
BRUSH = TEST_SETTINGS.param("brush_radius")
LIMITS = BRUSH.low, BRUSH.high
PICTURE = SimpleNamespace(picture=TEST_SETTINGS.view)       # all the panel wants of the mesh renderer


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
    controller = InputController(window, camera, W, H, BRUSH, wheel=take, clock=clock)
    controls = Controls.from_settings(TEST_SETTINGS)
    engine, view = FakeEngine(), ViewState()
    palettes = SimpleNamespace(cycle=lambda i, step=1: (i + step) % 5)

    def frame(held=(), cursor=None, ui_w=0.15, notches=0.0):
        window.held = set(held)
        if cursor is not None:
            window.cursor = cursor
        wheel.notches += notches
        return controller.process(engine, view, palettes, controls, ui_w)

    return SimpleNamespace(window=window, camera=camera, controls=controls, engine=engine, view=view, frame=frame,
                           clock=clock, wheel=wheel)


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


def test_escape_stops_window(rig):
    rig.window.events = [SimpleNamespace(key=ti.ui.ESCAPE)]
    intent = rig.frame()
    assert rig.window.running is False and intent is not None   # the frame still completes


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
    assert not rig.frame(held={ti.ui.LMB}, cursor=(0.1, 0.5), ui_w=0.15).spawn      # over the panel
    rig.frame()
    intent = rig.frame(held={ti.ui.LMB}, cursor=(0.5, 0.5), ui_w=0.15)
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
    """held: not the first frame of the press. erase_ended: once, after an erase stroke."""
    def frame(*buttons):
        intent = rig.frame(held=set(buttons), cursor=(0.5, 0.5))
        return intent.spawn, intent.erase, intent.held, intent.erase_ended
    frame()
    assert [frame(LMB) for _ in range(3)] == [(True, False, False, False), (True, False, True, False), (True, False, True, False)]
    assert not frame()[3]
    assert [frame(RMB) for _ in range(2)] == [(False, True, False, False), (False, True, True, False)]
    assert frame()[3] and not frame()[3]
    frame(RMB)
    assert frame(LMB) == (True, False, False, True)         # one stroke right after the other


# ---- a gesture belongs to whoever got the press

LMB, RMB, MMB, CTRL, SPACE = ti.ui.LMB, ti.ui.RMB, ti.ui.MMB, ti.ui.CTRL, ti.ui.SPACE
PANEL, SCENE = (0.1, 0.5), (0.5, 0.5)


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
    """The view can never span more than the physics mesh along either axis (drag or arrow keys)."""
    cam = rig.camera
    assert cam.min_zoom == pytest.approx(max(W / 8192, H / 8192))
    for _ in range(5):
        rig.frame(held={ti.ui.CTRL, ti.ui.LMB}, cursor=(0.5, 1.0))
        rig.frame(held={ti.ui.CTRL, ti.ui.LMB}, cursor=(0.5, 0.0))
        rig.frame()
    assert cam.zoom == pytest.approx(cam.min_zoom)
    assert W / cam.zoom <= 8192 + 1e-6 and H / cam.zoom <= 8192 + 1e-6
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


def test_reset_respects_the_zoom_limit():
    cam = SimulationCamera(W, H, 400, 400)                 # mesh smaller than the window
    assert cam.zoom == cam.min_zoom == pytest.approx(W / 400)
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
    intent = rig.frame(cursor=(0.7, 0.3), notches=2.0)
    ref.zoom_around_mouse(0.7 * W, 0.3 * H, WHEEL_ZOOM_STEP ** 2)
    assert rig.camera.zoom == pytest.approx(ref.zoom)
    assert (rig.camera.cam_x, rig.camera.cam_y) == pytest.approx((ref.cam_x, ref.cam_y))
    # the world point under the cursor stays put, and the brush maps through the new zoom
    assert (intent.world_x, intent.world_y) == pytest.approx(rig.camera.screen_to_world(0.7 * W, 0.3 * H))
    rig.frame(cursor=(0.7, 0.3), notches=-2.0)
    assert rig.camera.zoom == pytest.approx(SimulationCamera(W, H, 8192, 8192).zoom)
    assert not intent.spawn and not intent.erase


def test_wheel_over_the_panel_does_not_zoom(rig):
    z0 = rig.camera.zoom
    rig.frame(cursor=(0.05, 0.5), notches=3.0)                     # over the panel: ImGui scrolls instead
    rig.frame(cursor=(0.6, 0.5))                                   # the notches were consumed, not deferred
    assert rig.camera.zoom == z0


def test_wheel_respects_zoom_limits(rig):
    rig.frame(cursor=(0.6, 0.5), notches=-100.0)
    assert rig.camera.zoom == pytest.approx(rig.camera.min_zoom)
    rig.frame(cursor=(0.6, 0.5), notches=1000.0)
    assert rig.camera.zoom == rig.camera.max_zoom


def test_r_resets_camera(rig):
    rig.camera.pan(100.0, 50.0)
    rig.frame(held={'r'})
    ref = SimulationCamera(W, H, 8192, 8192)
    assert (rig.camera.cam_x, rig.camera.cam_y, rig.camera.zoom) == (ref.cam_x, ref.cam_y, ref.zoom)


class FakeImGui:
    """Records sliders and returns scripted values; buttons in `press` report a click. A slider goes by its label or, if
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

    def slider_float(self, label, value, lo, hi):
        name = label.split("###")[-1]
        self.sliders.append(name)
        return self.values.get(name, value)


def test_panel_writes_controls_in_place(make_engine):
    eng = make_engine(0)
    controls = Controls.from_settings(TEST_SETTINGS)
    gui = SimulationGUI(eng, SimulationCamera(W, H, eng.universe_w, eng.universe_h), TEST_SETTINGS,
                        Palettes(THEMES, eng.device), controls, ViewState(), PICTURE, scan=lambda: [])
    imgui = FakeImGui({"brush_radius": 2.0, "spawn_velocity": -1.0, "spawn_density": -0.5, "time_scale_log": 1.5})
    assert gui.render(imgui, 60.0) is None
    assert (controls.radius, controls.spawn_vel, controls.spawn_density, controls.log_time) == pytest.approx(
        (100.0, -1.0, 10.0 ** -0.5, 1.5))           # those with a logarithmic scale slide by the exponent
    assert gui.image_files == []


def _panel(make_engine):
    eng = make_engine(0)
    cam = SimulationCamera(W, H, eng.universe_w, eng.universe_h)
    gui = SimulationGUI(eng, cam, TEST_SETTINGS, Palettes(THEMES, eng.device), Controls.from_settings(TEST_SETTINGS),
                        ViewState.from_settings(TEST_SETTINGS), PICTURE, scan=lambda: [])
    return gui, cam


def test_panel_zoom_slider_and_buttons(make_engine):
    gui, cam = _panel(make_engine)
    centre = gui._scene_centre()
    assert centre == pytest.approx(((gui.ui_w + (1 - gui.ui_w) / 2) * W, H / 2))
    world_before = cam.screen_to_world(*centre)
    gui.render(FakeImGui({"Zoom (log2)": 3.0}), 60.0)
    assert cam.zoom == pytest.approx(8.0)
    assert cam.screen_to_world(*centre) == pytest.approx(world_before)     # zooms about the scene centre
    gui.render(FakeImGui({}, press={"Zoom In"}), 60.0)
    assert cam.zoom == pytest.approx(8.0 * PANEL_ZOOM_STEP)
    gui.render(FakeImGui({}, press={"Zoom Out"}), 60.0)
    assert cam.zoom == pytest.approx(8.0)
    gui.render(FakeImGui({"Zoom (log2)": -100.0}), 60.0)
    assert cam.zoom == pytest.approx(cam.min_zoom)


def test_panel_in_lennard_jones_mode(make_engine):
    """It says when a dense scene weakens the force."""
    gui, _ = _panel(make_engine)
    engine = gui.engine
    engine.set_potential("lennard_jones")
    imgui = FakeImGui({"epsilon": 3.0})
    gui.render(imgui, 60.0)
    assert engine.epsilon == pytest.approx(1000.0)
    assert not any("Dense scene" in line for line in imgui.texts)
    engine.crowding._seen.value = 190
    imgui = FakeImGui({"sigma": 80.0})
    gui.render(imgui, 60.0)
    assert engine.sigma == 80.0
    assert "Dense scene: force divided by 190" in imgui.texts


class Float32Gui(FakeImGui):
    """Returns every value as ImGui does, which works in float32."""

    def slider_float(self, label, value, lo, hi):
        return ctypes.c_float(super().slider_float(label, value, lo, hi)).value


def test_untouched_panel_zoom_slider_never_drifts(make_engine):
    """ImGui returns the slider value as a float32; an untouched slider must leave the camera alone."""
    gui, cam = _panel(make_engine)
    cam.zoom_around_mouse(123.0, 45.0, 1.2345678)
    before = (cam.cam_x, cam.cam_y, cam.zoom)
    for _ in range(20):
        gui.render(Float32Gui({}), 60.0)
    assert (cam.cam_x, cam.cam_y, cam.zoom) == before


def test_untouched_sliders_never_drift(make_engine):
    """Every value is one that float32 cannot hold, and stays exactly that until its slider moves."""
    gui, _ = _panel(make_engine)
    engine = gui.engine
    engine.pressure_model = "polytropic"
    targets = [(gui._owners[spec.owner], spec.attribute) for spec in PARAMS.values()]
    for target, name in targets:
        setattr(target, name, 1.1)
    seen = set()
    for potential in registry.POTENTIALS:
        engine.potential_type = potential
        for _ in range(3):
            imgui = Float32Gui({})
            gui.render(imgui, 60.0)
            seen |= set(imgui.sliders)
    assert seen == {*PARAMS, "Zoom (log2)"}
    assert [getattr(target, name) for target, name in targets] == [1.1] * len(targets)


def test_the_panel_shows_what_the_engine_has(make_engine):
    """The engine's values are the only ones: what a command or a test sets is neither hidden nor overwritten."""
    gui, _ = _panel(make_engine)
    engine = gui.engine
    gui.render(Float32Gui({}), 60.0)
    engine.G, engine.friction, engine.softening_length = 7.7, 0.3, 2.2
    gui.render(Float32Gui({}), 60.0)
    assert (engine.G, engine.friction, engine.softening_length) == (7.7, 0.3, 2.2)
    gui.render(Float32Gui({"gravity": 0.5, "friction": 0.25}), 60.0)
    assert (engine.G, engine.friction, engine.softening_length) == (10 ** 0.5, 0.25, 2.2)
    gui.render(Float32Gui({"softening_length": 3.0}), 60.0)
    assert engine.softening_length == 3.0


@pytest.mark.parametrize("key", ["gravity_range", "brush_radius", "friction"])
def test_the_ends_of_a_slider_are_exact(make_engine, key):
    """ImGui's float32 of log10(8192) is a little less, and that would be a force range of 8191.99 instead of none."""
    gui, _ = _panel(make_engine)
    spec = PARAMS[key]
    owner = gui._owners[spec.owner]
    scale = math.log10 if spec.scale == "log" else float
    for end in (spec.low, spec.high):
        setattr(owner, spec.attribute, spec.from_unit(0.3))
        gui.render(Float32Gui({key: scale(end)}), 60.0)
        assert getattr(owner, spec.attribute) == end


def test_the_label_shows_what_a_logarithmic_slider_stands_for(make_engine):
    gui, _ = _panel(make_engine)
    labels = []
    imgui = FakeImGui({})
    imgui.slider_float = lambda label, value, low, high: labels.append(label) or value
    gui.render(imgui, 60.0)
    assert {"Gravity: 0.64###gravity", "Force range: off###gravity_range", "Drag###friction"} <= set(labels)
