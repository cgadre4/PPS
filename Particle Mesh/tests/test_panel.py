"""The ImGui panel: what its sliders and buttons do, and where its window is."""
import ctypes
import math

import pytest

from fakes import LMB, FakeImGui
from particle_mesh.params import PARAMS
from particle_mesh.physics import registry
from particle_mesh.physics.strokes import Stroke, disk_limit
from particle_mesh.ui.commands import ZOOM_STEP
from particle_mesh.ui.gestures import PanelGuard
from particle_mesh.ui.image_loader import Images
from particle_mesh.ui.panel import Panel, forget_windows
from particle_mesh.ui.readouts import stamp
from support import TEST_SETTINGS, make_session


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
    render(FakeImGui({}, press={"Zoom in"}))
    session.move_camera(1.0)
    assert cam.zoom == pytest.approx(8.0 * ZOOM_STEP)
    render(FakeImGui({}, press={"Zoom out"}))
    session.move_camera(1.0)
    assert cam.zoom == pytest.approx(8.0)
    render(FakeImGui({"Zoom (log2)": -100.0}))
    assert cam.zoom == pytest.approx(cam.min_zoom)


def test_the_panel_calls_the_spin_heat_where_nothing_turns(make_engine):
    session, render = _panel(make_engine)
    session.set_param("spawn_velocity", -1.0)
    session.set_potential("lennard_jones")
    assert render(FakeImGui({})).shown["spawn_velocity"] == ("Heat", 0.0, 2.0)
    assert session.param("spawn_velocity") == -1.0
    render(FakeImGui({"spawn_velocity": 0.5}))
    assert session.param("spawn_velocity") == 0.5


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
    render(FakeImGui({}, press={"Keys and mouse"}))
    texts = render(FakeImGui({})).texts
    assert "Esc: Cancel or close" in texts and "Left button: Use the tool" in texts and "1: Paint" in texts
    render(FakeImGui({}, press={"Keys and mouse"}))
    assert not session.controls.help_open


def test_the_panel_says_what_a_command_did(make_engine):
    session, render = _panel(make_engine)
    session.notices.say("Something happened")
    assert render(FakeImGui({})).texts[0] == "Something happened"


def test_images_are_offered_by_name(make_engine):
    files, loaded = ["b.png"], []
    images = Images(browse=lambda: ("C:/x/c.png", "c.png"), scan=lambda: list(files),
                    load=lambda path, *a: loaded.append(path) or [])
    session, render = _panel(make_engine, images=images)
    render(FakeImGui({}, press={"Spawn b.png", "Choose a picture..."}))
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


def test_the_layer_knows_where_the_title_is(rig):
    """GGUI counts the cursor from below, the panel from above."""
    for cursor, number in (((0.1, 0.999), 1), ((0.1, 0.001), 1), ((0.1, 0.5), 1), ((0.5, 0.999), 1)):
        rig.frame(held={LMB}, cursor=cursor)
        rig.frame(cursor=cursor)
        assert rig.hands.panel_number == number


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


def test_the_brush_says_what_nbody_takes(make_engine):
    """The slider for the density goes far beyond it."""
    engine = make_engine(100, "nbody")
    limit = disk_limit(engine)
    assert limit == engine.capacity() // 20 and Stroke(engine, 100.0, 10 ** 6).count_per_disk == limit
    assert stamp(make_session(engine)) == f"N-body: a disk is at most {limit:,} particles"
    engine = make_engine(100)
    assert disk_limit(engine) is None and Stroke(engine, 100.0, 10 ** 6).count_per_disk == 10 ** 6
    assert stamp(make_session(engine)) == ""
