"""The cards of the simulator (ui/screens) and what brings them to life (ui/app_ui.py), without a window."""
import itertools
from types import SimpleNamespace

import pytest

from fakes import LMB, FakeHook, Hands, NoPaint, place_of
from particle_mesh.params import PARAMS
from particle_mesh.physics import registry
from particle_mesh.physics.scene_table import SCENES, counts_on_offer
from particle_mesh.physics.step_guard import TOO_LARGE
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.legend import Legend
from particle_mesh.render.palettes import PALETTES
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.ui import commands
from particle_mesh.ui.adapters import CommandAction, ParamValue
from particle_mesh.ui.app_ui import AppUi
from particle_mesh.ui.commands import COMMANDS
from particle_mesh.ui.edits import SECTIONS
from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit.cards import HIDDEN_TURNS, TURNS
from particle_mesh.ui.kit.events import KeyPress, PointerState
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.widgets.base import Ctx
from particle_mesh.ui.menus import MORE_MENU, PICTURE_MENU
from particle_mesh.ui.pictures import Pictures
from particle_mesh.ui.scale import fitting_scale
from particle_mesh.ui.screens.layout import Places
from particle_mesh.ui.session import FIRST_STEPS
from particle_mesh.ui.tools import CHARGES, TOOLS
from support import NO_WIDGET, TEST_SETTINGS, add_disk, choose_force, make_engine, make_session

# Of the window, and the user's own factor. What decides is the size in logical pixels
SIZES = [((3840, 2160), 1.0), ((2880, 1800), 1.0), ((2560, 1440), 1.0), ((1920, 1080), 1.0), ((1600, 900), 1.0),
         ((1280, 720), 1.0), ((1100, 620), 1.0), ((3840, 2160), 0.75), ((3840, 2160), 1.3), ((3840, 2160), 1.6),
         ((3840, 2160), 2.0), ((2880, 1800), 2.0)]
SOLVERS = "pm", "nbody"
# What belongs to the user interface alone: it opens something, and is in no table
OWN = {"more", "status", "options.more", "options.menu", *(f"{section}.reset" for section in SECTIONS)}
LEGEND = Legend("Density", "per px at zoom 1", 1.0, 87.0, "log")


@pytest.fixture(scope="module")
def engines():
    return {solver: make_engine(0, solver=solver) for solver in SOLVERS}


@pytest.fixture
def interface(engines):
    """Makes an AppUi for a solver and a size of the window. clock.now is the time."""
    def make(solver="pm", size=(1920, 1080), factor=1.0, **options):
        engine = engines[solver]
        engine.clear()
        engine.set_potential("gravity")
        engine.set_pressure_model("none")
        renderer = SimpleNamespace(picture=TEST_SETTINGS.view, render_multiplier=1, scale=None, legend=LEGEND, frosted=True)
        clock = SimpleNamespace(now=100.0)
        session = make_session(engine, camera=SimulationCamera(*size, 8192, 8192), renderer=renderer,
                               clock=lambda: clock.now, **options)
        session.controls.ui_scale = factor
        ui = AppUi(session)
        ui._ramp = SimpleNamespace(poll=lambda scale: PALETTES[0].ramp)
        ui.clock = clock
        return ui
    return make


class Nowhere:
    """Takes what the interface hands over, and notes the layers."""

    def __init__(self):
        self.layers, self.dimmed = [], 0.0

    def put(self, dirty):
        self.layers.append("cards")

    prepare = put

    def switch(self, eases):
        pass

    def show(self, layer, dirty):
        self.layers.append(layer)

    def place(self, layer, opacity):
        pass

    def dim(self, amount):
        self.dimmed = amount


def draw(ui, frames=1, to=None, seconds=1.0 / 60.0):
    to = to or Nowhere()
    for _ in range(frames):
        ui.clock.now += seconds
        ui.draw(to, ui.clock.now)
    return to


def follow(ui):
    """The cards as they are after a frame, without painting them."""
    ui._follow_legend(ui.clock.now)
    ui._follow()
    for panel in ui.ui.cards.live:
        if panel.visible:
            panel.refresh()
    return [panel for panel in ui.ui.cards.live if panel.visible]


def press(ui, key):
    """A click on a widget."""
    x, y = ui.ui.find(key).centre()
    for left in (False, True, False):
        ui.clock.now += 1.0
        ui.pointer(PointerState(x, y, left=left, time=ui.clock.now), True)


class Desk:
    """The real cards over the real scene, with the router between them, and a hand on the mouse and the keys."""
    SCENE, ELSEWHERE = (0.45, 0.45), (0.5, 0.6)         # two places without a card

    def __init__(self, ui):
        self.app_ui, self.session, self.engine = ui, ui.session, ui.session.engine
        self.hook, self.to = FakeHook(), Nowhere()
        self.hands = Hands(self.session, self.hook, panel=ui, clock=lambda: ui.clock.now)
        self.frame((), self.SCENE, 3)

    def frame(self, held=None, cursor=None, frames=1, keys=(), text="", seconds=1.0 / 60.0):
        self.hook.keys, self.hook.text = [key if isinstance(key, KeyPress) else KeyPress(key) for key in keys], text
        for _ in range(frames):
            self.app_ui.clock.now += seconds
            self.hands.frame(held, cursor)
            self.app_ui.draw(self.to, self.app_ui.clock.now, self.hands.canvas.tag)

    def click(self, place):
        self.frame((), place)
        self.frame({LMB}, frames=2)
        self.frame((), frames=2)

    def press(self, key, text="", **modifiers):
        self.frame(keys=[KeyPress(key, **modifiers)], text=text)
        self.frame(frames=2)

    def at(self, x, y):
        """Where the cursor has to be for this place, in logical pixels."""
        window = self.app_ui.ui.window
        return x / window.w, 1.0 - y / window.h

    def number_of(self, key):
        slider = self.app_ui.ui.find(key)
        return self.at(*slider.panel.to_screen(*slider.number_box().centre))

    def label_of(self, key):
        slider = self.app_ui.ui.find(key)
        return self.at(*slider.panel.to_screen(slider.rect.x + 10, slider.rect.y + 8))

    def texts(self):
        return [message.text for message in self.app_ui.ui.floating.messages]


@pytest.fixture
def desk(interface):
    return lambda *a, **options: Desk(interface(*a, **options))


# ---- everything has its place

def _rows(widget):
    """(the actions, the values) of a widget."""
    actions = [widget.action] if hasattr(widget, "action") else list(getattr(widget, "options", ()))
    return actions, [widget.value] if hasattr(widget, "value") else []


def _menu(ui, button):
    ui.ui.find(button).action.run()
    rows = [widget.action.id for widget in ui.ui.floating.menu.panel.widgets if hasattr(widget, "action")]
    ui.ui.floating.menu.hide()
    return rows


def test_every_row_of_the_tables_can_be_reached(interface):
    seen, values = set(), set()
    pictures = Pictures(scan=lambda folder: ["a.png", "b.png"])
    for solver in SOLVERS:
        ui = interface(solver, pictures=pictures)
        ui._parts.opened = {"details", "options"}
        for potential, model, tool in itertools.product(registry.POTENTIALS, registry.GAS_MODELS, TOOLS):
            ui.session.engine.set_potential(potential)
            ui.session.engine.pressure_model = model
            ui.session.controls.tool = tool
            ui.session.engine.walls = True
            ui.session.controls.shape = "line" if model == "none" else "disk"      # which can be turned
            ui.inspector.folded.clear()
            for panel in follow(ui):
                for widget in panel.widgets:
                    actions, numbers = _rows(widget)
                    assert all(isinstance(action, CommandAction) or action.id in OWN for action in actions), widget.key
                    assert all(isinstance(value, ParamValue) for value in numbers), widget.key
                    seen |= {action.id for action in actions}
                    values |= {value.key for value in numbers}
        ui.session.controls.tool = "picture"
        follow(ui)
        ui.session.engine.walls = False
        press(ui, "scene")
        draw(ui)
        offered = [action for widget in ui.ui.floating.overlay.panel.widgets for action in _rows(widget)[0]]
        seen |= {action.id for action in offered if isinstance(action, CommandAction)}
        assert [action.id for action in offered if not isinstance(action, CommandAction)] == [
            f"count.{count}" for count in (0, *counts_on_offer(ui.session.engine.solver))]
        ui.cancel()
        for button, menu in (("more", MORE_MENU), ("options.menu", PICTURE_MENU)):
            offered = _menu(ui, button)
            wanted = [row if isinstance(row, str) else row.id for group in menu for row in group.rows(ui.session)]
            assert offered == wanted and len(set(offered)) == len(offered)
            seen |= set(offered)
    assert values == set(PARAMS)
    assert set(COMMANDS) - seen == set(NO_WIDGET)
    assert OWN <= seen


def test_what_the_solver_can_never_do_is_not_there(interface):
    ui = interface("nbody")
    ui._parts.opened = {"details"}
    ids = {action.id for panel in follow(ui) for widget in panel.widgets for action in _rows(widget)[0]}
    assert ids and not [id_ for id_ in ids if id_.startswith(("gas.", "physics.")) or id_ in ("arrows", "view_potential")]
    keys = {widget.key for panel in follow(ui) for widget in panel.widgets}
    assert "sound_speed" not in keys and "mesh" not in keys and "solver" in keys


def test_the_potential_goes_and_comes_with_the_force(interface):
    """Springs have none. The switch stayed on its card, or was missing after a start with springs."""
    ui = interface()

    def there():
        return any(widget.key == "view" for panel in follow(ui) for widget in panel.widgets)
    assert there()
    ui.session.engine.set_potential("springs")
    assert not there()
    ui.session.engine.set_potential("gravity")
    assert there()


# ---- where the cards are

def _cut(panel, scale):
    texts = []
    for widget in panel.widgets:
        c = Ctx(NoPaint(), scale, 0, 0)
        widget.draw(c)
        texts += c.cut
    return texts


@pytest.mark.parametrize("size,factor", SIZES)
@pytest.mark.parametrize("solver", SOLVERS)
def test_no_card_lies_on_another_and_no_text_is_cut(interface, monkeypatch, solver, size, factor):
    ui = interface(solver, size, factor)
    engine, window = ui.session.engine, ui.ui.window
    monkeypatch.setattr(engine, "crowding", SimpleNamespace(value=16, reset=lambda: None))
    monkeypatch.setattr(engine, "sigma", 40.0)                          # and every other note
    monkeypatch.setattr(engine, "precompute_kernel", lambda: None)      # nothing moves
    ui.session.step_guard = SimpleNamespace(too_large=TOO_LARGE)
    for potential, tool in itertools.product(registry.POTENTIALS, TOOLS):
        engine.set_potential(potential)
        ui.session.controls.tool = tool
        ui.session.controls.shape = "block" if potential == "coulomb" else "disk"       # the longest cards
        for ui.session.controls.ui_open, opened in ((True, {"details", "options"}), (True, set()), (False, set())):
            ui._parts.opened = opened
            panels = follow(ui)
            for panel in panels:
                assert window.x + 8 <= panel.rect.x and panel.rect.right <= window.right - 8, panel.name
                assert window.y + 8 <= panel.rect.y and panel.rect.bottom <= window.bottom - 8, panel.name
                assert not _cut(panel, ui.ui.scale), (panel.name, potential, tool)
            for a, b in itertools.combinations(panels, 2):
                assert not a.rect.inset(-3).overlaps(b.rect.inset(-3)), (a.name, b.name, potential, tool)


@pytest.fixture
def without_segoe():
    fonts.use_fallback(True)
    yield
    fonts.use_fallback(False)


def test_the_numbers_fit_at_both_ends_also_in_another_font(interface, without_segoe):
    for solver, kind in (("pm", "lennard_jones"), ("nbody", "coulomb")):
        ui = interface(solver)
        ui.session.engine.set_potential(kind)
        ui._parts.opened = {"details", "options"}
        sliders = [widget for panel in follow(ui) for widget in panel.widgets if hasattr(widget, "value")]
        assert len(sliders) > 12
        for end in (0.0, 1.0):
            for slider in sliders:
                slider.value.set(slider.value.from_unit(end))
            assert not [_cut(panel, ui.ui.scale) for panel in follow(ui) if _cut(panel, ui.ui.scale)], (solver, end)


def test_the_longest_inspector_scrolls_in_a_low_window(interface):
    ui = interface(size=(1280, 720))
    ui.session.engine.set_potential("lennard_jones")
    for section in tuple(ui.inspector.folded):
        ui.inspector.toggle(section)
    draw(ui)
    assert ui.inspector.scroll_limit > 0
    ui.inspector.reveal(ui.ui.find("render.cells"))
    place, card = ui.ui.find("render.cells").on_screen(), ui.inspector.rect
    assert card.y <= place.y and place.bottom <= card.bottom


@pytest.mark.parametrize("solver", ["pm", "nbody"])
@pytest.mark.parametrize("size", [(1280, 720), (1600, 900), (1920, 1080), (2560, 1440)])
def test_the_settings_do_not_scroll_at_the_start(interface, solver, size):
    """They did at 1920 x 1080, so the last ones were out of sight. At 1280 x 720 the colours alone are too much."""
    ui = interface(solver, size=size)
    draw(ui)
    folded = ui.inspector.folded
    assert ui.inspector.scroll_limit == 0 or (size == (1280, 720) and folded >= {"resolution", "field"})
    assert folded <= {"boundary"} or size[1] < 1440
    if folded and size[1] > 720:                    # and no more of them than had to be
        ui.inspector.toggle(next(section for section in ("gas", "field", "resolution", "boundary") if section in folded))
        draw(ui)
        assert ui.inspector.scroll_limit > 0


@pytest.mark.parametrize("size,columns", [((3840, 2160), (1, 1, 2)), ((2880, 1800), (1, 1, 2)), ((1920, 1080), (1, 2, 2)),
                                          ((1600, 900), (1, 2, 2)), ((1280, 720), (2, 2, 2))])
def test_the_tools_stand_in_two_columns_in_a_low_window(size, columns):
    """With the interface in three sizes. Ten tools in three groups are what there is room for."""
    def places(factor):
        scale = fitting_scale(*size, factor)
        return Places.of(Rect(0, 0, size[0] / scale, size[1] / scale))
    assert tuple(places(factor).rail_columns(10, 3) for factor in (1.0, 1.4, 2.0)) == columns


def test_a_window_that_is_too_small_gets_smaller_cards(interface):
    ui = interface(size=(548, 480))
    assert ui.ui.scale == 0.5 and all(panel.rect.right <= 1096 for panel in follow(ui))


def test_the_overlay_fits_every_window(interface):
    for size, factor in SIZES:
        ui = interface(size=size, factor=factor)
        panel, = ui.ui.floating.overlay.panels
        assert not _cut(panel, ui.ui.scale) and panel.scroll_limit == 0 and panel.rect.bottom <= ui.ui.window.bottom - 8, size


def test_a_press_on_a_card_and_beside_it(interface):
    ui = interface()
    scale = ui.ui.scale
    for ui.session.controls.ui_open in (True, False):
        panels = follow(ui)
        assert len(panels) >= 2
        for panel in panels:
            (x, y), r = panel.rect.centre, panel.rect
            assert ui.hit(x * scale, y * scale) != panel.passive
            for beside in ((r.x - 2, y), (r.right + 2, y), (x, r.y - 2), (x, r.bottom + 2)):
                assert not ui.hit(beside[0] * scale, beside[1] * scale), panel.name


def test_what_a_small_window_leaves_out(interface):
    """All of it can still be reached."""
    def keys(ui):
        return {widget.key for panel in follow(ui) for widget in panel.widgets}
    roomy, small, least = (interface(size=size) for size in ((1600, 900), (1280, 720), (1100, 620)))
    assert roomy.inspector.folded == small.inspector.folded == {"gas", "field", "resolution", "boundary"}
    assert keys(roomy) >= {"clear", "restart", "frames", "speed", "ms"} and small.legend.rect.w < roomy.legend.rect.w
    for ui in small, least:
        assert not keys(ui) & {"clear", "restart", "frames"} and _menu(ui, "more")[:2] == ["clear", "restart"]
        assert ("speed" in keys(ui)) == (ui is small)
        for text in "one", "two", "three":
            ui.session.notices.say(text)
        draw(ui)
        assert [message.text for message in ui.ui.floating.messages] == (["one", "two", "three"] if ui is small else ["three"])
    numbers = [widget for widget in least.options.bar.widgets if hasattr(widget, "value")]
    assert 1 <= len(numbers) <= 2


def test_another_size_takes_the_place_of_what_is_shown_when_all_of_it_is_there(interface):
    before = interface(size=(3840, 2160))
    draw(before, 3)
    before.inspector.toggle("force")
    before._parts.opened.add("details")
    before.session.controls.ui_scale = 1.3
    after = AppUi(before.session, before=before)
    after.clock = before.clock
    assert after.ui.scale == pytest.approx(1.3 * before.ui.scale) and before.session.close_card == before.cancel
    tiles, whole, parts = UiTiles(3840, 2160, after.ui.scale), Nowhere(), []
    while not after.complete:
        assert len(parts) < 400
        before.clock.now += 1.0 / 60.0
        after.draw(tiles, before.clock.now)
        parts.append(tiles.used)
    assert len(parts) > 20 and not any(parts[:5]), "it is not painted a little at a time"
    tiles.make_room()
    size = tiles.size
    after.begin()
    assert before.session.close_card == after.cancel and before.session.free_area == after.free_area
    assert not after.inspector.is_open("force") and after.details.visible
    draw(after, 20, tiles)
    assert tiles.size == size and (tiles.image()[:2160] == after.ui._cards._packed).all()
    assert after.cancel() and not after._parts.opened and draw(after, 2, whole)


@pytest.mark.parametrize("size,factor", [((3840, 2160), 1.0), ((2880, 1800), 1.0), ((1920, 1080), 1.0), ((3840, 2160), 1.7)])
@pytest.mark.parametrize("solver", SOLVERS)
def test_all_of_it_fits_into_the_atlas(interface, solver, size, factor):
    """As it is at the start: a larger one would have to be uploaded again as a whole. Only the help may make it grow, once."""
    ui = interface(solver, size, factor)
    tiles = UiTiles(*size, ui.ui.scale)
    draw(ui, 2, tiles)
    before = tiles.size
    ui._parts.opened = {"details", "options"}
    for text in ("one", "another one", "a third one that is a good deal longer than the others"):
        ui.session.notices.say(text)
    ui.ui.find("more").action.run()
    draw(ui, 20, tiles)
    assert ui.ui.floating.menu.open and len(ui.ui.floating.messages) == 3
    draw(ui, 120, tiles)
    for change in (*(lambda f=f: ui.inspector.toggle(f) for f in tuple(ui.inspector.folded)),      # with the old pictures
                   lambda: setattr(ui.session.controls, "ui_open", False), lambda: setattr(ui.session.controls, "ui_open", True)):
        change()
        draw(ui, 12, tiles)
    assert tiles.size == before
    def turn_to(page, dim):
        ui.session.controls.page = page
        for _ in range(600):                # a busy computer paints less in a frame
            draw(ui, 1, tiles)
            if ui.ui.dim == dim:
                break
        draw(ui, 10, tiles)
        assert ui.ui.dim == dim
    turn_to("help", 0.5)
    before = tiles.size
    turn_to("", 0.0)
    turn_to("help", 0.5)
    assert tiles.size == before


# ---- what the user does

def test_the_panels_follow_the_session(interface):
    ui = interface()
    session = ui.session
    draw(ui)
    assert ui.ui.find("options.name").text == "Paint"
    press(ui, "tool.erase")
    draw(ui)
    assert session.controls.tool == "erase" and ui.ui.find("options.name").text == "Erase"
    commands.run(session, "toggle_panel")                       # by its key
    assert {panel.name for panel in follow(ui)} == {"bare toggle_panel", "bare tool", "bare legend"}
    session.controls.tool = "move"                              # by its key
    draw(ui)
    assert ui.ui.find("tool").icon == TOOLS["move"].icon
    session.playback.toggle()
    session.controls.tool = "paint"
    assert {panel.name for panel in follow(ui)} == {"bare toggle_panel", "bare play_pause", "bare legend"}
    press(ui, "play_pause")
    assert not session.playback.paused
    press(ui, "toggle_panel")
    draw(ui)
    assert ui.ui.find("options.name").text == "Paint"


def test_the_settings_go_by_themselves_and_leave_their_place(interface):
    ui = interface()
    draw(ui)
    left, bottom, right, top = ui.free_area()
    press(ui, "toggle_settings")
    others = {panel.name for panel in follow(ui)}
    assert "inspector" not in others and {"view", "options", "status", "tools"} <= others
    assert ui.free_area()[2] == ui.ui.width > right and ui.free_area()[:2] == (left, bottom) and not ui.inspector.visible
    press(ui, "toggle_settings")
    assert "inspector" in {panel.name for panel in follow(ui)} and ui.free_area() == (left, bottom, right, top)


def test_a_section_that_was_changed_has_a_sign_that_takes_it_back(interface):
    ui = interface()
    session = ui.session
    session.edits.reset()                                       # the engine is not fresh
    draw(ui)
    signs = {section: ui.inspector.get(f"{section}.reset") for section in ("force", "gas", "field", "look")}
    assert ui.inspector.get("resolution.reset") is None and not any(sign.action.active() for sign in signs.values())
    x, y = signs["look"].rect.centre
    at = ui.inspector.rect.x + x, ui.inspector.rect.y + y - ui.inspector.scroll
    assert ui.inspector.widget_at(*at).key == "look"            # that is the header's, as long as there is no sign
    session.set_param("contrast", 2.0)
    draw(ui)
    assert ui.inspector.widget_at(*at) is signs["look"] and "Contrast" in signs["look"].tip().help
    assert not signs["force"].action.active()
    press(ui, "look.reset")
    draw(ui)
    assert session.param("contrast") == session.settings.param("contrast").default and ui.inspector.is_open("look")
    assert ui.inspector.widget_at(*at).key == "look" and session.can_undo


def test_the_cards_take_turns_while_nothing_is_done(interface, monkeypatch):
    """Every one of them still shows within a few frames what has changed by itself. The first click wakes them all."""
    ui, looks = interface(), []
    refresh = Panel.refresh
    monkeypatch.setattr(Panel, "refresh", lambda panel: (looks.append(panel), refresh(panel)))

    def frame():
        looks.clear()
        ui.clock.now += .01
        draw(ui)
        return len(looks)

    def all_asked():
        return {panel for panel in ui.ui.cards.live if panel.visible} <= set(looks)

    busy = frame()
    assert all_asked()
    for _ in range(2 * TURNS):
        frame()
    assert max(frame() for _ in range(TURNS)) <= busy / 2
    ui.session.playback.toggle()
    ui.session.controls.tool = "erase"
    for _ in range(TURNS):
        frame()
    assert ui.ui.find("options.name").text == "Erase" and ui.ui.find("play_pause").shown == ui.ui.find("play_pause").look()
    ui.pointer(PointerState(900, 500, left=True), True)
    frame()
    assert all_asked()
    for is_open in False, True:                                 # at once, whoever has done it
        for _ in range(3 * TURNS):
            frame()
        ui.session.controls.ui_open = is_open
        frame()
        assert all_asked()
    ui.session.controls.ui_open = False                         # hidden ones are kept up to date, in more turns
    for _ in range(20):
        frame()
    asked = [frame() for _ in range(HIDDEN_TURNS)]
    assert max(asked) <= 6 and sum(panel.visible for panel in ui.ui.panels) <= sum(asked)


def test_the_camera_knows_what_is_free(interface):
    ui = interface()
    left, bottom, right, top = ui.session.free_area()
    assert 60 < left < 120 and 60 < bottom < 160 and 1500 < right < 1560 and 980 < top < 1020
    ui.session.controls.ui_open = False
    assert ui.session.free_area() == (0.0, 0.0, 1920.0, 1080.0)


def test_the_view_of_the_start_follows_the_size_of_the_cards(interface):
    """All of the scene stays between them. A view that the user has chosen stays, too."""
    before = interface(size=(3840, 2160))
    session = before.session
    session.sight.reset(0.0)
    draw(before)
    session.controls.ui_scale = 2.0
    after = AppUi(session, before=before)
    after.begin()
    left, *_ = session.free_area()
    assert left > 2.0 * after.ui.scale / before.ui.scale * 60
    camera, middle = session.camera, session.camera.screen_to_world(*session.camera.middle)
    session.sight.keep_start()
    session.sight.move(1.0)
    assert camera.free_area == session.free_area() and camera.screen_to_world(*camera.middle) == pytest.approx(middle)
    camera.pan(100.0, 0.0)
    here = camera.target()
    session.sight.keep_start()
    assert not camera.gliding and camera.target() == here


def test_cards_that_open(interface):
    ui = interface()
    draw(ui)
    press(ui, "status")
    draw(ui)
    assert ui.details.visible and ui.ui.find("sim_time").text() == "0.00 s"
    press(ui, "options.more")
    follow(ui)
    assert ui.options.card.visible and ui.ui.find("spawn_rate")
    ui.session.controls.tool = "erase"                          # has nothing more
    draw(ui, 2)
    assert not ui.options.card.visible
    ui._parts.opened.discard("details")
    draw(ui, 2)
    assert not ui.cancel(), "nothing is open that one could see"
    ui._parts.opened.add("details")
    ui.session.controls.tool = "paint"
    draw(ui, 2)
    assert ui.options.card.visible and ui.session.close_card()
    draw(ui)
    assert not ui.options.card.visible and ui.details.visible and ui.cancel()
    draw(ui)
    assert not ui.details.visible and not ui.cancel()


def test_the_help(interface):
    ui = interface()
    controls, escape = ui.session.controls, KeyPress("escape")
    ui.session.notices.say(FIRST_STEPS, seconds=99)
    controls.page = "help"                                   # what the command does
    assert draw(ui, 60).dimmed == 0.5 and ui.ui.floating.overlay.open and ui.takes_keys()
    assert not ui.session.notices.showing                       # it is found
    assert ui.keys([KeyPress("c")], "") == []                   # nothing gets past it
    assert ui.keys([KeyPress("h")], "") == []
    assert draw(ui, 60).dimmed == 0.0 and not controls.page
    controls.page = "help"
    draw(ui)
    assert ui.keys([escape], "") == []
    draw(ui)
    assert not controls.page and ui.keys([escape], "") == [escape]


@pytest.mark.parametrize("size,factor", SIZES)
@pytest.mark.parametrize("solver", SOLVERS)
def test_the_gallery_fits_every_window(interface, solver, size, factor):
    ui = interface(solver, size, factor)
    ui.session.controls.page = "gallery"
    ui._follow_page()
    panel = ui.ui.floating.overlay.panel
    panel.refresh()
    assert panel.rect.fitted(ui.ui.window.inset(8)) == panel.rect and _cut(panel, ui.ui.scale) == []
    for a, b in itertools.combinations(panel.widgets, 2):
        assert not a.rect.overlaps(b.rect), (a.key, b.key)
    for choice in panel.get("count").options:
        choice.run()
        panel.refresh()
        assert _cut(panel, ui.ui.scale) == []


def test_the_gallery(desk):
    desk = desk()
    session = desk.session
    desk.click(desk.at(*desk.app_ui.ui.rect_of("scene").centre))
    assert session.controls.page == "gallery"
    assert desk.app_ui.ui.floating.page == "gallery"
    desk.press("f1")                                            # one takes the place of the other
    assert session.controls.page == "help" == desk.app_ui.ui.floating.page
    desk.press("n", ctrl=True)
    desk.press("n", ctrl=True)
    assert session.controls.page == ""
    desk.press("n", ctrl=True)
    desk.press("right")
    desk.press("enter")
    desk.frame(frames=20)
    assert session.controls.page == "" and not desk.app_ui.ui.floating.overlay.open
    assert session.engine.num_active and not session.notices.showing, "its card says which one it is"
    session.toggle_panels()
    session.load_scene("ring")
    assert session.notices.current.text == SCENES["ring"].label
    session.toggle_panels()
    session.notices.withdraw(SCENES["ring"].label)
    choose_force(session, "lennard_jones")
    desk.frame(frames=20)
    message = desk.app_ui.ui.floating.toasts.panels[0]
    desk.click(desk.at(*message.to_screen(*message.get("answer").rect.centre)))
    assert session.engine.scene.key == "crystal" and "Load it" not in desk.texts()


@pytest.mark.parametrize("button", ["open", "save"])
def test_a_button_for_files_closes_the_gallery(desk, button):
    """It lies over the messages, and nobody would see that the file is damaged."""
    desk = desk()
    session, begun = desk.session, []
    session.store.save = session.store.open = lambda *args: begun.append(args)
    desk.press("n", ctrl=True)
    panel = desk.app_ui.ui.floating.overlay.panel
    desk.click(desk.at(*panel.to_screen(*panel.get(button).rect.centre)))
    desk.frame(frames=2)
    assert len(begun) == 1 and not session.controls.page and not desk.app_ui.ui.floating.overlay.open


def test_escape_passes_cards_that_nobody_sees(interface):
    ui = interface()
    draw(ui)
    press(ui, "status")
    draw(ui, 2)
    ui.session.toggle_panels()
    draw(ui, 2)
    ui.session.cancel()
    assert "Press Esc again to quit" in ui.session.notices.current.text
    ui.session.toggle_panels()
    draw(ui, 2)
    assert ui.details.visible and ui.cancel()


def test_the_gallery_follows_while_it_is_hidden(desk):
    """Or it would show for a moment what it was before."""
    desk = desk()
    page, ui = desk.app_ui.ui.floating.pages["gallery"], desk.app_ui.ui
    def paint():
        desk.frame(frames=200)
        return [widget.key for widget in page.panels[0].widgets if widget.look() != widget.shown]
    assert paint() == []
    desk.session.load_scene("ring")
    assert page.panels[0].get("scene.ring").look() != page.panels[0].get("scene.ring").shown
    assert paint() == [] and not ui.floating.page
    desk.session.controls.scene_count = 1
    assert paint() == []


def test_messages_become_toasts(interface):
    ui = interface()
    notices, floating = ui.session.notices, ui.ui.floating
    notices.say("Full", "warning")
    draw(ui)
    message, = floating.messages
    assert (message.text, message.level) == ("Full", "warning")
    for _ in range(60):                                         # said again and again: it stays
        notices.say("Full", "warning")
        draw(ui, seconds=0.1)
    assert len(floating.messages) == 1 and message.until < ui.clock.now
    assert floating.toast_place[1] < ui.options.bar.rect.y
    draw(ui, seconds=5.0)
    assert not floating.messages


def test_a_press_in_the_scene_ends_typing(desk):
    """It accepts the number and does nothing else. The next one paints, and the keys work again."""
    d = desk()
    d.click(d.number_of("friction"))
    d.frame(keys=["2"], text="2")
    assert d.app_ui.takes_keys()
    d.click(d.SCENE)
    assert not d.app_ui.takes_keys() and d.session.param("friction") == 2.0 and d.engine.num_active == 0
    d.click(d.SCENE)
    assert d.engine.num_active > 0
    d.press("space", " ")
    assert d.session.playback.paused


def test_a_press_in_the_scene_takes_the_keys_from_a_card(desk):
    d = desk()
    d.click(d.label_of("gravity"))
    slider, gravity, palette = d.app_ui.ui.find("gravity"), d.session.param("gravity"), d.session.view.palette
    assert slider.focused
    d.click(d.SCENE)
    d.press("right")
    assert not slider.focused and d.session.param("gravity") == gravity and d.session.view.palette != palette
    d.click(d.ELSEWHERE)
    d.click(place_of(d.app_ui, "undo")[1])                  # there is one more to undo, so the button stays on
    d.press("tab")
    d.press("tab", shift=True)
    assert d.app_ui.ui.find("undo").focused
    d.click(d.ELSEWHERE)
    count = d.engine.num_active
    d.press("space", " ")
    assert count > 0 and d.engine.num_active == count and d.session.playback.paused
    d.click(d.label_of("gravity"))
    d.frame({LMB}, d.SCENE, 2)
    d.frame({LMB}, keys=["escape"])
    assert d.hands.canvas.gesture.owner is None             # one Esc is enough for a stroke


def test_every_colour_leads_back_from_the_potential(desk):
    d = desk()
    for color in "auto", "density":
        d.session.view.color_by = color
        d.press("p")
        chips = d.app_ui.ui.find("look.color")
        assert d.session.view.show_potential and chips.active() == -1       # none of them is what one sees
        d.click(place_of(d.app_ui, f"color.{color}")[1])
        assert not d.session.view.show_potential and chips.options[chips.active()].id == f"color.{color}"


def test_a_message_waits_for_the_end_of_the_help(desk):
    """Also if its time is over by then: nobody has seen it."""
    d = desk()
    d.press("f1")
    d.session.notices.say("a.png cannot be read", "error", seconds=8.0)
    d.session.notices.say("This is no longer true", seconds=60.0)
    d.frame(frames=100, seconds=0.1)
    d.session.notices.withdraw("This is no longer true")
    d.frame()
    assert not d.session.notices.showing and not d.texts()
    d.press("escape")
    assert d.texts() == ["a.png cannot be read"]
    d.frame(frames=100, seconds=0.1)
    assert not d.texts()


def test_one_can_paint_through_a_message_but_not_begin_there(desk):
    d = desk()
    d.frame({LMB}, d.SCENE, 2)
    d.session.notices.say("There is something to tell", seconds=60.0)
    d.frame({LMB}, frames=3)
    message = d.at(*d.app_ui.ui.floating.toasts.panels[-1].rect.centre)
    d.frame({LMB}, message, 2)
    count = d.engine.num_active
    d.frame({LMB}, message, 30)
    assert d.engine.num_active > count and d.hands.canvas.ring is not None
    d.frame({LMB}, d.label_of("gravity"), 2)
    assert d.hands.canvas.ring is None                      # a card is still in the way
    d.frame((), message, 2)
    count = d.engine.num_active
    d.click(message)
    assert d.engine.num_active == count and not d.texts()


def test_a_note_lies_in_the_section_that_it_concerns(interface, monkeypatch):
    ui = interface()
    ui.session.engine.set_potential("lennard_jones")
    ui.session.engine.set_param("sigma", 40.0)
    monkeypatch.setattr(ui.session.engine, "crowding", SimpleNamespace(value=8, reset=lambda: None))
    monkeypatch.setattr(type(ui.session.engine), "live_count", 5)      # it says nothing in an empty world
    draw(ui, 2, seconds=1.0)
    keys = [widget.key for widget in ui.inspector.widgets]
    assert keys.index("friction") < keys.index("force.crowding") < keys.index("force.atoms") < keys.index("gas")
    assert ui.ui.find("force.crowding").text() == "Too crowded: force divided by 8. Erase some"


def test_the_curve_shows_the_last_frames(interface):
    ui = interface()
    draw(ui, 60)
    draw(ui, seconds=0.5)
    assert len(ui._curve) == 48 and max(ui._curve) == ui._curve[-1] > 2 * min(ui._curve)


def test_the_legend_follows_the_picture(interface):
    ui = interface()
    renderer = ui.session.renderer

    def shown(seconds=0.0):
        draw(ui, seconds=seconds)
        return ui.legend.visible, ui._shown.legend and ui._shown.legend.high
    assert shown() == (True, 87.0)
    renderer.legend = LEGEND._replace(high=99.0)
    assert shown(0.1) == (True, 87.0) and shown(0.2) == (True, 99.0)        # not in every frame, one could not read it
    renderer.legend = Legend("Speed", "units/s", 0.0, 9.0)
    assert shown() == (True, 9.0)                                           # something else: at once
    card, bar = ui.legend.rect, ui.options.bar.rect
    renderer.legend = None                                                  # nothing moves, but the numbers are gone
    assert shown()[1] is None and (ui.legend.rect, ui.options.bar.rect) == (card, bar)
    colors, title, unit, ticks = ui.legend.get("legend").state()
    assert (title, unit, ticks) == ("Colours", "", ()) and len({*colors}) == 1


def test_an_empty_world_says_what_to_do(interface):
    ui = interface()
    hint, engine = ui._empty, ui.session.engine
    draw(ui)
    assert hint.visible and "Paint with the left button" in hint.get("empty").text
    ui.session.controls.tool = "erase"
    draw(ui)
    assert "Paint with" not in hint.get("empty").text
    x, y = hint.rect.centre
    assert not ui.hit(x * ui.ui.scale, y * ui.ui.scale), "one cannot paint there"
    ui.session.controls.ui_open = False
    assert not hint.visible or hint not in follow(ui)
    ui.session.controls.ui_open = True
    add_disk(engine, 500.0, 500.0, 100.0, 50)
    assert hint not in follow(ui)
    engine.clear()


def test_nothing_is_handed_over_when_nothing_changes(interface):
    ui = interface()
    draw(ui, 80)                                                # the overlay is painted by then
    assert draw(ui, 10, seconds=1e-4).layers == []


def test_a_message_moves_up_when_a_card_opens_where_it_is(interface):
    ui = interface(size=(1280, 720))
    assert ui.options.has_more
    ui.session.notices.say("There is something to tell", seconds=60.0)
    draw(ui, 20)
    message, = ui.ui.floating.toasts.panels
    assert message.rect.bottom < ui.options.bar.rect.y
    press(ui, "options.more")
    draw(ui, 20)
    message, = ui.ui.floating.toasts.panels
    assert ui.options.card.visible and message.rect.bottom < ui.options.card.rect.y
    press(ui, "options.more")
    draw(ui, 20)
    assert ui.ui.floating.toasts.panels[0].rect.bottom > ui.options.card.rect.y


def test_the_settings_of_a_tool_that_count_come_first(interface):
    """The charge, where there is one. What does nothing now is left for the card."""
    ui = interface()
    session = ui.session
    session.controls.tool = "paint"
    follow(ui)
    gravity = ui.options._settings()
    assert CHARGES not in gravity and gravity[1] == "brush_radius" and gravity[0][0].startswith("shape.")
    choose_force(session, "coulomb")
    assert ui.options._settings() == [CHARGES, *gravity]
    choose_force(session, "lennard_jones")
    atoms = ui.options._settings()
    assert set(atoms[-2:]) == {"spawn_density", "spawn_rate"} and ("spawn_mode",) in atoms[:-2]
    choose_force(session, "gravity")
    session.controls.paint = "stamp"
    assert ui.options._settings()[-1] == "spawn_rate" and "spawn_density" in ui.options._settings()[:5]


def test_a_message_goes_when_it_is_no_longer_true(interface):
    ui = interface()
    session = ui.session

    def texts():
        draw(ui, 2)
        return [message.text for message in ui.ui.floating.messages]
    commands.run(session, "toggle_panel")
    assert texts() == ["Press M to show the panels"]
    commands.run(session, "play_pause")
    commands.run(session, "play_pause")
    assert texts() == ["Press M to show the panels", "Running"]
    commands.run(session, "toggle_panel")
    commands.run(session, "play_pause")             # the button shows it
    assert texts() == []


def test_no_arrow_is_drawn_over_a_message_or_a_menu(interface):
    ui = interface()
    draw(ui, 20)
    cards = len(ui.ui.covered())
    ui.session.notices.say("There is something to tell")
    press(ui, "more")
    draw(ui, 20)
    scale, boxes = ui.ui.scale, ui.ui.covered()
    for panel in (ui.ui.floating.menu.panel, ui.ui.floating.toasts.panel):
        assert any(abs(box.x - panel.rect.x * scale) <= 1 and abs(box.y - panel.rect.y * scale) <= 1 for box in boxes)
    assert len(boxes) == cards + 2
