"""Who gets a press, a drag, the wheel and the keys (ui/router.py): each rule with layers that only take notes, and the one
about held keys with the widgets of the UI kit over the real canvas."""
import functools
import itertools

import pytest

from fakes import FakeEngine
from particle_mesh.ui import keymap
from particle_mesh.ui.canvas_layer import CanvasLayer
from particle_mesh.ui.kit.events import KeyPress, PointerState, Wheel
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import SimpleAction, SimpleValue
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.kit.widgets.buttons import Button
from particle_mesh.ui.kit.widgets.sliders import Slider
from particle_mesh.ui.router import Input, Router
from support import make_session

TOP, BOTTOM = (50.0, 50.0), (500.0, 50.0)       # over the card, which is as wide as 100 pixels, and beside it


class Notes:
    """A layer that covers what is left of `width`, and has a use for the keys in `wants`."""

    def __init__(self, width, wants=()):
        self.width, self.wants, self.all_keys = width, set(wants), False
        self.seen, self.got, self.typed = [], [], ""
        self.others = 0                 # presses that were for another layer
        self.message = 0.0              # so far to the right one lies over what is beside the card

    def hit(self, x, y, passing=False):
        return x < self.width or not passing and x < self.message

    def pressed_elsewhere(self):
        self.others += 1

    def pointer(self, state, active):
        assert len(set(state.wheel)) == 1                   # all three of them go the same way
        buttons = "".join(name[0] for name in ("left", "right", "middle") if getattr(state, name))
        self.seen.append((buttons, state.wheel.plain, active))

    def keys(self, presses, text):
        used = [press for press in presses if self.all_keys or press.key in self.wants]
        self.got += [press.key for press in used]
        self.typed += text
        return [press for press in presses if press not in used]

    def takes_keys(self):
        return self.all_keys

    def cancel(self):
        return False

    def let_go(self):
        self.seen.append("let go")


class Desk:
    def __init__(self, **options):
        self.card, self.canvas, self.ran = Notes(100, **options), Notes(1e9), []
        self.router = Router((self.card, self.canvas), lambda press: self.ran.append(press.key))
        self.time = 0.0

    def frame(self, buttons="", at=TOP, wheel=0.0, keys=(), space=False, **frame):
        """(what the card saw, what the canvas saw). buttons: of "lrm". keys: names or presses."""
        self.time += 0.01
        pointer = PointerState(*at, *(name in buttons for name in "lrm"), wheel=Wheel(wheel, wheel, wheel), time=self.time,
                               space=space)
        presses = tuple(key if isinstance(key, KeyPress) else KeyPress(key) for key in keys)
        self.router.process(Input(pointer, presses, **frame))
        return self.card.seen[-1], self.canvas.seen[-1]


@pytest.fixture
def desk():
    return Desk()


REST = "", 0.0, False


def test_the_press_decides_who_has_the_drag(desk):
    router, card, canvas = desk.router, desk.card, desk.canvas
    assert desk.frame() == (("", 0.0, True), REST) and router.owner is None and router.over(card)
    assert desk.frame("l") == (("l", 0.0, True), REST) and router.owner is card and router.pressed
    assert desk.frame("l", BOTTOM) == (("l", 0.0, True), REST) and router.owner is card and router.over(canvas)
    assert desk.frame("lr", BOTTOM)[0] == ("lr", 0.0, True)
    assert desk.frame("r", BOTTOM) == (("r", 0.0, True), REST) and router.owner is card         # until all are up
    assert desk.frame("", BOTTOM) == (REST, ("", 0.0, True)) and router.owner is None
    assert desk.frame("m", BOTTOM) == (REST, ("m", 0.0, True)) and router.owner is canvas
    assert desk.frame("m") == (REST, ("m", 0.0, True)) and not router.pressed
    assert desk.frame("l") == (("l", 0.0, True), REST)                  # one came up and the other went down in between


def test_a_layer_that_wants_all_keys_gets_the_next_press_too(desk):
    """But not the wheel: one can zoom with a number field open."""
    router, card, canvas = desk.router, desk.card, desk.canvas
    card.all_keys = True
    assert desk.frame(at=BOTTOM, wheel=1.0) == (REST, ("", 1.0, True))
    assert desk.frame("l", BOTTOM) == (("l", 0.0, True), REST) and router.owner is card and router.over(canvas)
    card.all_keys = False                               # the press has closed what was open
    assert desk.frame("l", BOTTOM) == (("l", 0.0, True), REST)
    desk.frame("", BOTTOM)
    assert desk.frame("l", BOTTOM) == (REST, ("l", 0.0, True))


def test_the_others_are_told_of_a_press(desk):
    card, canvas = desk.card, desk.canvas
    desk.frame("l")
    desk.frame("lr", BOTTOM)                            # belongs to the same drag
    assert (card.others, canvas.others) == (0, 1)
    desk.frame()
    desk.frame("r", BOTTOM)
    desk.frame("r")
    assert (card.others, canvas.others) == (1, 1)


def test_a_message_is_not_in_the_way_of_a_drag(desk):
    router, card, canvas = desk.router, desk.card, desk.canvas
    desk.frame("l", BOTTOM)
    card.message = 1e9
    desk.frame("l", BOTTOM)
    assert router.over(canvas)
    desk.frame("l", TOP)
    assert router.over(card)
    desk.frame("", BOTTOM)
    desk.frame("", BOTTOM)
    assert router.over(card)
    desk.frame("l", BOTTOM)
    assert router.owner is card                         # to dismiss it


def test_the_wheel_is_for_the_topmost_layer_under_the_pointer(desk):
    assert desk.frame(wheel=2.0) == (("", 2.0, True), REST)
    assert desk.frame(at=BOTTOM, wheel=2.0) == (REST, ("", 2.0, True))
    desk.frame("l", BOTTOM)
    assert desk.frame("l", BOTTOM, wheel=1.0) == (REST, ("l", 1.0, True))
    assert desk.frame("l", TOP, wheel=1.0) == (REST, ("l", 0.0, True))          # for nobody during somebody else's drag


def test_keys_go_through_the_layers_and_then_run_commands():
    desk = Desk(wants="a")
    desk.frame(keys="abc", text="abc")
    assert desk.card.got == ["a"] and desk.ran == ["b", "c"] and desk.canvas.typed == "abc"
    desk.card.all_keys = True
    desk.frame(keys="de", text="de")
    assert desk.card.got == ["a", "d", "e"] and desk.ran == ["b", "c"] and desk.canvas.typed == "abc"


def test_space_runs_its_command_once_it_is_let_go(desk):
    desk.frame(keys=["space"], space=True)
    assert desk.ran == []
    desk.frame()
    assert desk.ran == ["space"]
    desk.frame(keys=["space"], space=True)              # Space and a drag
    desk.frame("l", BOTTOM, space=True)
    desk.frame()
    desk.card.wants = {"space"}                         # it pressed a button of the card
    desk.frame(keys=["space"], space=True)
    desk.frame()
    desk.card.wants = set()
    desk.frame(keys=["space"], space=True)              # a menu opened meanwhile
    desk.card.all_keys = True
    desk.frame(space=True)
    desk.card.all_keys = False
    desk.frame()
    assert desk.ran == ["space"]


def test_a_layer_can_take_the_place_of_another(desk):
    desk.frame()
    other = Notes(100)
    desk.router.replace(desk.card, other)
    assert desk.router.over(other)
    desk.frame("l")
    assert other.seen == [("l", 0.0, True)] and desk.router.owner is other and len(desk.card.seen) == 1


def test_a_lost_focus_releases_everything(desk):
    desk.frame("l", BOTTOM, keys=["up", "space"], up=True, space=True)
    assert desk.router.owner is desk.canvas and desk.router.free("up")
    assert desk.frame("l", BOTTOM, up=True, space=True, lost_focus=True) == (REST, ("", 0.0, True))
    assert desk.canvas.seen[-2] == "let go" and "let go" not in desk.card.seen, "only who had the drag"
    assert desk.router.owner is None and not desk.router.free("up")
    desk.frame(lost_focus=True)
    assert desk.canvas.seen.count("let go") == 1
    assert desk.ran == ["up"]                           # which has no command, and Space was no tap


def test_a_held_key_is_free_only_if_nobody_wanted_it(desk):
    router, repeat = desk.router, KeyPress("down", repeat=True)
    assert not router.free("down")
    desk.frame(keys=["down"], down=True)
    assert router.free("down") and not router.free("up")
    desk.frame(down=True)
    assert router.free("down")
    desk.frame()
    assert not router.free("down")
    desk.card.wants = {"down"}
    desk.frame(keys=["down"], down=True)
    desk.card.wants = set()
    desk.frame(keys=[repeat], down=True)
    assert not router.free("down")
    desk.frame()
    desk.frame(keys=["down"], down=True)
    desk.card.all_keys = True                           # something opened that wants all keys
    desk.frame(down=True)
    assert not router.free("down")
    desk.card.all_keys = False
    desk.frame(keys=[repeat], down=True)
    assert not router.free("down")                      # until it is pressed anew


# ---- the same with real widgets over the real canvas

class KitLayer:
    """A small user interface of the kit."""

    def __init__(self, ui):
        self.ui = ui

    def hit(self, x, y, passing=False):
        return self.ui.covers(x, y, messages=not passing)

    def pressed_elsewhere(self):
        self.ui.leave()

    def pointer(self, state, active):
        self.ui.pointer(state if active else state._replace(x=-1.0, y=-1.0))

    def keys(self, presses, text):
        return self.ui.keys(presses, text)

    def takes_keys(self):
        return self.ui.takes_keys

    def cancel(self):
        return False

    def let_go(self):
        self.ui.let_go()


class Screen:
    """A card with one slider, a canvas, and hands. The keyboard repeats a held key in every frame."""

    def __init__(self):
        self.session = make_session(FakeEngine())
        camera = self.session.camera
        self.ui = Ui(camera.width, camera.height, 1.0)
        slider = Slider("size", Rect(10, 8, 220, 44), SimpleValue("Size", 5, 0, 9))
        self.ui.panels.append(Panel("card", Rect(10, 10, 240, 60), [slider]))
        self.canvas = CanvasLayer(self.session)
        self.router = Router((KitLayer(self.ui), self.canvas), functools.partial(keymap.run, self.session))
        self.clock = itertools.count(1)
        self.held = None
        self.at = camera.width / 2, camera.height / 2
        self.ui.refresh(0.0)

    def frame(self, held=None, left=False, press=None):
        """One frame with a key held down. press: another one that goes down. Returns the zoom."""
        presses = [KeyPress(held, repeat=held == self.held)] if held else []
        presses += [KeyPress(press)] if press else []
        self.held = held
        frame = Input(PointerState(*self.at, left, time=next(self.clock) / 60), tuple(presses), up=held == "up",
                      down=held == "down", seconds=1 / 60)
        self.router.process(frame)
        self.canvas.frame(frame, self.router)
        self.ui.refresh(frame.pointer.time)
        return self.session.camera.zoom


@pytest.fixture
def screen():
    return Screen()


def test_a_lost_focus_clicks_nothing(screen):
    """A button that is held while another program comes to the front has not been let go."""
    clicked, state = [], PointerState(60.0, 120.0, left=True, time=1.0)
    button = Button("go", Rect(10, 8, 100, 30), SimpleAction("go", "Go", command=lambda: clicked.append(1)))
    screen.ui.panels.append(Panel("other", Rect(10, 100, 240, 60), [button]))
    screen.ui.refresh(0.5)
    for lost in (True, False):
        screen.router.process(Input(state))
        assert button.pressed
        screen.router.process(Input(state._replace(left=False), lost_focus=lost))
        assert not button.pressed and len(clicked) == (not lost)


def test_a_menu_keeps_the_arrow_keys(screen):
    ui, menu = screen.ui, screen.ui.floating.menu
    ui.open_menu(Rect(300, 40, 80, 30), [SimpleAction(str(i), f"Scene {i}") for i in range(20)])
    lit, zoom = [], screen.session.camera.zoom
    for _ in range(10):
        assert screen.frame("down") == zoom
        lit += [row.key for row in menu.panel.widgets if row.hover]
    assert lit == [str(i) for i in range(10)]
    assert screen.frame("down", press="escape") == zoom and not menu.open
    assert all(screen.frame("down") == zoom for _ in range(5))          # still held, but not for the zoom
    screen.frame()
    assert screen.frame("down") < zoom
    assert screen.session.notices.current is None                       # Esc was for the menu


def test_a_number_field_keeps_the_arrow_keys(screen):
    zoom = screen.frame()
    slider = screen.ui.find("size")
    box = slider.field_box()
    middle, screen.at = screen.at, (10 + box.x + box.w - 6, 10 + box.y + box.h / 2)
    screen.frame(left=True)
    screen.frame()
    screen.at = middle
    assert screen.ui.panels[0].editor
    assert all(screen.frame("up") == zoom for _ in range(10))
    assert screen.frame("up", press="escape") == zoom and not screen.ui.panels[0].editor
    assert all(screen.frame("up") == zoom for _ in range(5))
    screen.frame()
    assert screen.frame("up") > zoom
