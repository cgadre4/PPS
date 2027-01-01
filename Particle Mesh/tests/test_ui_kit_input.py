"""
The UI kit with a scripted mouse, keyboard and clock: who gets a press, what the widgets do with it, typing, scrolling
and popovers. No window and no GPU; test_ui_kit.py says how to run it without the shared set-up.
"""
import itertools
import os
import random
import sys

import numpy as np
import pytest

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PM_DIR)

from particle_mesh.ui.kit import panel as panel_module
from particle_mesh.ui.kit import surface as surface_module
from particle_mesh.ui.kit.events import KeyPress, PointerState, Wheel
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import DIVIDER, SimpleAction, SimpleValue
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.popovers import tooltip_panel
from particle_mesh.ui.kit.tokens import ui_scale
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.kit.widgets.buttons import Area, Button, IconButton, SectionHeader, Toggle
from particle_mesh.ui.kit.widgets.choices import Segmented
from particle_mesh.ui.kit.widgets.readouts import Figure
from particle_mesh.ui.kit.widgets.sliders import Dial, InlineSlider, Slider
from particle_mesh.ui.kit.widgets.text import Text
from particle_mesh.ui.kit.widgets.tiles import PictureTile

CANVAS = (500, 60)


class Desk:
    """A small screen with an inspector at the right and a bar at the bottom, and the hands that use it."""

    def __init__(self, width=640, height=480, scale=1.0, room=300, moves=True):
        self.ui = Ui(width, height, scale, moves)
        self.time = 100.0
        self.at, self.held, self.shift = (0.0, 0.0), (), False
        self.strength = SimpleValue("Strength", .64, .01, 100, log=True, help="How hard particles pull on each other.")
        self.softening = SimpleValue("Softening", 1.5, .1, 10, unit="cells")
        self.exposure = SimpleValue("Exposure", 1, -4, 4, default=0)
        self.size = SimpleValue("Size", 200, 10, 1000, unit="px")
        self.ran = []
        self.on = False
        self.force = 0
        self.inspector = Panel("inspector", Rect(16, 16, 268, room), build=self._inspector, fit=True)
        self.bar = Panel("bar", Rect(300, 400, 300, 48), [
            InlineSlider("size", Rect(12, 8, 180, 32), self.size, 50),
            IconButton("clear", Rect(200, 6, 36, 36), self.action("clear", icon="trash", shortcut="C", help="All.")),
            IconButton("off", Rect(244, 6, 36, 36), self.action("off", icon="undo", enabled_when=lambda: False))])
        self.ui.panels += [self.inspector, self.bar]
        self.ui.refresh(self.time)
        self.ui.take_dirty()

    def action(self, name, **kwargs):
        usual = {"id": name, "label": name.capitalize(), "command": lambda: self.ran.append(name)}
        return SimpleAction(**usual | kwargs)

    def _flip(self):
        self.on = not self.on

    def _inspector(self, panel):
        forces = [self.action(f"force{i}", label=n, command=lambda i=i: setattr(self, "force", i),
                              active_when=lambda i=i: self.force == i) for i, n in enumerate(("Gravity", "Springs"))]
        widgets, y = [SectionHeader("force", Rect(16, 8, 236, 36), "Force")], 46
        if panel.is_open("force"):
            widgets += [Segmented("kind", Rect(16, y, 236, 32), forces),
                        Slider("strength", Rect(16, y + 40, 236, 44), self.strength),
                        Slider("softening", Rect(16, y + 86, 236, 44), self.softening)]
            y += 134
        widgets += [SectionHeader("look", Rect(16, y, 236, 36), "Appearance", "Ember"),
                    Slider("exposure", Rect(16, y + 40, 236, 44), self.exposure),
                    Toggle("auto", Rect(16, y + 88, 236, 32), self.action("auto", command=self._flip,
                                                                          active_when=lambda: self.on))]
        return widgets

    # ---- hands

    def frame(self, dt=.016, wheel=0.0, ctrl=False):
        """One frame. Returns whether the UI had the mouse."""
        self.time += dt
        x, y = self.at
        mine = self.ui.pointer(PointerState(x, y, "l" in self.held, "r" in self.held, "m" in self.held, ctrl,
                                            self.shift, Wheel(wheel), self.time))
        self.ui.refresh(self.time)
        return mine

    def move(self, x, y):
        self.at = (x, y)
        return self.frame()

    def hold(self, buttons="l", at=None):
        self.at, self.held = at or self.at, buttons
        return self.frame()

    def let_go(self):
        self.held = ()
        return self.frame()

    def click(self, key, buttons="l"):
        self.frame(dt=1)                        # far enough from the last click
        self.move(*self.ui.find(key).centre())
        self.hold(buttons)
        return self.let_go()

    def on_track(self, key, t):
        """The place on the screen where the slider's knob is at the unit position t."""
        slider = self.ui.find(key)
        return slider.panel.to_screen(slider._at(t), slider.track()[2])

    def press(self, *keys, text="", **modifiers):
        return self.ui.keys([KeyPress(k, **modifiers) for k in keys], text)


def option_centre(choices, i):
    """In screen pixels."""
    return choices.panel.to_screen(*choices.option_rect(i).centre)


# ---- who gets a press


def test_a_slider_dragged_off_its_card_stays_with_the_ui():
    d = Desk()
    assert d.hold(at=d.on_track("strength", .5))
    for x in np.linspace(150, 630, 9):
        assert d.move(x, 60)
    assert d.strength.get() == 100
    d.move(-500, 900)
    assert d.strength.get() == .01
    assert not d.let_go() or d.inspector.contains(*d.at)
    d.at = CANVAS
    assert not d.frame() and not d.hold()
    assert d.strength.get() == .01


def test_a_press_on_the_canvas_never_becomes_a_ui_gesture():
    d = Desk()
    before = d.strength.get()
    assert not d.hold(at=CANVAS)
    for t in (.2, .8):
        assert not d.move(*d.on_track("strength", t))
    assert not d.hold("lr") and not d.hold("r")                 # another button joins and stays
    assert d.strength.get() == before and d.ui.take_dirty() == []
    assert d.let_go()                                           # nothing is held: the cursor is over a card
    assert d.hold() and d.strength.get() != before


@pytest.mark.parametrize("button", ["r", "m"])
def test_other_buttons_on_a_card_are_used_up_without_an_action(button):
    d = Desk()
    d.click("clear", button)
    d.move(*d.on_track("strength", .9))
    assert d.hold(button) and d.move(*CANVAS)                   # and it keeps that press
    d.let_go()
    assert d.ran == [] and d.strength.get() == .64


def test_a_button_released_elsewhere_does_nothing():
    d = Desk()
    d.click("clear")
    assert d.ran == ["clear"]
    d.hold(at=d.ui.find("clear").centre())
    assert d.ui.find("clear").pressed
    d.move(*CANVAS)
    assert not d.ui.find("clear").pressed
    d.let_go()
    d.click("off")
    assert d.ran == ["clear"]


def test_choices_and_switches():
    d = Desk()
    kind = d.ui.find("kind")
    d.move(*option_centre(kind, 1))
    d.hold()
    assert d.force == 0
    d.let_go()
    assert d.force == 1
    d.hold(at=option_centre(kind, 0))
    d.move(*option_centre(kind, 1))
    d.let_go()                                                  # down and up over different ones
    assert d.force == 1
    d.click("auto")
    assert d.on


@pytest.mark.parametrize("key", ["escape", "enter"])
def test_a_menu_closed_by_a_key_forgets_the_press_on_a_row(key):
    d = Desk()
    d.ui.open_menu(Rect(300, 300, 40, 20), menu_of(d))
    d.hold(at=d.ui.find("m3").centre())
    d.press(key)
    d.let_go()
    assert d.ran == (["m3"] if key == "enter" else [])          # and not a second time


def test_a_press_ends_when_its_card_is_hidden():
    d = Desk()
    d.hold(at=d.ui.find("clear").centre())
    d.bar.visible = False
    assert d.frame() and not d.bar.get("clear").pressed         # the button is still down, and still the UI's
    d.bar.visible = True
    d.frame()
    d.let_go()
    assert d.ran == []
    kind = d.ui.find("kind")
    d.hold(at=option_centre(kind, 1))
    d.inspector.visible = False
    d.frame()
    d.inspector.visible = True
    d.let_go()
    d.move(*option_centre(kind, 0))
    assert d.force == 0 and kind.state()[0][1]                  # it lights up again: nothing is held


def test_the_cursor_over_a_card_that_disappears():
    """By its shortcut: the widget must not be painted once more where there is nothing now."""
    d = Desk()
    d.move(*d.ui.find("strength").centre())
    d.inspector.visible = False
    assert not d.frame()
    assert not d.ui._cards.pixels[20:300, 20:280].any()


def test_a_message_is_above_the_cards():
    d = Desk()
    d.ui.place_toasts(150, 200)
    d.ui.toast("Saved")
    d.frame()
    assert d.move(*d.ui.floating.toasts.panels[0].rect.centre)
    assert not any(w.hover for w in d.inspector.widgets)


# ---- sliders


def test_slider_ends_are_exact_and_a_press_jumps():
    d = Desk()
    d.hold(at=d.on_track("strength", 0))
    assert d.strength.get() == .01
    d.move(*d.on_track("strength", 1))
    assert d.strength.get() == 100
    d.move(*d.on_track("strength", .5))
    assert d.strength.get() == pytest.approx(1, rel=.05)        # the middle of 0.01..100 on a logarithmic scale


def test_a_value_knows_when_it_is_in_a_hand():
    """Also if the card goes away during the drag, and once for each press."""
    d = Desk()
    told = []
    for value in (d.strength, d.size):
        value.grabbed, value.released = lambda: told.append("grabbed"), lambda: told.append("released")
    d.hold(at=d.on_track("strength", .2))
    d.move(*d.on_track("strength", .4))
    assert told == ["grabbed"] and d.ui.holding
    d.let_go()
    assert told == ["grabbed", "released"] and not d.ui.holding
    d.hold(at=d.on_track("size", .2))
    d.bar.visible = False
    d.frame()
    assert told == ["grabbed", "released"] * 2 and not d.ui.holding


def test_a_dial_knows_it_too():
    told, angle = [], SimpleValue("Angle", 0, 0, 360)
    angle.grabbed, angle.released = lambda: told.append("grabbed"), lambda: told.append("released")
    d = Desk()
    d.ui.panels.append(Panel("dial", Rect(300, 100, 200, 120), [Dial("angle", Rect(16, 16, 168, 88), angle)]))
    d.frame()
    d.hold(at=d.ui.find("angle").centre())
    assert told == ["grabbed"]
    d.let_go()
    assert told == ["grabbed", "released"]


def test_a_press_on_the_knob_does_not_move_it():
    d = Desk()
    x, y = d.on_track("softening", d.softening.to_unit(1.5))
    d.hold(at=(x + 5, y))
    assert d.softening.get() == 1.5
    d.move(x + 5 + 222 / 2, y)                                  # the track is 236 - 14 long
    assert d.softening.get() == pytest.approx(1.5 + 9.9 / 2)


def test_a_click_beside_the_track_changes_nothing():
    """On the label it gives the slider the arrow keys. A drag from there moves the value from where it is."""
    d = Desk()
    for key, (dx, dy) in {"strength": (20, 11), "softening": (90, 8), "size": (14, 16)}.items():
        slider = d.ui.find(key)
        before = slider.value.get()
        d.frame(dt=1)
        x, y = slider.panel.to_screen(slider.rect.x + dx, slider.rect.y + dy)
        d.hold(at=(x, y))
        assert slider.value.get() == before and slider.focused
        d.let_go()
        assert slider.value.get() == before
        d.frame(dt=1)
        d.hold()
        d.move(x + 10, y)
        assert before < slider.value.get() < before * 3
        d.let_go()
    d.press("right")
    assert d.size.get() > before


def test_a_drag_on_the_number_moves_the_value_and_opens_no_field():
    d = Desk()
    slider = d.ui.find("softening")
    x, y = slider.panel.to_screen(slider.rect.right - 8, slider.rect.y + 10)
    d.hold(at=(x, y))
    d.move(x - 2, y)
    assert d.softening.get() == 1.5
    d.move(x - 20, y)
    assert d.softening.get() == pytest.approx(1.5 - 9.9 * 20 / 222)
    d.let_go()
    assert d.inspector.editor is None


def test_shift_is_ten_times_finer_from_where_it_went_down():
    d = Desk()
    x, y = d.on_track("softening", .5)
    d.hold(at=(x, y))
    start = d.softening.get()
    d.move(x + 22.2, y)
    at_shift = d.softening.get()
    assert at_shift == pytest.approx(start + .99)
    d.shift = True
    d.frame()
    assert d.softening.get() == at_shift
    d.move(x + 44.4, y)
    fine = d.softening.get()
    assert fine == pytest.approx(at_shift + .099)
    d.shift = False
    d.frame()                                                   # releasing it changes nothing
    assert d.softening.get() == fine
    d.move(x + 66.6, y)
    assert d.softening.get() == pytest.approx(fine + .99)


def test_a_double_click_sets_the_default():
    d = Desk()
    d.hold(at=d.on_track("exposure", .9))
    d.let_go()
    assert d.exposure.get() > 3
    d.hold()
    assert d.exposure.get() == 0
    d.move(d.at[0] - 30, d.at[1])                               # the rest of that gesture does nothing
    d.let_go()
    assert d.exposure.get() == 0
    d.frame(dt=1)
    for x in (.9, .7):                                          # two quick presses in different places: no double click
        d.hold(at=d.on_track("exposure", x))
        d.let_go()
    assert d.exposure.get() == pytest.approx(1.6, abs=.05)


def test_the_wheel_over_a_slider_does_not_change_it():
    d = Desk()
    d.move(*d.on_track("strength", .5))
    assert d.frame(wheel=3)
    assert d.strength.get() == .64


# ---- typing a number


def open_field(d, key="softening"):
    slider = d.ui.find(key)
    d.frame(dt=1)
    d.hold(at=slider.panel.to_screen(slider.rect.right - 8, slider.rect.y + 10))
    d.let_go()
    return d.ui.find(f"{key}.edit")


@pytest.mark.parametrize("typed,number", [("2.5", 2.5), ("3,5", 3.5), ("0.0015k", 1.5), ("99", 10), ("-1", .1)])
def test_a_typed_number_is_accepted_and_clamped(typed, number):
    d = Desk()
    d.softening.set(4)
    field = open_field(d)
    assert field.text == "4"
    keys = [{".": "period", "-": "minus"}.get(c, c) for c in typed if c != ","]
    assert d.press(*keys, text=typed) == [] and field.text == typed
    assert d.press("enter") == [] and d.softening.get() == number
    assert d.inspector.editor is None
    assert [p.key for p in d.press("enter", "r")] == ["enter", "r"]


def test_escape_restores_and_nonsense_stays_open():
    d = Desk()
    field = open_field(d)
    d.press("e", "minus", "x", text="e-x")
    assert field.text == "e-"
    d.press("enter")
    assert field.wrong and d.inspector.editor is field and d.softening.get() == 1.5
    d.press("backspace", "backspace", "2", text="2")            # keys and characters in the order they were typed
    assert field.text == "2" and not field.wrong
    assert d.press("escape") == [] and d.softening.get() == 1.5 and d.inspector.editor is None


def test_an_untouched_field_does_not_round_the_value():
    d = Desk()
    d.size.set(123.456789)
    d.hold(at=(300 + 12 + 175, 424))
    d.let_go()
    assert d.ui.find("size.edit").text == "123.457"
    d.press("tab")
    assert d.size.get() == 123.456789


def test_a_click_elsewhere_accepts_and_is_not_one_on_the_canvas():
    d = Desk()
    open_field(d)
    d.press("7", text="7")
    assert d.hold(at=CANVAS)
    assert d.softening.get() == 7 and d.inspector.editor is None
    assert d.move(CANVAS[0] + 5, CANVAS[1])
    d.let_go()
    assert not d.hold()


def test_a_double_click_on_a_number_leaves_all_of_it_selected():
    d = Desk()
    field = open_field(d)
    d.hold()
    d.let_go()
    d.press("7", text="7")
    assert field.text == "7"
    d.hold()
    d.let_go()
    assert field.caret == field.anchor                          # the third press only moves the caret


def test_a_field_on_a_hidden_card_does_not_take_the_keys():
    d = Desk()
    open_field(d)
    d.press("7", text="7")
    d.inspector.visible = False
    assert d.press("m", text="m") == [KeyPress("m")]
    d.inspector.visible = True
    d.frame()
    assert d.inspector.editor is None and d.softening.get() == 1.5


def test_keys_that_are_held_down_do_not_flicker():
    d = Desk()
    d.click("look")                                             # folded
    d.press("tab", shift=True)
    d.press("tab")
    assert d.ui.find("look").focused
    for i in range(4):
        assert d.press("space", repeat=i > 0) == []
    assert d.inspector.is_open("look")
    d.press("tab")
    for i in range(4):
        assert d.press("enter", repeat=i > 0) == [] and d.inspector.editor
    d.press("escape")
    d.ui.load_overlay([("Help", [SimpleAction("help", "Shortcuts", shortcut="F1")])])
    d.ui.open_overlay()
    assert d.press("escape", repeat=True) == [] and d.ui.floating.overlay.open


def test_moving_the_caret():
    d = Desk()
    field = open_field(d)
    d.press("1", "2", "3", "4", text="1234")
    d.press("left", "left", "delete", "home", "delete")
    assert field.text == "24"
    d.press("end", "left")
    d.press("left", shift=True)
    d.press("9", text="9")
    assert field.text == "94"
    d.press("a", ctrl=True)
    d.press("backspace")
    assert field.text == ""


# ---- the keyboard without a field


def test_tab_moves_the_focus_and_unused_keys_come_back():
    d = Desk()
    d.click("force")                                            # fold it: the inspector was used last
    assert not d.inspector.is_open("force")
    assert d.press("tab") == [] and d.ui.find("look").focused
    d.press("tab", shift=True)
    d.press("space")                                            # unfolds it again, and the focus stays there
    assert d.inspector.is_open("force") and d.ui.find("force").focused
    d.press("tab", "tab")
    assert d.ui.find("strength").focused
    unit = d.strength.to_unit(d.strength.get())
    d.press("right")
    assert d.strength.to_unit(d.strength.get()) == pytest.approx(unit + .01)
    d.press("left", shift=True)
    assert d.strength.to_unit(d.strength.get()) == pytest.approx(unit + .009)
    assert [p.key for p in d.press("space", "r", "up")] == ["space", "r", "up"]
    assert d.press("z", ctrl=True) == [KeyPress("z", ctrl=True)]
    d.press("enter")
    assert d.inspector.editor and d.press("escape") == []
    assert d.press("escape") == [] and not d.ui.find("strength").focused
    assert d.press("escape") == [KeyPress("escape")]


def test_a_mouse_click_takes_the_focus_away():
    """Or the space bar would press the button that was clicked last instead of pausing."""
    d = Desk()
    d.click("clear")
    assert d.press("space") == [KeyPress("space")]
    d.press("tab", shift=True)
    assert d.ui.find("size").focused                            # Tab goes on from there, over disabled ones
    d.click("clear")
    assert not d.ui.find("size").focused


def test_a_click_takes_the_focus_from_a_hidden_card_too():
    d = Desk()
    d.click("force")
    d.press("tab")
    d.inspector.visible = False
    d.frame()
    assert d.press("space") == [KeyPress("space")]
    d.hold(at=CANVAS)
    d.let_go()
    d.inspector.visible = True
    d.frame()
    assert not any(w.focused for w in d.inspector.widgets)


@pytest.mark.parametrize("key,step", [("left", 5), ("right", -5)])
def test_a_dial_turns_with_the_mouse_and_the_keys(key, step):
    d, angle = Desk(), SimpleValue("Direction", 90, 0, 360)
    d.bar.add(Dial("dial", Rect(256, 2, 40, 40), angle))
    d.frame()
    x, y = d.ui.find("dial").centre()
    for (dx, dy), degrees in (((15, 0), 0), ((0, -15), 90), ((-15, 0), 180), ((0, 15), 270)):       # y is down
        d.hold(at=(x + dx, y + dy))
        assert angle.get() == pytest.approx(degrees)
        d.move(x + dx * 9, y + dy * 9)                          # only the direction counts
        assert angle.get() == pytest.approx(degrees)
        d.let_go()
        d.frame(dt=1)
    d.press("tab", shift=True)
    d.press("tab")
    assert d.ui.find("dial").focused
    angle.set(2 if step < 0 else 358)
    d.press(key)
    assert angle.get() == pytest.approx((2 if step < 0 else 358) + step - 360 * (1 if step > 0 else -1))


# ---- scrolling


def test_nothing_lights_up_while_the_wheel_turns():
    d = Desk(room=180)
    d.move(*d.ui.find("strength").centre())
    assert d.ui.find("strength").hover
    d.frame(wheel=-1)
    assert not any(w.hover for w in d.inspector.widgets)
    d.frame()                                                   # the mouse rests, but over another widget now
    under = d.inspector.widget_at(*(v / d.ui.scale for v in d.at))
    assert [w for w in d.inspector.widgets if w.hover] == [under] != [d.ui.find("strength")]


def test_scrolling_hits_what_is_drawn():
    d = Desk(room=180)
    assert d.inspector.scroll_limit == pytest.approx(d.inspector.extent - 180, abs=1)
    x, y = d.on_track("exposure", .2)
    assert y > 16 + 180                                         # below the card
    d.move(100, 100)
    d.frame(wheel=-2)
    assert d.inspector.scroll == 96
    d.move(*CANVAS)
    whole = Desk(room=600)
    shift = d.on_track("exposure", .2)[1] - whole.on_track("exposure", .2)[1]
    assert shift == -96
    a, b = d.ui._cards.pixels, whole.ui._cards.pixels
    assert np.array_equal(a[16 + 20:16 + 160, 20:270], b[16 + 116:16 + 256, 20:270])
    d.hold(at=d.on_track("exposure", 1))
    assert d.exposure.get() == 4 and d.inspector.widget_at(*d.at).key == "exposure"


@pytest.mark.parametrize("scale", [1.0, 1.75])
def test_a_scrolled_card_repaints_exactly_and_keeps_to_itself(scale):
    d = Desk(1120, 840, scale, room=180)
    outside = d.ui._cards.pixels.copy()
    d.move(100 * scale, 100 * scale)
    d.frame(wheel=-1.5)
    d.move(*d.on_track("strength", .3))
    d.hold()
    partly = d.ui._cards.pixels.copy()
    d.inspector.stale = True
    d.ui.refresh(d.time)
    assert np.array_equal(d.ui._cards.pixels, partly)
    x0, y0, x1, y1 = d.inspector.box
    partly[y0:y1, x0:x1] = outside[y0:y1, x0:x1] = 0
    assert np.array_equal(partly, outside)


def test_the_scroll_bar_can_be_dragged_and_stays_in_range():
    d = Desk(room=180)
    bar = d.inspector._bar
    assert d.hold(at=bar.centre())
    assert d.inspector.scroll == 0
    d.move(d.at[0] + 200, 1000)
    assert d.inspector.scroll == d.inspector.scroll_limit
    d.move(d.at[0], -1000)
    assert d.inspector.scroll == 0
    d.let_go()
    d.at = (100, 100)
    d.frame(wheel=-100)
    assert d.inspector.scroll == d.inspector.scroll_limit
    d.click("look")                                             # and Tab brings back what is out of sight
    d.press("tab", "tab", "tab")
    assert d.ui.find("force").focused and d.inspector.scroll == 0


def test_the_scroll_bar_is_held_while_the_card_changes():
    d = Desk(room=180)
    assert d.hold(at=d.inspector._bar.centre())
    d.move(d.at[0], d.at[1] + 20)
    d.inspector.stale = True                                    # painted anew, such as after a change of the scene
    d.frame()
    before = d.inspector.scroll
    d.move(d.at[0], d.at[1] + 20)
    assert d.inspector.scroll > before and d.inspector._bar.pressed
    d.inspector.place(Rect(16, 16, 268, 440))                   # high enough now
    d.move(d.at[0], d.at[1] + 20)
    assert d.inspector.scroll == 0 == d.inspector.scroll_limit
    d.let_go()


def test_a_field_opens_in_sight():
    d = Desk(room=180)
    d.click("force")
    d.click("force")
    d.press("tab", "tab")
    d.move(100, 100)
    d.frame(wheel=-9)
    d.press("enter")
    field = d.inspector.editor
    assert field and d.inspector.rect.contains(*field.on_screen()[:2])


def test_folding_makes_the_card_smaller():
    d = Desk(room=400)
    before = d.inspector.rect.h
    d.click("force")
    assert d.inspector.rect.h == before - 134
    with pytest.raises(KeyError):
        d.ui.find("strength")
    d.click("force")
    assert d.inspector.rect.h == before and d.ui.find("strength")


# ---- the list of changes


def paste(planes, dirty):
    for layer, x, y, pixels, _, *_ in dirty:
        h, w = pixels.shape[:2]
        assert pixels.flags.c_contiguous
        if layer == "cards":
            assert 0 <= x and 0 <= y and h and w
            planes["cards"][y:y + h, x:x + w] = pixels


def test_the_changes_rebuild_the_picture_on_a_random_walk():
    d = Desk(560, 420, 1.0, room=180)
    d.bar.room = d.bar.rect = Rect(240, 340, 300, 48)
    d.bar.stale = True
    d.ui.take_dirty()
    planes = {"cards": d.ui._cards.pixels.copy()}
    rng = random.Random(4)
    spots = [w.key for w in d.inspector.widgets + d.bar.widgets]
    for i in range(300):
        what = rng.random()
        spot = rng.choice(spots)
        if what < .3 and (widget := next((p.get(spot) for p in d.ui.panels if p.get(spot)), None)):
            d.move(*widget.centre())
        elif what < .6:
            d.held = rng.choice(("", "l", "l", "r"))
            d.frame()
        elif what < .8:
            d.move(d.at[0] + rng.uniform(-60, 60), d.at[1] + rng.uniform(-40, 40))
        elif what < .9:
            d.frame(wheel=rng.choice((-1, 1)))
        else:
            d.press(rng.choice(("tab", "enter", "left", "right", "escape", "5")), text="")
            d.frame()
        paste(planes, d.ui.take_dirty())
        if i % 10 == 0:
            assert np.array_equal(planes["cards"], d.ui._cards.pixels), i
    assert np.array_equal(planes["cards"], d.ui._cards.pixels)


def test_the_changes_rebuild_the_picture_when_cards_cross_and_come_and_go():
    d = Desk(560, 420, 1.0, room=240)
    d.bar.place(Rect(150, 180, 300, 48))
    d.frame()
    rng = random.Random(5)
    d.ui.take_dirty()
    planes = {"cards": d.ui._cards.pixels.copy()}
    for i in range(120):
        card = rng.choice(d.ui.panels)
        d.at = card.rect.x + rng.random() * card.rect.w, card.rect.y + rng.random() * card.rect.h
        d.held = rng.choice(("", "", "l"))
        what = rng.random()
        if what < .1:
            card.visible = not card.visible
        elif what < .15:
            d.ui.panels.reverse()
        elif what < .2:
            card.place(card.room.moved(rng.randint(-20, 20), rng.randint(-20, 20)))
        elif what < .4:
            d.press(rng.choice(("tab", "enter", "right", "escape")))
        d.frame(wheel=rng.choice((0, 0, 1, -1)))
        paste(planes, d.ui.take_dirty())
        if i % 10 == 9:
            for panel in d.ui.panels:
                panel.stale = True
            d.ui._cards.settle()
            assert np.array_equal(planes["cards"], d.ui._cards.pixels), i


def test_nothing_changes_when_nothing_happens():
    d = Desk()
    d.move(*d.ui.find("strength").centre())
    d.frame(dt=.1)                              # it lights up
    d.ui.take_dirty()
    for _ in range(3):
        d.frame()
        assert d.ui.take_dirty() == []


# ---- popovers


def menu_of(d, count=5):
    return [d.action(f"m{i}", label=f"Scene {i}", icon="disk", shortcut="Ctrl+Z", enabled_when=lambda i=i: i != 1,
                     active_when=lambda i=i: i == 2) for i in range(count)]


def test_a_menu_runs_one_entry_and_closes():
    d = Desk()
    actions = menu_of(d)
    d.ui.open_menu(d.ui.rect_of("clear"), [*actions[:3], DIVIDER, *actions[3:]])
    d.frame()
    d.click("m3")
    assert d.ran == ["m3"]
    assert not d.ui.floating.menu.open
    with pytest.raises(KeyError):
        d.ui.find("m4")


@pytest.mark.parametrize("height,count,whole", [(900, 18, True), (900, 19, False), (480, 9, True), (480, 15, False)])
def test_a_menu_shows_what_fits_and_that_there_is_more(height, count, whole):
    """The menu of the window hid its last three rows, among them Quit, and ended between two of them."""
    d = Desk(height=height)
    d.ui.open_menu(Rect(300, 8, 40, 20), menu_of(d, count))
    menu = d.ui.floating.menu.panel
    lower = menu.rect.h + menu.scroll
    cut = [w.key for w in menu.widgets if w.rect.y < lower < w.rect.bottom]
    assert (menu.scroll_limit == 0, not cut) == (whole, whole)
    if not whole:
        row = menu.get(cut[0]).rect
        assert abs(lower - row.centre[1]) < 1


def test_a_press_beside_a_menu_closes_it_and_is_used_up():
    d = Desk()
    d.ui.open_menu(Rect(300, 300, 40, 20), menu_of(d))
    assert not d.move(*CANVAS)                                  # only over it the mouse is the UI's
    assert d.hold() and not d.ui.floating.menu.open
    d.let_go()
    assert not d.hold()
    d.let_go()
    d.ui.open_menu(Rect(300, 300, 40, 20), menu_of(d))
    d.hold(at=d.ui.panels[1].get("clear").centre())
    d.let_go()
    assert d.ran == []


def test_a_menu_with_the_keyboard():
    d = Desk()
    d.frame()
    d.ui.open_menu(Rect(300, 100, 40, 20), menu_of(d, 20))
    menu = d.ui.floating.menu.panel
    assert d.press("down", "down") == [] and menu.get("m2").hover        # over the disabled one
    d.frame()                                                   # a resting mouse does not take it back
    assert menu.get("m2").hover
    d.press("up", "up")
    assert menu.get("m19").hover and menu.scroll == menu.scroll_limit > 0
    assert d.press("r") == [] and d.press("enter") == [] and d.ran == ["m19"]
    d.ui.open_menu(Rect(300, 100, 40, 20), menu_of(d))
    assert d.press("escape") == [] and not d.ui.floating.menu.open and d.ran == ["m19"]


@pytest.mark.parametrize("corner", [(4, 4), (4, 420), (500, 4), (500, 420)])
@pytest.mark.parametrize("size", [(120, 40), (60, 52)])
def test_menu_and_tooltip_stay_inside_the_window(corner, size):
    ui = Ui(640, 480, 1.0)
    help_text = "Smooths the pull at very short range. Raise it if dense cores look noisy, or if the picture flickers."
    ui.panels.append(Panel("p", Rect(*corner, *size), [
        Button("b", Rect(4, 4, 40, 32), SimpleAction("b", "Softening", help_text, shortcut="Ctrl+Z, U"))]))
    x, y = ui.find("b").centre()
    ui.pointer(PointerState(x, y, time=1))
    ui.refresh(1.0)
    ui.refresh(2.0)
    tip, window = ui.floating.tooltip.panel, Rect(0, 0, 640, 480)
    assert tip.rect.fitted(window.inset(8)) == tip.rect and tip.rect.w <= 280
    assert not tip.rect.overlaps(ui.panels[0].rect)
    assert all(w.rect.right <= tip.rect.w and w.rect.bottom <= tip.rect.h and not w.cut for w in tip.widgets)
    ui.open_menu(ui.rect_of("b"), [SimpleAction(str(i), f"Entry number {i}") for i in range(9)])
    ui.refresh(3.0)
    menu = ui.floating.menu.panel
    assert menu.rect.fitted(window.inset(8)) == menu.rect and not menu.rect.overlaps(ui.rect_of("b"))
    for _, x, y, pixels, *_ in ui.take_dirty():
        assert x >= 0 and y >= 0 and x + pixels.shape[1] <= 640 and y + pixels.shape[0] <= 480


def test_when_a_tooltip_comes_and_goes():
    d = Desk()
    d.move(*d.ui.find("strength").centre())
    d.frame(dt=.4)
    assert not d.ui.floating.tooltip.open
    d.frame(dt=.1)
    assert d.ui.floating.tooltip.open
    d.move(*d.ui.find("softening").centre())                    # has no help text
    assert not d.ui.floating.tooltip.open
    d.move(*d.ui.find("clear").centre())
    d.frame(dt=.11)                                             # one was open just before
    assert d.ui.floating.tooltip.panel.get("title0").text == "Clear"
    d.hold()
    assert not d.ui.floating.tooltip.open
    d.frame(dt=2)
    d.let_go()
    d.frame(dt=2)
    assert not d.ui.floating.tooltip.open                               # not again until the cursor was elsewhere
    d.move(*CANVAS)
    d.move(*d.ui.find("strength").centre())
    d.frame(dt=.3)
    assert not d.ui.floating.tooltip.open


def test_toasts_stack_expire_and_can_be_clicked_away():
    d = Desk()
    for text in ("One", "Two", "Three", "Four"):
        d.ui.toast(text)
    assert [t.text for t in d.ui.floating.messages] == ["Two", "Three", "Four"]
    d.frame(dt=2)
    d.ui.toast("Two", "warning")                                # again: later, not twice
    assert [t.text for t in d.ui.floating.messages] == ["Three", "Four", "Two"]
    newest = d.ui.floating.toasts.panels[0]
    assert newest.get("line0").text == "Two" and newest.get("icon").icon == "warning"
    assert d.hold(at=newest.rect.centre)
    assert [t.text for t in d.ui.floating.messages] == ["Three", "Four"]
    d.let_go()
    d.frame(dt=2.1)
    assert not d.ui.floating.messages and not d.ui.floating.toasts.open
    d.frame(dt=1)
    d.ui.take_dirty()
    assert not d.hold(at=newest.rect.centre)


def test_a_layer_fades_in_and_ends_with_an_empty_image():
    """A fade hands out no pixels."""
    d = Desk()
    d.ui.toast("Saved")
    seen, images = [], []
    for _ in range(12):
        d.frame(dt=.02)
        images += [p for p in d.ui.take_dirty() if p.layer == "toasts"]
        seen.append(d.ui.opacity["toasts"])
    assert seen[0] == 0 and seen == sorted(seen) and len({*seen}) in (6, 7, 8) and seen[-1] == 1
    steps = np.diff(seen[:8])
    assert steps[0] == max(steps) and steps[-1] == min(steps), "it does not end slowly"
    assert len(images) == 1 and images[0].pixels.max() == 255
    d.frame(dt=5)
    assert 0 <= d.ui.opacity["toasts"] < 1
    d.frame(dt=.2)
    gone, = [p for p in d.ui.take_dirty() if p.layer == "toasts"]
    assert gone.pixels.size == 0
    d.frame()
    assert d.ui.take_dirty() == []


def test_a_fade_can_turn_round():
    d = Desk()
    d.ui.open_menu(Rect(10, 10, 100, 30), [d.action("one")])
    d.frame()
    d.ui.take_dirty()
    d.frame(dt=.05)
    before = d.ui.opacity["menu"]
    assert .4 < before < .9
    d.ui.floating.menu.hide()
    d.frame(dt=.001)
    assert before - .05 < d.ui.opacity["menu"] < before


def _face(d, key):
    """What the screen shows where a widget is."""
    x, y, w, h = map(round, d.ui.find(key).on_screen())
    return d.ui._cards.pixels[y:y + h, x:x + w].astype(int)


def test_what_the_pointer_is_on_lights_up_little_by_little():
    d = Desk()
    button = d.ui.find("clear")
    dark = _face(d, "clear")
    d.move(*button.centre())
    faces = [_face(d, "clear")]
    for _ in range(6):
        d.frame()
        faces.append(_face(d, "clear"))
    lit = faces[-1]
    far = [np.abs(face - lit).sum() for face in faces]
    assert np.abs(dark - lit).sum() > far[0] > 0 and far == sorted(far, reverse=True) and len({*far}) == 5, far
    button.panel.stale = True
    d.frame(dt=1)
    assert np.array_equal(_face(d, "clear"), lit), "it ended with other colours than it is painted with"
    # On its way back it turns round where it is
    d.move(5, 470)
    d.frame()
    halfway = _face(d, "clear")
    d.at = button.centre()
    d.frame(dt=.0001)
    assert np.abs(_face(d, "clear") - halfway).max() <= 2 and not np.array_equal(halfway, lit)
    d.hold()                                    # a press shows at once
    pressed = _face(d, "clear")
    d.frame(dt=1)
    assert np.array_equal(_face(d, "clear"), pressed) and not np.array_equal(pressed, lit)


def test_a_number_that_changes_with_the_light_under_it_does_not_fade():
    """Both came in one frame, and for a moment the old number could be read through the new one."""
    d, number = Desk(), ["10.8 M"]
    d.ui.panels.append(card := Panel("status", Rect(300, 20, 200, 60), [
        Area("all", Rect(5, 5, 190, 50), d.action("all")), Text("count", Rect(16, 20, 100, 20), lambda: number[0])]))
    d.frame()
    number[0] = "10.1 M"
    d.move(*d.ui.find("all").centre())
    shown = _face(d, "count")
    d.frame(dt=1)
    assert np.array_equal(_face(d, "count"), shown)
    card.stale = True
    d.frame(dt=1)
    assert np.array_equal(_face(d, "count"), shown), "it is painted anew with other colours"


@pytest.mark.parametrize("make", [
    lambda place, now: Text("count", place, lambda: now[0]),
    lambda place, now: Figure("count", place, lambda: now[0], "of 100 M")])
def test_another_number_is_there_at_once(make):
    d, number = Desk(), ["10.8 M"]
    d.ui.panels.append(Panel("status", Rect(300, 20, 200, 60), [make(Rect(16, 20, 160, 20), number)]))
    d.frame()
    number[0] = "10.1 M"
    d.frame(dt=0.001)
    shown = _face(d, "count")
    d.frame(dt=1)
    assert np.array_equal(_face(d, "count"), shown)


def test_without_motion_everything_changes_at_once():
    d = Desk(moves=False)
    d.move(*d.ui.find("clear").centre())
    lit = _face(d, "clear")
    d.frame(dt=1)
    assert np.array_equal(_face(d, "clear"), lit)
    d.ui.open_menu(Rect(10, 10, 100, 30), [d.action("one")])
    d.frame()
    d.ui.take_dirty()
    d.frame(dt=.001)
    assert d.ui.opacity["menu"] == 1
    d.ui.floating.menu.hide()
    d.frame(dt=.001)
    assert d.ui.opacity["menu"] == 0


def test_a_message_from_before_the_first_frame_lasts_as_long():
    """The clock of the caller starts anywhere."""
    for start in (0.0, 5000.0):
        ui = Ui(640, 480, 1.0)
        ui.toast("No GPU found")
        ui.refresh(start)
        ui.refresh(start + 3.9)
        assert ui.floating.toasts.open
        ui.refresh(start + 4.1)
        assert not ui.floating.toasts.open


def test_empty_menus_and_overlays_do_not_open():
    d = Desk()
    d.ui.open_menu(Rect(300, 300, 40, 20), [])
    d.ui.open_menu(Rect(300, 300, 40, 20), [DIVIDER])
    d.ui.open_overlay()
    assert d.ui.floating.modal is None


def test_a_long_path_is_shown_in_full():
    d = Desk(1280, 900)
    path = "C:/Users/Someone/Pictures/ParticleMesh/2026-12-27_a_galaxy_with_a_very_long_name_and_more.png"
    d.ui.toast(f"Saved {path}")
    d.bar.add(Text("path", Rect(4, 4, 60, 20), path))
    d.frame()
    tip = d.ui.find("path").tip()
    card = tooltip_panel(tip, Rect(300, 300, 60, 20), d.bar.rect, d.ui.window, 1.0)
    for panel in (d.ui.floating.toasts.panels[0], card):
        lines = [w for w in panel.widgets if isinstance(w, Text)]
        assert path in "".join(w.text for w in lines) and all(w.rect.right <= panel.rect.w for w in lines)
        assert not any(w.cut for w in lines)


def shortcuts():
    return [(f"Group {g}", [SimpleAction(f"a{g}{i}", f"Command {i}", shortcut="Ctrl+Shift+Z") for i in range(6)])
            for g in range(5)]


def test_the_shortcut_overlay_closes_with_escape_or_a_press_beside_it():
    d = Desk(1280, 900)
    d.ui.load_overlay(shortcuts())
    for close in (lambda: d.press("escape"), lambda: d.hold(at=CANVAS)):
        d.ui.open_overlay()
        card = d.ui.floating.overlay.panel
        assert card.rect.fitted(d.ui.window) == card.rect
        for a, b in itertools.combinations([w for w in card.widgets if isinstance(w, Text)], 2):
            assert not a.rect.overlaps(b.rect)
        assert d.move(*CANVAS)                                  # it has the mouse, wherever that is
        assert d.hold(at=card.rect.centre) and d.press("x") == [] and d.ui.floating.overlay.open
        d.let_go()
        close()
        assert not d.ui.floating.overlay.open
        d.let_go()


def test_a_note_that_appears_ends_neither_a_drag_nor_a_press_nor_a_number():
    """It is there because of the slider that is being dragged, or because of the simulation, at any time."""
    d = Desk()
    notes, build = [], d.inspector._build

    def with_notes(panel):
        widgets = build(panel)
        for widget in widgets if notes else ():
            widget.rect = widget.rect.moved(0, 24)
        return [*[Text("note", Rect(16, 4, 236, 20), "Slow")] * len(notes), *widgets]
    d.inspector._build, d.inspector._structure = with_notes, lambda: len(notes)

    def note():
        notes[:] = [] if notes else [1]
        d.frame()
        assert (d.inspector.get("note") is not None) == bool(notes)
    d.hold(at=d.on_track("strength", .5))
    note()
    d.move(d.on_track("strength", 1)[0] + 50, d.at[1])
    assert d.strength.get() == 100
    note()
    d.move(d.on_track("strength", 0)[0] - 50, d.at[1])
    assert d.strength.get() == .01
    d.let_go()
    d.move(*CANVAS)
    assert d.strength.get() == .01 and not d.ui.find("strength").pressed

    d.frame(dt=1)
    d.hold(at=option_centre(d.ui.find("kind"), 1))
    note()
    d.at = option_centre(d.ui.find("kind"), 1)
    d.let_go()
    assert d.force == 1

    slider = d.ui.find("softening")
    d.frame(dt=1)
    d.hold(at=slider.panel.to_screen(*slider.number_box().centre))
    d.let_go()
    d.press("2", text="2")
    note()
    field, slider = d.inspector.editor, d.ui.find("softening")
    assert field.rect == slider.field_box() and field in d.inspector.widgets
    d.press("5", text="5")
    d.press("enter")
    assert d.softening.get() == 10 and not d.inspector.editor


# ---- painting in stages


class Clock:
    """Stands for the module time in the kit: every look at it takes a tenth of a second."""

    def __init__(self, monkeypatch):
        self.now = 0.0
        for module in (panel_module, surface_module):
            monkeypatch.setattr(module, "time", self)

    def perf_counter(self):
        self.now += .1
        return self.now


def test_a_new_layout_is_painted_in_stages_behind_the_old_one(monkeypatch):
    """The pressed tile shows at once that it is the active one. All the rest comes together."""
    d = Desk()
    d.bar.add(Text("later", Rect(182, 8, 16, 32), lambda: "y" if d.force else "n"))
    slow = Clock(monkeypatch)
    kind, plane = d.ui.find("kind"), d.ui._cards.pixels
    d.inspector._structure = lambda: d.force
    d.inspector._built_for = 0
    d.ui.refresh(d.time)
    d.ui.take_dirty()
    old = plane.copy()
    d.move(*option_centre(kind, 1))
    d.hold()
    d.held = ()
    d.ui.pointer(PointerState(*d.at, time=d.time))
    assert d.force == 1 and not np.array_equal(plane, old)
    old, frames = plane.copy(), 0
    d.ui.refresh(d.time, budget=.25)
    while not d.inspector.attached:
        assert np.array_equal(plane[:310, :290], old[:310, :290])
        d.ui.take_dirty()
        d.ui.refresh(d.time, budget=.25)
        frames += 1
    assert 1 < frames < 12 and slow.now > 1
    d.ui.refresh(d.time)
    before = plane.copy()
    d.inspector.stale = True
    d.ui.refresh(d.time)
    assert np.array_equal(plane, before)


def test_a_large_change_is_handed_out_in_pieces_that_belong_together():
    d = Desk()
    plane = d.ui._cards.pixels.copy()
    d.click("look")
    d.click("look")
    d.click("force")
    d.strength.set(5)
    d.ui.find("size").value.set(300)
    d.frame()
    planes, handed = {"cards": plane}, []
    while dirty := d.ui.take_dirty(room=20_000):
        paste(planes, dirty)
        handed.append(sum(p.pixels.shape[0] * p.pixels.shape[1] for p in dirty))
        group = [p for p in dirty if p.together]
        assert group and all(p.eases for p in group)
        last = [p.last for p in group]
        assert not any(last[:-1]) and last[-1] == d.ui.cards.surface.told
    assert len(handed) > 3 and max(handed) <= 30_000 and np.array_equal(plane, d.ui._cards.pixels)


def test_a_card_that_is_shown_again_is_not_painted_again(monkeypatch):
    """Only what has changed meanwhile."""
    d = Desk()
    before, drawn, draw = d.ui._cards.pixels.copy(), [], Panel._draw
    monkeypatch.setattr(Panel, "_draw", lambda self, w, part=None: (drawn.append(w.key), draw(self, w, part)))
    d.inspector.visible = False
    d.frame()
    d.inspector.visible = True
    d.frame()
    assert not drawn and np.array_equal(d.ui._cards.pixels, before)
    d.inspector.visible = False
    d.frame()
    d.exposure.set(3)
    d.inspector.visible = True
    d.frame()
    assert "exposure" in drawn and "strength" not in drawn


def test_messages_are_painted_once():
    d = Desk()
    d.ui.toast("One")
    d.frame()
    first = d.ui.floating.toasts.panels[0]
    view = first._view
    d.ui.toast("Two", "warning")
    d.frame()
    assert d.ui.floating.toasts.panels[1] is first and first._view is view and first.attached
    image, = [p for p in d.ui.take_dirty() if p.layer == "toasts"]
    assert image.pixels.shape[0] > 2 * first.size[1]


def test_messages_wait_for_the_overlay_and_last_as_long():
    d = Desk(1280, 900)
    d.ui.load_overlay(shortcuts())
    d.ui.open_overlay()
    d.ui.toast("Saved", seconds=1)
    d.frame(dt=5)
    assert not d.ui.floating.toasts.open
    d.press("escape")
    d.frame()
    assert d.ui.floating.toasts.open
    d.frame(dt=.9)
    assert d.ui.floating.toasts.open
    d.frame(dt=.2)
    assert not d.ui.floating.toasts.open


def test_a_message_with_a_button():
    d = Desk(1280, 900)
    d.ui.place_toasts(500, 800)
    for text in ("one", "two"):
        d.ui.toast(text, seconds=60, action=d.action(f"do {text}", label="Do it"))
    d.ui.toast("only words", seconds=60)
    d.frame(dt=1)

    def press(panel, x, y):
        d.move(*panel.to_screen(x, y))
        assert d.hold()
        d.let_go()
    words, two, one = d.ui.floating.toasts.panels
    assert words.get("answer") is None
    press(two, *two.get("answer").rect.centre)
    assert d.ran == ["do two"] and [m.text for m in d.ui.floating.messages] == ["one", "only words"]
    press(one, *one.get("icon").rect.centre)                    # beside the button: it has been read
    assert d.ran == ["do two"] and [m.text for m in d.ui.floating.messages] == ["only words"]


def page(d, name, across=3, down=2):
    chosen = d.action("chosen", active_when=lambda: True)
    tiles = [PictureTile(f"{x}{y}", Rect(20 + 340 * x, 20 + 90 * y, 320, 80), chosen if (x, y) == (1, 0) else d.action(
        f"{x}{y}", enabled_when=lambda on=(x, y) != (2, 0): on), lambda w, h: np.full((h, w, 3), 90, np.uint8), "note")
        for y in range(down) for x in range(across)]
    return Panel(name, Rect(40, 60, 1060, 220), tiles)


def test_the_keys_lead_from_one_tile_to_the_next():
    d = Desk(1280, 900)
    d.ui.load_page("tiles", page(d, "tiles"))
    d.ui.open_overlay("tiles")
    d.frame()

    def focus():
        return next((w.key for w in d.ui.floating.overlay.panel.widgets if w.focused), None)
    assert focus() is None
    steps = [("down", "10"), ("right", "21"), ("right", "21"), ("up", "10"), ("left", "00"), ("down", "01"),
             ("tab", "11")]
    for key, where in steps:                    # first the one that is chosen. 20 is switched off
        assert d.press(key) == [] and focus() == where, key
    d.press("enter")
    assert d.ran == ["11"]
    d.press("escape")
    assert not d.ui.floating.page and d.press("down") != []


def test_a_page_is_handed_over_before_it_opens():
    """In small pieces if somebody says in time that it may be wanted, otherwise in larger ones."""
    d = Desk(1280, 900)
    d.ui.load_page("tiles", page(d, "tiles"))
    d.ui.load_overlay(shortcuts())
    for _ in range(200):                                        # they are painted when there is time
        d.frame()
    d.ui.take_dirty()

    def pieces(room):
        """How many frames it takes, and the most pixels in one of them."""
        sizes = []
        while not sizes or sizes[-1]:
            d.frame()
            sizes.append(sum(p.pixels.size // 4 for p in d.ui.take_dirty(room) if p.layer == "overlay"))
            assert len(sizes) == 1 or not sizes[-1] or d.ui.opacity["overlay"] == 0
        return len(sizes) - 1, max(sizes)
    for name in ("tiles", "help"):                              # the second time another page had the place
        d.ui.prepare_overlay(name)
        frames, most = pieces(3e5)
        assert frames > 2 and most <= 1.1e5 and not d.ui.floating.page
        d.ui.open_overlay(name)
        d.frame(dt=1)
        assert d.ui.opacity["overlay"] == 1 and not [p for p in d.ui.take_dirty(3e5) if p.layer == "overlay"]
        d.press("escape")
        d.frame(dt=1)
    d.ui.open_overlay("tiles")                                  # without a warning
    frames, most = pieces(2e5)
    assert frames == 2 and most <= 2.1e5
    d.frame(dt=1)
    assert d.ui.opacity["overlay"] == 1


def test_one_page_takes_the_place_of_another():
    d = Desk(1280, 900)
    d.ui.load_page("tiles", page(d, "tiles"))
    d.ui.load_overlay(shortcuts())
    shown = {}
    for name in ("tiles", "help", "tiles"):
        d.ui.open_overlay(name)
        d.frame()
        assert d.ui.floating.page == name
        part, = (p for p in d.ui.take_dirty() if p.layer == "overlay")
        assert (part.x, part.y, part.x + part.pixels.shape[1], part.y + part.pixels.shape[0]) == part.of    # all of it
        assert shown.setdefault(name, part.of) == part.of
        d.frame(dt=1)
        assert d.ui.opacity["overlay"] == 1
    assert shown["tiles"] != shown["help"]
    d.ui.open_overlay("nothing of this name")
    assert d.ui.floating.page == "tiles"


def test_the_overlay_is_painted_before_it_is_wanted():
    """But whoever shows it gets it when it is opened, all at once."""
    d = Desk(1280, 900)
    d.ui.load_overlay(shortcuts())
    for _ in range(200):
        d.ui.refresh(d.time, budget=.0025)
        assert not [p for p in d.ui.take_dirty(room=1e9) if p.layer == "overlay"]
    overlay = d.ui.floating.overlay
    assert overlay.panels[0].attached and d.ui.opacity["overlay"] == 0 == d.ui.dim
    d.ui.open_overlay()
    d.frame()
    part, = (p for p in d.ui.take_dirty() if p.layer == "overlay")
    assert (part.x, part.y, part.x + part.pixels.shape[1], part.y + part.pixels.shape[0]) == part.of
    d.frame(dt=1)
    assert d.ui.opacity["overlay"] == 1 and d.ui.dim == .5
    d.ui.close_overlay()
    d.frame(dt=1)
    d.ui.open_overlay()
    d.frame(dt=1)
    assert not [p for p in d.ui.take_dirty() if p.layer == "overlay"]


# ---- the window


def test_scale_follows_the_height():
    assert ui_scale(1080) == 1 and ui_scale(2160) == 1.75 and ui_scale(720) == 1 and ui_scale(2160, 1.2) == 2.1
