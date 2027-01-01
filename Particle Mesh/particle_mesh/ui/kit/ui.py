"""
The whole UI: panels, popovers, and who gets the mouse and the keys.

The press decides. A press on a card belongs to the UI until the buttons are up again, wherever the cursor goes, and a
press on the canvas never becomes a UI gesture. The caller only learns "mine" or "not mine"; tools, pan and zoom are its
own business.
"""
import math
from collections.abc import Sequence
from time import perf_counter

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Dirty, KeyPress, PointerState, Touch
from particle_mesh.ui.kit.floating import Floating
from particle_mesh.ui.kit.focus import WAYS, next_towards, stops
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import Action
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.popovers import overlay_panel
from particle_mesh.ui.kit.surface import Surface
from particle_mesh.ui.kit.widgets.base import Widget

# Keys that put a character into the text of the same frame
_PRINTING = {*"abcdefghijklmnopqrstuvwxyz0123456789", "space", "plus", "minus", "period"}
TURNS = 4                       # frames until every card has been asked whether it has changed, while the user rests


class Ui:
    def __init__(self, width: int, height: int, scale: float | None = None, moves: bool = True):
        """width, height: of the window in pixels. scale: default tokens.ui_scale(height). moves: False: no fades,
        everything changes at once."""
        self.moves = moves
        self.panels: list[Panel] = []           # bottom to top; change the list as you like
        self.width, self.height = width, height
        self.scale = T.ui_scale(height) if scale is None else scale
        self._cards = Surface("cards", width, height, self.scale)
        self._cards.panels = self.panels
        self.floating = Floating(width, height, self.scale, self.moves)
        self._pointer = PointerState(-1, -1)
        self._owner: str | None = None          # of the buttons that are down: "ui" or "canvas"
        self._grabbed: Widget | None = None     # the widget the left button went down on
        self._hot: Widget | None = None         # the one under the cursor that would react
        self._over = False                      # the cursor is over the UI
        self._scrolled = False                  # the wheel moved a panel in this frame
        self._clicked: tuple[Widget | None, PointerState] = (None, self._pointer)       # the last press and its widget
        self._focused: Widget | None = None
        self._recent: Panel | None = None       # the panel used last: Tab starts there
        self._turn = 0                          # whose turn it is in refresh()
        self._started = self._handed_out = False
        self.complete = False                   # the last refresh() and take_dirty() left nothing for the next ones
        self._hidden = False                    # in_stages() was called, and not all has been painted once

    @property
    def window(self) -> Rect:
        """In logical pixels."""
        return self.floating.window

    # ---- for the caller

    def in_stages(self) -> None:
        """For a user interface that nobody sees before it is `complete`. Called before the first refresh(), which then
        keeps to its budget like the later ones, and so does take_dirty()."""
        self._started = self._handed_out = self._hidden = True

    def find(self, key: str) -> Widget:
        """The widget with this key: in an open popover, else in the topmost panel that has one. KeyError if none."""
        self._cards.lay_out()
        modal = self.floating.modal
        for panel in (*(modal.panels if modal else ()), *reversed(self.panels)):
            if panel.visible and (widget := panel.get(key)):
                return widget
        raise KeyError(key)

    def rect_of(self, key: str) -> Rect:
        """Where a widget is on the screen in logical pixels, such as the anchor of the menu it opens."""
        return self.find(key).on_screen()

    def toast(self, text: str, level: str = "info", seconds: float = T.Motion.TOAST,
              action: Action | None = None) -> None:
        """A message at the bottom. level: info, ok, warning or error. The same text again only lasts longer.
        action: what a button on it does."""
        self.floating.say(text, level, seconds, action)

    def withdraw_toast(self, text: str) -> None:
        """Takes a message away before its time."""
        self.floating.withdraw(text)

    def place_toasts(self, middle: float, bottom: float) -> None:
        """Where the lower edge of the newest message goes, in logical pixels; those that are shown move there.
        Default: the middle of the window, 96 above its lower edge."""
        self.floating.place_toasts(middle, bottom)

    def open_menu(self, anchor: Rect, actions: Sequence[Action]) -> None:
        """anchor: what it belongs to, in logical pixels of the screen (rect_of). model.DIVIDER between two actions
        draws a line."""
        self.floating.open_menu(anchor, actions)

    def load_page(self, name: str, panel: Panel) -> None:
        """A page that the overlay can show. It is painted a little in every frame that has nothing else to paint, so
        that it opens at once."""
        self.floating.load_page(name, panel)

    def load_overlay(self, groups: Sequence[tuple[str, Sequence[Action]]]) -> None:
        """The page "help": shortcuts, in titled groups."""
        self.load_page("help", overlay_panel(groups, self.window))

    def prepare_overlay(self, page: str) -> None:
        """The pointer is on the button that opens it, for example: then it is there at once."""
        self.floating.prepare_page(page)

    def open_overlay(self, page: str = "help") -> None:
        """Escape or a press beside it closes it."""
        self._set_focus(None)
        self.floating.open_page(page)

    def close_overlay(self) -> None:
        self.floating.close_overlay()

    @property
    def takes_keys(self) -> bool:
        """Whether all keys are for the UI now: a menu, the overlay or a number field is open."""
        return self.floating.modal is not None or any(panel.editor for panel in self.panels)

    def tag(self, text: str, x: float, y: float) -> None:
        """A few words centred at a place of the screen (in its pixels), for this frame: call it in every one."""
        self.floating.tag(text, x / self.scale, y / self.scale)

    def covers(self, x: float, y: float, messages: bool = True) -> bool:
        """Whether something of the UI is at this place, in screen pixels, or has the mouse for itself. messages:
        False: what is under one counts instead of it. While `takes_keys`, the next press is for the UI in any
        case."""
        x, y = x / self.scale, y / self.scale
        return (self.floating.modal is not None or messages and self.floating.toast_at(x, y) is not None
                or self._panel_at(x, y, messages) is not None)

    def leave(self) -> None:
        """The user has pressed a button somewhere else, which pointer() is not told: no widget keeps the keys."""
        self._set_focus(None)

    def covered(self) -> list[Rect]:
        """Where the cards are in the picture that take_dirty() describes, in screen pixels, and what floats over
        them."""
        boxes = [*self._cards.covered(), *self.floating.covered()]
        return [Rect(x0, y0, x1 - x0, y1 - y0) for x0, y0, x1, y1 in boxes]

    def refresh(self, time: float, budget: float = math.inf, resting: bool = False) -> None:
        """Once per frame: changes from outside, tooltips, toasts, fades. budget: seconds for painting what is new. A
        card that needs more shows what it did until all of it is painted. The first call takes as long as it needs.
        resting: the user does nothing, so the cards take turns: each is asked in one of TURNS frames."""
        began, budget = perf_counter(), budget if self._started else math.inf
        self._started = True
        self._turn = (self._turn + 1) % TURNS
        for i, panel in enumerate(self.panels):
            if panel.visible:
                panel.animate(time, self.moves)
                if not resting or i % TURNS == self._turn:
                    panel.refresh()
        # What the new widgets took to make counts too, but something is painted in every frame
        budget = max(budget - (perf_counter() - began), budget / 4)
        self.complete = settled = self._cards.settle(budget)
        self.floating.refresh(time, self._owner is not None, budget if settled else 0.0)

    def take_dirty(self, room: float = math.inf) -> list[Dirty]:
        """The rectangles that changed since the last call, from the lowest layer to the topmost. The first one
        of all is the whole of "cards". After that `room` is about how many pixels of them it is at most, and as many
        of a page that opens: the rest follows, from the top down."""
        room = room if self._handed_out else math.inf
        self._handed_out = True
        if self._hidden and not self.complete:
            return []
        self._hidden = False
        changes = self._cards.take(room) + self.floating.take(room)
        self.complete = self.complete and self._cards.told
        return changes

    @property
    def opacity(self) -> dict[str, float]:
        """How visible each layer is, 0 to 1."""
        return {layer.name: layer.opacity for layer in self.floating.layers}

    @property
    def dim(self) -> float:
        """How much darker the cards and what is under them are, 0 to 1."""
        return self.floating.dim

    # ---- mouse

    @property
    def holding(self) -> bool:
        """Whether a button that went down on a widget is still down."""
        return self._grabbed is not None

    def pointer(self, state: PointerState) -> bool:
        """One frame of the mouse. True: the UI has it in this frame."""
        self._cards.lay_out()
        before, self._pointer = self._pointer, state
        buttons, were, scrolled = state[2:5], before[2:5], False
        x, y = state.x / self.scale, state.y / self.scale
        if self._grabbed:
            self._move_grabbed(x, y, state)
        if any(buttons) and not any(a and b for a, b in zip(buttons, were, strict=True)):
            self._owner = "ui" if self._press(x, y, state) else "canvas"
        elif not any(buttons):
            self._owner = None
        if state.wheel and self._owner != "canvas" and not self._grabbed and (panel := self._panel_at(x, y)):
            at = panel.scroll
            panel.scroll_to(at - state.wheel * T.WHEEL_STEP)
            scrolled = panel.scroll != at
        moved = state[:2] != before[:2] or self._scrolled
        self._scrolled = scrolled
        self._hover(x, y, moved)
        return self._owner == "ui" or self._owner is None and self._over

    def _panel_at(self, x: float, y: float, messages: bool = True) -> Panel | None:
        """The card under the cursor. While a menu or the overlay is open, only that can be. Of a message only
        its button counts, unless messages do not count at all."""
        if messages and self.floating.toast_at(x, y) is not None:
            return self.floating.toast_with_button(x, y)
        modal = self.floating.modal
        for panel in modal.panels if modal else reversed(self.panels):
            if panel.visible and not panel.passive and panel.contains(x, y):
                return panel
        return None

    def _press(self, x: float, y: float, state: PointerState) -> bool:
        """A button went down. Whether it belongs to the UI."""
        floating = self.floating
        floating.close_tooltip(until_moved=True)
        self._set_focus(None)
        panel = self._panel_at(x, y)
        if floating.modal and not panel:
            floating.modal.hide()
            return True
        widget = panel.widget_at(x, y) if panel else None
        typed = self._end_typing(unless=widget)
        if panel is None and (message := floating.toast_at(x, y)) is not None:
            floating.dismiss(message)
            return True
        if panel is None:
            return typed                        # the click that ends typing is not also one on the canvas
        if floating.overlay.open or panel in self.panels and not floating.modal:
            self._recent = panel
        if state.left and widget and widget.panel and widget.interactive and widget.enabled():
            self._grab(widget, x, y, state)
        return True

    def _grab(self, widget: Widget, x: float, y: float, state: PointerState) -> None:
        last, at = self._clicked
        # the first click on a number opens a field over it, so the second one is on that
        same = last is widget or widget is widget.panel.editor and last and widget.key == f"{last.key}.edit"
        double = same and state.time - at.time < T.Motion.DOUBLE_CLICK \
            and max(abs(state.x - at.x), abs(state.y - at.y)) <= T.DOUBLE_CLICK_REACH * self.scale
        self._clicked = widget, state._replace(time=float("-inf")) if double else state
        self._grabbed, widget.pressed = widget, True
        widget.press(Touch(*widget.panel.to_content(x, y), state.shift, double))
        if widget.wants_keys:
            self._set_focus(widget)
        self._update(widget)

    def _move_grabbed(self, x: float, y: float, state: PointerState) -> None:
        widget = self._grabbed
        if not self._on_screen(widget.panel):   # laid out again, hidden or closed meanwhile
            self._let_go()
            return
        touch = Touch(*widget.panel.to_content(x, y), state.shift)
        inside = widget.hit(touch.x, touch.y) and widget.panel.contains(x, y)
        if state.left:
            widget.pressed = widget.holds or inside
            widget.drag(touch)
        else:
            self._grabbed, widget.pressed = None, False
            widget.release(touch, inside and widget.enabled())
        self._update(widget)

    def _on_screen(self, panel: Panel | None) -> bool:
        if panel is None or not panel.visible:
            return False
        return panel in self.panels or any(layer.open and panel in layer.panels for layer in self.floating.layers)

    def _let_go(self) -> None:
        """Ends the press on a widget as if the button had gone up far away from it."""
        widget, self._grabbed = self._grabbed, None
        if widget:
            widget.pressed = False
            widget.release(Touch(float("-inf"), float("-inf")), False)

    @staticmethod
    def _update(widget: Widget) -> None:
        """Repaints it if it changed, in the same frame, so that a drag feels tight."""
        if widget.panel and widget.look() != widget.shown:
            widget.panel.redraw(widget)

    def _hover(self, x: float, y: float, moved: bool) -> None:
        """Lights the widget under the cursor. While a button is down, only the one it holds."""
        if self._owner is not None:
            self._heat(self._grabbed)
            return
        self._cards.lay_out()                   # a click may have folded a section
        panel, floating = self._panel_at(x, y), self.floating
        widget = panel.widget_at(x, y) if panel else None
        self._over = panel is not None or floating.overlay.open or floating.toast_at(x, y) is not None
        if self._scrolled:                      # nothing lights up while the widgets fly by, only in the next frame
            self._heat(None)
            floating.point(None, self._pointer.time)
            return
        if widget and (moved or widget is not self._hot):
            widget.point(*widget.panel.to_content(x, y))
        if moved or not floating.menu.open:     # in a menu the arrow keys move the light too: a resting mouse leaves it
            self._heat(widget if widget and widget.interactive and widget.enabled() else None)
        floating.point(widget, self._pointer.time)

    def _heat(self, widget: Widget | None) -> None:
        before, self._hot = self._hot, widget
        if before is not None and before is not widget:
            before.hover = False
            self._update(before)
        if widget is not None:
            widget.hover = True
            self._update(widget)

    # ---- keys

    def keys(self, presses: Sequence[KeyPress], text: str = "") -> list[KeyPress]:
        """The keys that went down in this frame and what they typed. Returns the ones the UI has no use for."""
        if not presses and not text:
            return []
        self._cards.lay_out()
        if self.floating.overlay.open:
            for press in presses:
                self._overlay_key(press)
            return []
        typing = next((p for p in self.panels if p.editor), None)
        if typing and not self.floating.menu.open:
            self._type(typing, presses, text)
            return []
        return [press for press in presses if not self._key(press)]

    def _type(self, panel: Panel, presses: Sequence[KeyPress], text: str) -> None:
        """Keys and characters come separately. Put together in order if they match, else the characters first."""
        field = panel.editor
        text = "".join(char for char in text if char.isprintable())
        if sum(p.key in _PRINTING and not p.ctrl for p in presses) != len(text):
            field.type(text)
            text = ""
        for press in presses:
            if panel.editor is not field:       # Enter or Escape closed it
                return
            if press.key in _PRINTING and not press.ctrl:
                field.type(text[:1])
                text = text[1:]
            else:
                field.key_down(press)
        self._update(field)

    def _end_typing(self, unless: Widget | None) -> bool:
        """A click elsewhere accepts the number, or leaves the value alone if it is none. Whether a field was open."""
        for panel in self.panels:
            if panel.editor and panel.editor is not unless:
                if not panel.editor.accept():
                    panel.close_editor()
                return True
        return False

    def _key(self, press: KeyPress) -> bool:
        """Whether the UI has used the key."""
        if self.floating.menu.open:
            self._menu_key(press)
            return True
        if press.key == "tab" and not press.ctrl:
            return self._move_focus(-1 if press.shift else 1)
        widget = self._with_focus()
        if widget is None or press.ctrl:
            return False
        if press.key == "escape":
            self._set_focus(None)
            return True
        used = widget.enabled() and widget.key_down(press)
        self._update(widget)
        return used

    def _overlay_key(self, press: KeyPress) -> None:
        """The overlay keeps all keys, too. The arrows lead from one of its widgets to the next, unless that one has
        a use for them."""
        overlay, widget = self.floating.overlay, self._with_focus()
        if not overlay.open:                    # the key before has closed it
            return
        if press.key == "escape":
            if not press.repeat:
                overlay.hide()
        elif press.key == "tab":
            self._move_focus(-1 if press.shift else 1)
        elif widget and widget.enabled() and widget.key_down(press):
            self._update(widget)
        elif press.key in WAYS and (there := next_towards(overlay.panel, widget, *WAYS[press.key])):
            self._recent = overlay.panel
            overlay.panel.reveal(there)
            self._set_focus(there)

    def _menu_key(self, press: KeyPress) -> None:
        """A menu keeps all keys while it is open."""
        menu, key = self.floating.menu.panel, press.key
        if key == "escape":
            self.floating.menu.hide()
        elif key in ("enter", "space"):
            if self._hot in menu.widgets and not press.repeat:
                self.floating.pick(self._hot.action)
        elif row := self.floating.menu_row(key, self._hot):
            self._heat(row)
            menu.reveal(row)

    # ---- focus

    def _marked(self) -> Widget | None:
        """The widget that was given the focus, found again by its key if its panel was laid out anew."""
        if self._focused and self._focused.panel is None:
            self._focused = self._recent.get(self._focused.key) if self._recent else None
        return self._focused

    def _with_focus(self) -> Widget | None:
        """The same, but None while it is hidden."""
        widget = self._marked()
        return widget if widget and self._on_screen(widget.panel) else None

    def _set_focus(self, widget: Widget | None) -> None:
        before, self._focused = self._marked(), widget
        for w in (before, widget):
            if w:
                w.focused = w is widget
                self._update(w)

    def _move_focus(self, step: int) -> bool:
        """To the next widget of the panel used last, from the focused one or else the one clicked last."""
        panel = self._recent if self._recent in self.panels and self._recent.visible else None
        panel = self.floating.overlay.panel or panel or next((p for p in self.panels if p.visible and stops(p)), None)
        widgets = stops(panel) if panel else []
        if not widgets:
            return False
        self._recent = panel
        last = self._with_focus() or self._clicked[0]
        keys = [w.key for w in widgets]
        at = keys.index(last.key) if last and last.key in keys else -1 if step > 0 else 0
        widget = widgets[(at + step) % len(widgets)]
        panel.reveal(widget)
        self._set_focus(widget)
        return True
