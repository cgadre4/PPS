"""The four layers above the cards and when they come and go: a menu, a tooltip, all toasts, and an overlay, which shows
one of several pages."""
import math
from collections.abc import Sequence

from particle_mesh.ui.kit import popovers
from particle_mesh.ui.kit.events import Dirty
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import DIVIDER, Action
from particle_mesh.ui.kit.painter import Box
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.popovers import Layer, MenuRow, Toast
from particle_mesh.ui.kit.tokens import Motion
from particle_mesh.ui.kit.widgets.base import Widget

_NEVER = float("-inf")
DIM = 0.5                       # of everything under the overlay
IDLE, IDLE_ROOM = .001, 1e5     # seconds and pixels per frame for an overlay that nobody waits for


class Floating:
    def __init__(self, width: int, height: int, scale: float, moves: bool = True):
        """width, height: of the window in pixels. moves: False: no fades."""
        self.scale = scale
        self.window = Rect(0, 0, width / scale, height / scale)
        self.toasts, self.menu, self.tooltip = (Layer(name, width, height, moves=moves)
                                                for name in ("toasts", "menu", "tooltip"))
        self._new_page = lambda: Layer("overlay", width, height, kept=True, moves=moves)
        self.pages: dict[str, Layer] = {}       # what the overlay can show, by name
        self._page, self._no_page = "", self._new_page()
        self.toast_place = self.window.w / 2, self.window.h - 96.0       # (middle, lower edge) of the newest message
        self.messages: list[Toast] = []
        self.most = popovers.TOASTS                                 # messages at once
        self._waiting: list[tuple[str, str, float, Action | None]] = []     # from say() while the overlay was open
        self._time: float | None = None                             # of the last refresh
        self._pointed: tuple[Widget | None, int] = (None, -1)       # what a tooltip would be about, which part of it
        self._since = self._closed = _NEVER                         # when that began, when the last tooltip went
        self._tag: tuple[str, float, float] | None = None           # what tag() shows
        self._tagged = False                                        # it was called since the last refresh
        self._wanted = False                                        # this page of the overlay has been open
        self._used = False                                          # no tooltip until the cursor is over something else

    @property
    def page(self) -> str:
        """The name of the page that is open. "": none."""
        return self._page if self.overlay.open else ""

    @property
    def overlay(self) -> Layer:
        """The page that is open, or was the last one that was."""
        return self.pages.get(self._page, self._no_page)

    @property
    def layers(self) -> tuple[Layer, ...]:
        """From the lowest to the topmost."""
        return self.toasts, self.menu, self.tooltip, self.overlay

    @property
    def modal(self) -> Layer | None:
        """The layer that has the mouse and the keys for itself."""
        return self.overlay if self.overlay.open else self.menu if self.menu.open else None

    @property
    def dim(self) -> float:
        """How much darker everything under the overlay is, 0 to 1."""
        return DIM * self.overlay.opacity

    def covered(self) -> list[Box]:
        """The cards on all layers in pixels of the screen, but for a tag(), which may move in every frame."""
        return [box for layer in self.layers if layer.open and not (layer is self.tooltip and self._tag)
                for box in layer.covered()]

    def refresh(self, time: float, busy: bool, budget: float = math.inf) -> None:
        """Once per frame. busy: a mouse button is down. budget: seconds for painting."""
        if self._time is None:                  # messages from before the first frame count from now
            self.messages = [m._replace(until=m.until + time) for m in self.messages]
        self._time = time
        if self._tag and not self._tagged:
            self._tag = None
            self.close_tooltip(until_moved=True)
        self._tagged = False
        if not busy and not self._tag:
            self._maybe_tooltip()
        if any(message.until <= time for message in self.messages):
            self.messages = [m for m in self.messages if m.until > time]
            self._show_messages()
        if self._waiting and not self.overlay.open:
            waiting, self._waiting = self._waiting, []
            for message in waiting:
                self.say(*message)
        for layer in (self.toasts, self.menu, self.tooltip, *self.pages.values()):
            hidden = layer.kept and not layer.open
            if not layer.refresh(time, min(budget, IDLE) if hidden else budget):
                budget = 0.0                    # the others have to wait

    def take(self, room: float = math.inf) -> list[Dirty]:
        """What has changed. The overlay, by far the largest, is not in it before it is opened for the first time, or
        about to be: whoever shows all this would have it in every frame. room: pixels of it at most, until all of it is
        there."""
        self._wanted = self._wanted or self.overlay.open
        return [dirty for layer in (self.layers if self._wanted else self.layers[:-1])
                for dirty in layer.take(IDLE_ROOM if not layer.open else math.inf if layer.told else room)]

    # ---- menu and overlay

    def open_menu(self, anchor: Rect, actions: Sequence[Action]) -> None:
        if all(action.id == DIVIDER.id for action in actions):
            return
        self.close_tooltip(until_moved=True)
        self.menu.show([popovers.menu_panel(anchor, actions, self.window, self.pick, self.scale)], self.scale)

    def pick(self, action: Action) -> None:
        """Closes the menu, then runs the action: it may open another one."""
        self.menu.hide()
        action.run()

    def menu_row(self, key: str, current: Widget | None) -> MenuRow | None:
        """Where an arrow key, Home or End leads in the menu, from the row that is lit now."""
        rows = [w for w in self.menu.panel.widgets if isinstance(w, MenuRow) and w.enabled()]
        at = rows.index(current) if current in rows else -1
        steps = {"home": 0, "end": -1, "down": at + 1, "up": at - 1 if at >= 0 else -1}
        return rows[steps[key] % len(rows)] if rows and key in steps else None

    def load_page(self, name: str, panel: Panel) -> None:
        """Makes a page of the overlay, or another one of this name."""
        self._page = self._page or name
        if name not in self.pages:
            self.pages[name] = self._new_page()
        self.pages[name].load([panel], self.scale)

    def look_again(self) -> None:
        """Brings the pages up to date that are hidden, when there is time. Otherwise they are when they open."""
        for page in self.pages.values():
            page.look_again()

    def prepare_page(self, name: str) -> None:
        """It may be opened soon: hands it over a little at a time, while it is hidden."""
        if name in self.pages and not self.overlay.open and not self.overlay.opacity:
            self._turn_to(name)
            self._wanted = True

    def _turn_to(self, name):
        """This page takes the place of the other one on the screen."""
        if name != self._page:
            self.overlay.hide()
            self.overlay.opacity = 0.0
            self._page, self._wanted = name, False
            self.overlay.hand_out_again()

    def open_page(self, name: str) -> None:
        if name not in self.pages:
            return
        self._turn_to(name)
        self.menu.hide()
        self.close_tooltip(until_moved=True)
        self.overlay.open = True

    def close_overlay(self) -> None:
        self.overlay.hide()

    # ---- toasts

    def say(self, text: str, level: str, seconds: float, action: Action | None = None) -> None:
        if self.overlay.open:                   # it lies over the messages
            self._waiting.append((text, level, seconds, action))
            return
        others = [m for m in self.messages if m.text != text]
        self.messages = [*others, Toast(text, level, (self._time or 0.0) + seconds, action)][-self.most:]
        self._show_messages()

    def place_toasts(self, middle: float, bottom: float) -> None:
        if (middle, bottom) != self.toast_place:
            self.toast_place = middle, bottom
            if self.toasts.open:
                self._show_messages()

    def toast_at(self, x: float, y: float) -> int | None:
        """Which of the messages is under the cursor."""
        if self.toasts.open and not self.modal:
            for i, panel in enumerate(reversed(self.toasts.panels)):
                if panel.contains(x, y):
                    return i
        return None

    def toast_with_button(self, x: float, y: float) -> Panel | None:
        """The message whose button is under the cursor."""
        message = self.toast_at(x, y)
        panel = None if message is None else self.toasts.panels[-1 - message]
        return panel if panel and (button := panel.get("answer")) and button.hit(*panel.to_content(x, y)) else None

    def withdraw(self, text: str) -> None:
        self._waiting = [message for message in self._waiting if message[0] != text]
        for i, message in enumerate(self.messages):
            if message.text == text:
                self.dismiss(i)
                return

    def dismiss(self, message: int) -> None:
        del self.messages[message]
        self._show_messages()

    def _answer(self, toast: Toast) -> None:
        """Its button has been pressed."""
        self.withdraw(toast.text)
        toast.action.run()

    def _show_messages(self) -> None:
        if self.messages:
            before = self.toasts.panels
            panels = popovers.toast_panels(self.messages, *self.toast_place, self.scale, {p.name: p for p in before},
                                           self._answer)
            if not self.toasts.open or panels != before or any(p.stale for p in panels):
                self.toasts.show(panels, self.scale)
        else:
            self.toasts.hide()

    # ---- tooltip

    def tag(self, text: str, x: float, y: float) -> None:
        """A few words centred at a place of the screen instead of a tooltip, for this frame: call it in every one."""
        self._tagged = True
        if self._tag != (text, x, y):
            self._tag = text, x, y
            self.tooltip.show([popovers.tag_panel(text, x, y, self.window, self.scale)], self.scale)

    def point(self, widget: Widget | None, time: float) -> None:
        """The widget under the cursor, in every frame without a button down."""
        pointed = widget, getattr(widget, "part", -1)
        if pointed != self._pointed:
            self.close_tooltip()
            self._pointed, self._since, self._used = pointed, time, False

    def close_tooltip(self, until_moved: bool = False) -> None:
        """until_moved: and none for this widget before the cursor has been elsewhere."""
        self._used = self._used or until_moved
        if self.tooltip.open:
            self.tooltip.hide()
            self._closed = self._time

    def _maybe_tooltip(self) -> None:
        widget, _ = self._pointed
        if self.tooltip.open or self._used or widget is None or widget.panel is None:
            return
        again = self._since - self._closed < Motion.TOOLTIP_MEMORY
        if self._time - self._since >= (Motion.TOOLTIP_AGAIN if again else Motion.TOOLTIP_DELAY):
            self._used = True
            if tip := widget.tip():
                panel = widget.panel.rect
                self.tooltip.show([popovers.tooltip_panel(tip, widget.on_screen(), panel, self.window, self.scale)],
                                  self.scale)
