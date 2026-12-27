"""The four layers above the cards and when they come and go: a menu, a tooltip, all toasts, an overlay."""
from collections.abc import Sequence

from particle_mesh.ui.kit import popovers
from particle_mesh.ui.kit.events import Dirty
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import DIVIDER, Action
from particle_mesh.ui.kit.popovers import Layer, MenuRow, Toast
from particle_mesh.ui.kit.tokens import Motion
from particle_mesh.ui.kit.widgets.base import Widget

_NEVER = float("-inf")


class Floating:
    def __init__(self, width: int, height: int, scale: float):
        """width, height: of the window in pixels."""
        self.scale = scale
        self.window = Rect(0, 0, width / scale, height / scale)
        self.toasts, self.menu, self.tooltip = (Layer(name, width, height) for name in ("toasts", "menu", "tooltip"))
        self.overlay = Layer("overlay", width, height, fades=False)     # too large to fade on the CPU
        self.layers = self.toasts, self.menu, self.tooltip, self.overlay        # from the lowest to the topmost
        self.toast_place = self.window.w / 2, self.window.h - 96.0       # (middle, lower edge) of the newest message
        self.messages: list[Toast] = []
        self._time: float | None = None                             # of the last refresh
        self._pointed: tuple[Widget | None, int] = (None, -1)       # what a tooltip would be about, which part of it
        self._since = self._closed = _NEVER                         # when that began, when the last tooltip went
        self._used = False                                          # no tooltip until the cursor is over something else

    @property
    def modal(self) -> Layer | None:
        """The layer that has the mouse and the keys for itself."""
        return self.overlay if self.overlay.open else self.menu if self.menu.open else None

    def refresh(self, time: float, busy: bool) -> None:
        """Once per frame. busy: a mouse button is down."""
        if self._time is None:                  # messages from before the first frame count from now
            self.messages = [m._replace(until=m.until + time) for m in self.messages]
        self._time = time
        if not busy:
            self._maybe_tooltip()
        if any(message.until <= time for message in self.messages):
            self.messages = [m for m in self.messages if m.until > time]
            self._show_messages()
        for layer in self.layers:
            layer.refresh(time)

    def take(self) -> list[Dirty]:
        return [dirty for layer in self.layers for dirty in layer.take()]

    # ---- menu and overlay

    def open_menu(self, anchor: Rect, actions: Sequence[Action]) -> None:
        if all(action is DIVIDER for action in actions):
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

    def open_overlay(self, groups: Sequence[tuple[str, Sequence[Action]]]) -> None:
        if not groups:
            return
        self.menu.hide()
        self.close_tooltip(until_moved=True)
        self.overlay.show([popovers.overlay_panel(groups, self.window)], self.scale)

    # ---- toasts

    def say(self, text: str, level: str, seconds: float) -> None:
        others = [m for m in self.messages if m.text != text]
        self.messages = [*others[1 - popovers.TOASTS:], Toast(text, level, (self._time or 0.0) + seconds)]
        self._show_messages()

    def toast_at(self, x: float, y: float) -> int | None:
        """Which of the messages is under the cursor."""
        if self.toasts.open and not self.modal:
            for i, panel in enumerate(reversed(self.toasts.panels)):
                if panel.contains(x, y):
                    return i
        return None

    def dismiss(self, message: int) -> None:
        del self.messages[message]
        self._show_messages()

    def _show_messages(self) -> None:
        if self.messages:
            self.toasts.show(popovers.toast_panels(self.messages, *self.toast_place, self.scale), self.scale)
        else:
            self.toasts.hide()

    # ---- tooltip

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
