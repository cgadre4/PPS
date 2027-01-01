"""
The widget contract, and Ctx, through which widgets draw in logical pixels.

A widget is retained: it has a place in its panel, paints itself when asked, and turns presses and keys into changes of
its Value or runs its Action. It keeps no copy of what it shows. The panel compares look() with what it painted last and
repaints only what differs, so changes from outside show up by themselves.
"""
from __future__ import annotations

from collections.abc import Callable, Hashable, Sequence
from typing import TYPE_CHECKING, TypeVar

import numpy as np

from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import KeyPress, Tip, Touch
from particle_mesh.ui.kit.icons import STROKE
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.painter import Painter
from particle_mesh.ui.kit.tokens import Color

if TYPE_CHECKING:
    from particle_mesh.ui.kit.panel import Panel

V = TypeVar("V")
Live = V | Callable[[], V]              # something to show, or a function that is asked for it in every frame


def current(source: Live[V]) -> V:
    return source() if callable(source) else source


class Ctx:
    """A painter in the panel's logical pixels, plus the texts that did not fit."""

    def __init__(self, painter: Painter, scale: float, ox: int, oy: int):
        """scale: device pixels per logical pixel. (ox, oy): where the panel's origin is in the painter's image."""
        self.p, self.k, self.ox, self.oy = painter, scale, ox, oy
        self.cut: list[str] = []

    def x(self, v: float) -> float:
        return self.ox + v * self.k

    def y(self, v: float) -> float:
        return self.oy + v * self.k

    def _box(self, r: Rect) -> tuple[int, int, int, int]:
        x0, y0 = round(self.x(r.x)), round(self.y(r.y))
        return x0, y0, round(self.x(r.x + r.w)) - x0, round(self.y(r.y + r.h)) - y0

    def fill(self, r: Rect, color: Color, radius: float = 0) -> None:
        self.p.fill(*self._box(r), color, radius * self.k)

    def stroke(self, r: Rect, color: Color, radius: float = 0, width: float = 1.0) -> None:
        self.p.stroke(*self._box(r), color, radius * self.k, max(1.0, width * self.k * .75))

    def circle(self, x: float, y: float, r: float, color: Color) -> None:
        self.p.circle(self.x(x), self.y(y), r * self.k, color)

    def gradient(self, r: Rect, ramp: np.ndarray, radius: float = 0) -> None:
        self.p.gradient(*self._box(r), ramp, radius * self.k)

    def picture(self, r: Rect, made: Callable[[int, int], np.ndarray], radius: float = 0) -> None:
        """made: gives the (h, w, 3) uint8 image for a width and a height in device pixels."""
        x, y, w, h = self._box(r)
        self.p.picture(x, y, made(w, h), radius * self.k)

    def line(self, points: Sequence[tuple[float, float]], color: Color, width: float) -> None:
        self.p.polyline([(self.x(x), self.y(y)) for x, y in points], color, width * self.k)

    def graph(self, r: Rect, heights: np.ndarray, color: Color, width: float, shade: float = 0.0) -> None:
        self.p.graph(*self._box(r), heights, color, width * self.k, shade)

    def icon(self, x: float, y: float, name: str, size: float, color: Color, stroke: float = STROKE) -> None:
        self.p.icon(self.x(x), self.y(y), name, size * self.k, color, stroke)

    def width(self, text: str, role: str) -> float:
        """How wide the text will be drawn, in logical pixels."""
        return fonts.text_mask(text, *fonts.pixels(role, self.k))[1] / self.k

    def text(self, x: float, cy: float, text: str, role: str, color: Color, align: str = "l",
             room: float | None = None) -> float:
        """Text centred on the line cy. What does not fit into `room` is cut with "...", and the tooltip then shows it
        all. Returns the width."""
        font = fonts.pixels(role, self.k)
        if room is not None:
            shown = fonts.fit(text, *font, room * self.k + 1)
            if shown != text:
                self.cut.append(text)
                text = shown
        return self.p.text(self.x(x), self.y(cy), text, font, color, align) / self.k

    def keycap(self, x: float, cy: float, key: str, align: str = "l") -> float:
        """A key as it looks on the keyboard. Returns its width."""
        w = keycap_width(key)
        x = x - w if align == "r" else x
        box = Rect(x, cy - 9, w, 18)
        self.fill(box, T.FILL_2, 5)
        self.stroke(box, T.HAIRLINE, 5)
        self.text(x + w / 2, cy, key, "caption", T.TEXT_2, "c")
        return w


def keycap_width(key: str) -> float:
    return max(18.0, round(fonts.text_width(key, "caption")) + 11)


def shortcut_keys(shortcut: str) -> list[str]:
    """ "Ctrl+Shift+Z" -> its keys. A plus at the end is the key itself."""
    keys = shortcut.removesuffix("+").split("+") if shortcut else []
    return [k.strip() for k in keys if k] + ["+"] * shortcut.endswith("+")


class Glide:
    """A part of a widget that moves to its new place instead of jumping there: a few numbers, such as a position."""

    def __init__(self):
        self.at: tuple[float, ...] = ()         # where it is now. Empty: nowhere
        self._begin = self._target = self.at
        self._passed = 0.0

    def follow(self, target: tuple[float, ...], seconds: float | None) -> bool:
        """Goes on towards the target for so many seconds; None: is there at once. Whether it is still under way."""
        if target != self._target:
            self._begin, self._target, self._passed = self.at, target, 0.0
        if seconds is None or len(self._begin) != len(target) or self.at == target:
            self.at = target
            return False
        self._passed += seconds
        left = max(0.0, 1.0 - self._passed / T.Motion.FADE) ** 2
        self.at = tuple(b + (a - b) * left for a, b in zip(self._begin, target, strict=True)) if left else target
        return left > 0.0


class Widget:
    interactive = False         # reacts to the mouse and the keyboard
    holds = False               # looks pressed until the button is up, wherever the cursor goes
    wants_keys = False          # after press(): the keyboard is for this widget now

    def __init__(self, key: str, rect: Rect, tip: Tip | None = None, enabled: Callable[[], bool] | None = None):
        """key: unique in its panel, such as "force.gravity". rect: its place in the panel."""
        self.key, self.rect = key, rect
        self.panel: Panel | None = None         # set by the panel
        self.hover = self.pressed = self.focused = False
        self.cut: list[str] = []                # the texts that did not fit when it was painted
        self.shown: Hashable = None             # look() when it was painted
        self.shown_rest: Hashable = None        # rest() then
        self._tip, self._enabled = tip, enabled

    def enabled(self) -> bool:
        return self._enabled is None or self._enabled()

    def state(self) -> Hashable:
        """What it shows, apart from the flags in look(). Called in every frame: keep it cheap."""
        return None

    def look(self) -> Hashable:
        """Everything its appearance depends on."""
        return self.hover, self.pressed, self.focused, self.enabled(), self.state()

    @property
    def chosen(self) -> bool:
        """Whether it stands for what is there now, among others of its kind: the arrow keys begin there."""
        return False

    def rest(self) -> Hashable:
        """The same without what depends on where the pointer is. If only that has changed, the change is a fade."""
        return self.pressed, self.focused, self.enabled(), self.state()

    def changed(self) -> list[Rect]:
        """The parts that look different from what was painted last (`shown`)."""
        return [self.rect]

    def hit(self, x: float, y: float) -> bool:
        return self.rect.contains(x, y)

    def centre(self) -> tuple[float, float]:
        """The middle of the widget in screen pixels: where a test presses."""
        return self.panel.to_screen(*self.rect.centre)

    def on_screen(self) -> Rect:
        """Its rectangle in logical pixels of the screen."""
        return self.rect.moved(self.panel.rect.x, self.panel.rect.y - self.panel.scroll)

    def tip(self) -> Tip | None:
        """The tooltip for the part under the cursor. None: nothing to say that the widget does not show already."""
        if self._tip and (self._tip.help or self._tip.shortcut):
            return self._tip
        return Tip(self.cut[0]) if self.cut else self._tip

    def focus_shape(self) -> tuple[Rect, float]:
        """The outline of the focus ring and its radius."""
        return self.rect.inset(-3), T.R_CTRL + 3

    def glide(self, seconds: float | None) -> bool:
        """Moves its parts on that take their time (Glide.follow). Whether one of them is still under way."""
        return False

    def draw(self, c: Ctx) -> None:
        """Paint it. At most tokens.REACH pixels outside the rectangle, or it is cut there."""

    def point(self, x: float, y: float) -> None:
        """The cursor is over it."""

    def press(self, touch: Touch) -> None:
        """The left button went down on it."""

    def drag(self, touch: Touch) -> None:
        """The cursor moved, or Shift changed, while the button that pressed it is still down."""

    def release(self, touch: Touch, inside: bool) -> None:
        """The button went up. inside: over this widget."""

    def key_down(self, press: KeyPress) -> bool:
        """A key while it has the focus. False: not used."""
        return False
