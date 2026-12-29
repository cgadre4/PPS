"""Widgets that only show something. What they show comes as a value or as a function that is asked in every frame."""
from collections.abc import Callable, Hashable, Sequence

import numpy as np

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Tip
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.widgets.base import Ctx, Live, Widget, current, keycap_width, shortcut_keys


class Divider(Widget):
    """A hairline: give it a width or a height of 1."""

    def draw(self, c: Ctx) -> None:
        c.fill(self.rect, T.HAIRLINE)


class Glyph(Widget):
    """An icon that does nothing."""

    def __init__(self, key: str, rect: Rect, icon: Live[str], color: T.Color = T.TEXT, tip: Tip | None = None):
        super().__init__(key, rect, tip)
        self.icon, self.color = icon, color

    def state(self) -> Hashable:
        return current(self.icon)

    def draw(self, c: Ctx) -> None:
        c.icon(*self.rect.centre, current(self.icon), self.rect.w, self.color)


class Keycaps(Widget):
    """The keys of a shortcut, right-aligned. "Ctrl+Z, U" is two ways to the same thing."""
    GAP, OR = 4, 14                 # between keys, between two ways

    def __init__(self, key: str, rect: Rect, shortcut: str):
        super().__init__(key, rect)
        self.ways = [shortcut_keys(way) for way in shortcut.split(", ")]

    @classmethod
    def width(cls, shortcut: str) -> float:
        ways = [shortcut_keys(way) for way in shortcut.split(", ")]
        return sum(sum(map(keycap_width, keys)) + cls.GAP * (len(keys) - 1) for keys in ways) + cls.OR * (len(ways) - 1)

    def draw(self, c: Ctx) -> None:
        x, cy = self.rect.right, self.rect.y + self.rect.h / 2
        for i, keys in enumerate(reversed(self.ways)):
            if i:
                c.text(x + self.GAP - self.OR / 2, cy, "/", "caption", T.TEXT_3, "c")
                x += self.GAP - self.OR
            for key in reversed(keys):
                x -= c.keycap(x, cy, key, "r") + self.GAP


class ColorBar(Widget):
    """The colour ramp of the picture with numbers under it."""

    def __init__(self, key: str, rect: Rect, ramp: Live[np.ndarray], title: Live[str],
                 ticks: Live[Sequence[tuple[float, str]]], unit: Live[str] = "", tip: Tip | None = None):
        """ramp: (n, 3) uint8. ticks: (position 0..1, text). unit: at the right end of the title's line."""
        super().__init__(key, rect, tip)
        self.ramp, self.title, self.ticks, self.unit = ramp, title, ticks, unit

    def state(self) -> Hashable:
        return current(self.ramp).tobytes(), current(self.title), current(self.unit), tuple(current(self.ticks))

    def look(self) -> Hashable:
        return self.state()             # nothing else changes it

    def draw(self, c: Ctx) -> None:
        x, y, w, h = self.rect
        unit = current(self.unit)
        n = c.text(x + w, y + 7, unit, "caption", T.TEXT_3, "r") + 8 if unit else 0
        c.text(x, y + 7, current(self.title), "caption", T.TEXT_2, room=w - n)
        c.gradient(Rect(x, y + h / 2 - 4, w, 8), current(self.ramp), 4)
        for at, text in current(self.ticks):
            c.text(x + at * w, y + h - 6, text, "caption", T.TEXT_3, "l" if at <= 0 else "r" if at >= 1 else "c")


class Figure(Widget):
    """A number that matters, and right after it what it is a number of."""

    def __init__(self, key: str, rect: Rect, number: Live[str], rest: Live[str], tip: Tip | None = None):
        super().__init__(key, rect, tip)
        self.number, self.rest = number, rest

    def state(self) -> Hashable:
        return current(self.number), current(self.rest)

    def draw(self, c: Ctx) -> None:
        x, y, w, h = self.rect
        n = c.text(x, y + h / 2, current(self.number), "title", T.TEXT, room=w) + 7
        c.text(x + n, y + h / 2 + .5, current(self.rest), "label", T.TEXT_2, room=w - n)


class Meter(Widget):
    """How full something is, 0 to 1. Amber above `warn`."""

    def __init__(self, key: str, rect: Rect, fraction: Live[float], *, warn: float = .9, tip: Tip | None = None):
        super().__init__(key, rect, tip)
        self.fraction, self.warn = fraction, warn

    def state(self) -> Hashable:
        return round(current(self.fraction), 3)

    def draw(self, c: Ctx) -> None:
        x, y, w, h = self.rect
        fraction = min(max(current(self.fraction), 0.0), 1.0)
        c.fill(self.rect, T.TRACK, h / 2)
        if fraction > 0:
            c.fill(Rect(x, y, max(h, w * fraction), h), T.WARN if fraction > self.warn else T.ACCENT, h / 2)


class Sparkline(Widget):
    """A curve of the last values, such as frame times, over a fixed range."""

    def __init__(self, key: str, rect: Rect, values: Callable[[], Sequence[float]], low: float, high: float,
                 *, color: T.Color = T.OK, tip: Tip | None = None):
        super().__init__(key, rect, tip)
        self.values, self.low, self.high, self.color = values, low, high, color

    def state(self) -> Hashable:
        return tuple(self.values())

    def draw(self, c: Ctx) -> None:
        values = np.asarray(self.values(), np.float32)
        if len(values) > 1:
            heights = np.clip((values - self.low) / (self.high - self.low), 0, 1)
            c.graph(self.rect, heights, self.color, 1.5, .16)
