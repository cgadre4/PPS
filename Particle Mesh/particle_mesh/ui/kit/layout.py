"""Rectangles in logical pixels, and the two helpers that hand them out one after the other."""
from typing import NamedTuple


class Rect(NamedTuple):
    x: float
    y: float
    w: float
    h: float

    @property
    def right(self) -> float:
        return self.x + self.w

    @property
    def bottom(self) -> float:
        return self.y + self.h

    @property
    def centre(self) -> tuple[float, float]:
        return self.x + self.w / 2, self.y + self.h / 2

    def contains(self, x: float, y: float) -> bool:
        return self.x <= x < self.x + self.w and self.y <= y < self.y + self.h

    def overlaps(self, other: "Rect") -> bool:
        return self.x < other.right and other.x < self.right and self.y < other.bottom and other.y < self.bottom

    def moved(self, dx: float, dy: float) -> "Rect":
        return Rect(self.x + dx, self.y + dy, self.w, self.h)

    def inset(self, dx: float, dy: float | None = None) -> "Rect":
        """Smaller by dx on the left and right and by dy (default: dx) at the top and bottom. Negative: larger."""
        dy = dx if dy is None else dy
        return Rect(self.x + dx, self.y + dy, self.w - 2 * dx, self.h - 2 * dy)

    def split_left(self, w: float, gap: float = 0) -> tuple["Rect", "Rect"]:
        """(the left w pixels, what remains after the gap). The other three work the same from their side."""
        return Rect(self.x, self.y, w, self.h), Rect(self.x + w + gap, self.y, self.w - w - gap, self.h)

    def split_right(self, w: float, gap: float = 0) -> tuple["Rect", "Rect"]:
        return Rect(self.right - w, self.y, w, self.h), Rect(self.x, self.y, self.w - w - gap, self.h)

    def split_top(self, h: float, gap: float = 0) -> tuple["Rect", "Rect"]:
        return Rect(self.x, self.y, self.w, h), Rect(self.x, self.y + h + gap, self.w, self.h - h - gap)

    def split_bottom(self, h: float, gap: float = 0) -> tuple["Rect", "Rect"]:
        return Rect(self.x, self.bottom - h, self.w, h), Rect(self.x, self.y, self.w, self.h - h - gap)

    def fitted(self, room: "Rect") -> "Rect":
        """Moved as little as needed to lie inside `room`; at its top left corner if it is larger than that."""
        return Rect(max(room.x, min(self.x, room.right - self.w)), max(room.y, min(self.y, room.bottom - self.h)),
                    self.w, self.h)


class Column:
    """Hands out rectangles from the top of `rect` down, `gap` apart."""

    def __init__(self, rect: Rect, gap: float = 0):
        self.rect, self.gap = rect, gap
        self.y = rect.y

    def take(self, h: float, gap: float | None = None) -> Rect:
        """The next h pixels. gap: the space after them, if not the usual one."""
        taken = Rect(self.rect.x, self.y, self.rect.w, h)
        self.y += h + (self.gap if gap is None else gap)
        return taken

    def skip(self, h: float) -> None:
        self.y += h


class Row:
    """Hands out rectangles from the left of `rect` to the right, `gap` apart."""

    def __init__(self, rect: Rect, gap: float = 0):
        self.rect, self.gap = rect, gap
        self.x = rect.x

    def take(self, w: float, h: float | None = None, gap: float | None = None) -> Rect:
        """The next w pixels, h high (default: all of it) and centred. gap: the space after them, if not the usual."""
        h = self.rect.h if h is None else h
        taken = Rect(self.x, self.rect.y + (self.rect.h - h) / 2, w, h)
        self.x += w + (self.gap if gap is None else gap)
        return taken

    def skip(self, w: float) -> None:
        self.x += w

    def rest(self, h: float | None = None) -> Rect:
        """What is left on the right."""
        h = self.rect.h if h is None else h
        return Rect(self.x, self.rect.y + (self.rect.h - h) / 2, self.rect.right - self.x, h)
