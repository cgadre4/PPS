"""
Draws anti-aliased shapes, text and icons into a premultiplied RGBA8 NumPy image. Coordinates are device pixels, y down.

Every shape is a uint8 coverage mask blended in one colour. The masks are cached; a rounded rectangle and its shadow are
computed once at the smallest size and stretched in the middle, so large cards cost no more than small ones.
"""
import contextlib
import functools
import math
from collections.abc import Iterator, Sequence

import numpy as np

from particle_mesh.ui.kit import fonts, icons
from particle_mesh.ui.kit.tokens import SHADOW_ALPHA, Color

Box = tuple[int, int, int, int]             # x0, y0, x1, y1 in device pixels; x1 and y1 are outside


def intersect(a: Box, b: Box) -> Box | None:
    """What two boxes have in common, or None."""
    x0, y0, x1, y1 = max(a[0], b[0]), max(a[1], b[1]), min(a[2], b[2]), min(a[3], b[3])
    return (x0, y0, x1, y1) if x0 < x1 and y0 < y1 else None


@functools.lru_cache(256)
def premultiplied(color: Color) -> np.ndarray:
    r, g, b, a = color
    return np.array([round(r * a), round(g * a), round(b * a), round(255 * a)], np.uint16)


@functools.lru_cache(256)
def color_table(color: Color) -> tuple[np.ndarray, np.ndarray]:
    """For every coverage 0-255: (the premultiplied colour, its four bytes packed in a uint32; 255 minus its alpha)."""
    ink = ((np.arange(256, dtype=np.uint16)[:, None] * premultiplied(color) + 127) // 255).astype(np.uint8)
    return ink.view(np.uint32)[:, 0], 255 - ink[:, 3].astype(np.uint32)


# Two of the four bytes of a packed pixel, each with 8 free bits above it
_PAIR, _HALF, _ONE, _BYTE = np.uint32(0x00ff00ff), np.uint32(0x007f007f), np.uint32(0x00010001), np.uint32(8)
_CHUNK = 16384              # pixels blended at a time, so that the scratch arrays stay in the cache


def _faded(pair: np.ndarray, keep: np.ndarray) -> np.ndarray:
    """pair * keep / 255, rounded, for both bytes at once: with n = pair * keep + 127, n // 255 is
    (n + 1 + (n >> 8)) >> 8 for all n < 65535. Overwrites `pair`."""
    pair *= keep
    pair += _HALF
    high = pair >> _BYTE
    high &= _PAIR
    pair += high
    pair += _ONE
    pair >>= _BYTE
    pair &= _PAIR
    return pair


def _round_box_distance(w: int, h: int, r: float, margin: int = 0, drop: float = 0) -> np.ndarray:
    """Signed distance of the pixel centres to a w x h rounded rectangle, on an image with a margin around it. drop: how
    far the rectangle is moved down."""
    x = np.abs(np.arange(w + 2 * margin, dtype=np.float32) + .5 - margin - w / 2) - (w / 2 - r)
    y = np.abs(np.arange(h + 2 * margin, dtype=np.float32) + .5 - margin - drop - h / 2) - (h / 2 - r)
    x, y = x[None], y[:, None]
    outside = np.sqrt(np.maximum(x, 0) ** 2 + np.maximum(y, 0) ** 2)
    return outside + np.minimum(np.maximum(x, y), 0) - r


def _stretched(small: np.ndarray, w: int, h: int) -> np.ndarray:
    """The mask with its middle row and column repeated until it is h x w."""
    def index(have: int, want: int) -> np.ndarray:
        middle = have // 2
        i = np.arange(want)
        return np.where(i < middle, i, np.where(i < want - (have - middle), middle, i - (want - have)))
    return small[index(small.shape[0], h)][:, index(small.shape[1], w)]


@functools.lru_cache(512)
def round_rect_mask(w: int, h: int, r: float, stroke: float = 0.0) -> np.ndarray:
    """Coverage of a w x h rounded rectangle, or of an outline `stroke` wide along the inside of its edge."""
    r = min(r, w / 2, h / 2)
    small = 2 * math.ceil(r + stroke + 2) + 1
    if w > small or h > small:
        return _stretched(round_rect_mask(min(w, small), min(h, small), r, stroke), w, h)
    distance = _round_box_distance(w, h, r)
    coverage = np.clip(.5 - distance, 0, 1)
    if stroke:
        coverage = coverage - np.clip(.5 - (distance + stroke), 0, 1)
    return (coverage * 255 + .5).astype(np.uint8)


@functools.lru_cache(32)
def shadow_mask(w: int, h: int, r: float, margin: int) -> np.ndarray:
    """The soft shadow around a w x h card, on an image `margin` larger on every side. Nothing under the card itself: it
    is translucent."""
    small = 2 * math.ceil(r + margin + 2) + 1
    if w > small or h > small:
        return _stretched(shadow_mask(min(w, small), min(h, small), r, margin), w + 2 * margin, h + 2 * margin)
    distance = _round_box_distance(w, h, r, margin, drop=margin * .18)
    falloff = np.clip(1 - np.maximum(distance, 0) / (margin * .8), 0, 1)
    shadow = falloff * falloff * SHADOW_ALPHA * 255
    shadow[margin:margin + h, margin:margin + w] *= 1 - round_rect_mask(w, h, r) / 255
    return (shadow + .5).astype(np.uint8)


@functools.lru_cache(512)
def _disk_mask(r: float, fx: float, fy: float) -> np.ndarray:
    n = int(2 * r + 4)
    x, y = np.arange(n) - 1 + .5 - r - fx, np.arange(n) - 1 + .5 - r - fy
    distance = np.sqrt(x[None] ** 2 + y[:, None] ** 2)
    return (np.clip(r + .5 - distance, 0, 1) * 255 + .5).astype(np.uint8)


class Painter:
    def __init__(self, surface: np.ndarray, clip: Box | None = None):
        """surface: (h, w, 4) uint8, premultiplied. Nothing is drawn outside `clip`."""
        self.surface = surface
        self._packed = surface.view(np.uint32)[..., 0]
        self.clip = (0, 0, surface.shape[1], surface.shape[0])
        if clip:
            self.clip = intersect(self.clip, clip) or (0, 0, 0, 0)

    @contextlib.contextmanager
    def clipped(self, box: Box) -> Iterator[None]:
        """Inside the `with` block, nothing is drawn outside `box` either. Can be nested."""
        before = self.clip
        self.clip = intersect(before, box) or (0, 0, 0, 0)
        try:
            yield
        finally:
            self.clip = before

    def _visible(self, x: int, y: int, w: int, h: int) -> Box | None:
        return intersect(self.clip, (x, y, x + w, y + h))

    def mask(self, x: int, y: int, coverage: np.ndarray, color: Color) -> None:
        """Lays `color` over the picture through a uint8 mask whose top left pixel is (x, y)."""
        box = self._visible(x, y, coverage.shape[1], coverage.shape[0])
        if box is None:
            return
        x0, y0, x1, y1 = box
        inks, keeps = color_table(color)
        rows = max(1, _CHUNK // (x1 - x0))
        for top in range(y0, y1, rows):
            bottom = min(top + rows, y1)
            part = coverage[top - y:bottom - y, x0 - x:x1 - x]
            below, keep = self._packed[top:bottom, x0:x1], keeps.take(part)
            out = _faded((below >> _BYTE) & _PAIR, keep)
            out <<= _BYTE
            out |= _faded(below & _PAIR, keep)
            out += inks.take(part)
            below[...] = out

    def fill(self, x: int, y: int, w: int, h: int, color: Color, r: float = 0) -> None:
        if w > 0 and h > 0 and self._visible(x, y, w, h):
            self.mask(x, y, round_rect_mask(w, h, r), color)

    def card(self, x: int, y: int, w: int, h: int, color: Color, r: float) -> None:
        """fill() for a large one. Only its upper and lower ends are blended, the rest replaces what was there."""
        rows = math.ceil(r) + 1
        if h <= 2 * rows:
            return self.fill(x, y, w, h, color, r)
        coverage = round_rect_mask(w, h, r)
        self.mask(x, y, coverage[:rows], color)
        self.mask(x, y + h - rows, coverage[-rows:], color)
        if box := self._visible(x, y + rows, w, h - 2 * rows):
            self._packed[box[1]:box[3], box[0]:box[2]] = color_table(color)[0][255]

    def stroke(self, x: int, y: int, w: int, h: int, color: Color, r: float = 0, width: float = 1.0) -> None:
        """An outline along the inside of the edge. Only the pixels near the edge are touched."""
        if w <= 0 or h <= 0:
            return
        coverage = round_rect_mask(w, h, r, width)
        corner, side = math.ceil(max(r, width)) + 1, math.ceil(width) + 1
        if h <= 2 * corner or w <= 2 * side:
            return self.mask(x, y, coverage, color)
        self.mask(x, y, coverage[:corner], color)
        self.mask(x, y + h - corner, coverage[-corner:], color)
        self.mask(x, y + corner, coverage[corner:-corner, :side], color)
        self.mask(x + w - side, y + corner, coverage[corner:-corner, -side:], color)

    def upper_edge(self, x: int, y: int, w: int, h: int, color: Color, r: float, width: float) -> None:
        """Light that falls on the upper edge of a card: its outline, fading out where the corners turn down."""
        rows = min(math.ceil(max(r, width)) + 1, h)
        fade = (1 - np.arange(rows, dtype=np.float32) / rows)[:, None]
        self.mask(x, y, (round_rect_mask(w, h, r, width)[:rows] * fade).astype(np.uint8), color)

    def circle(self, cx: float, cy: float, r: float, color: Color) -> None:
        """A disk placed to an eighth of a pixel: a knob must glide, not hop."""
        x, y = round((cx - r) * 8), round((cy - r) * 8)
        self.mask(x // 8 - 1, y // 8 - 1, _disk_mask(r, x % 8 / 8, y % 8 / 8), color)

    def gradient(self, x: int, y: int, w: int, h: int, ramp: np.ndarray, r: float) -> None:
        """A colour ramp, (n, 3) uint8, from left to right in a rounded rectangle."""
        box = self._visible(x, y, w, h)
        if box is None:
            return
        x0, y0, x1, y1 = box
        columns = np.rint(np.linspace(0, len(ramp) - 1, w)[x0 - x:x1 - x]).astype(int)
        ink = np.full((1, x1 - x0, 4), 255, np.uint16)
        ink[0, :, :3] = ramp[columns]
        part = round_rect_mask(w, h, r)[y0 - y:y1 - y, x0 - x:x1 - x].astype(np.uint16)[..., None]
        below = self.surface[y0:y1, x0:x1]
        below[...] = (ink * part + below * (255 - part) + 127) // 255

    def picture(self, x: int, y: int, pixels: np.ndarray, r: float) -> None:
        """An image, (h, w, 3) uint8, in a rounded rectangle."""
        h, w = pixels.shape[:2]
        if box := self._visible(x, y, w, h):
            x0, y0, x1, y1 = box
            rows, columns = slice(y0 - y, y1 - y), slice(x0 - x, x1 - x)
            part = round_rect_mask(w, h, r)[rows, columns].astype(np.uint16)[..., None]
            ink = np.dstack((pixels[rows, columns], np.full((y1 - y0, x1 - x0), 255, np.uint8)))
            below = self.surface[y0:y1, x0:x1]
            below[...] = (ink * part + below * (255 - part) + 127) // 255

    def polyline(self, points: Sequence[tuple[float, float]], color: Color, width: float) -> None:
        """A line through the points: every pixel's distance to the segments."""
        p = np.asarray(points, np.float32)
        low = np.floor(p.min(0) - width - 1).astype(int)
        high = np.ceil(p.max(0) + width + 1).astype(int)
        gx, gy = np.meshgrid(np.arange(low[0], high[0]) + .5, np.arange(low[1], high[1]) + .5)
        nearest = np.full(gx.shape, 1e9, np.float32)
        for a, b in zip(p[:-1], p[1:], strict=True):
            v = b - a
            t = np.clip(((gx - a[0]) * v[0] + (gy - a[1]) * v[1]) / max(float(v @ v), 1e-9), 0, 1)
            nearest = np.minimum(nearest, np.hypot(gx - a[0] - t * v[0], gy - a[1] - t * v[1]))
        coverage = np.clip(width / 2 + .5 - nearest, 0, 1) * 255
        self.mask(int(low[0]), int(low[1]), coverage.astype(np.uint8), color)

    def graph(self, x: int, y: int, w: int, h: int, heights: np.ndarray, color: Color, width: float,
              shade: float = 0.0) -> None:
        """A curve over the box: `heights`, evenly spaced from left to right, 0 at the bottom and 1 at the top. shade:
        opacity of the area under it. Much cheaper than a polyline: one distance per column."""
        inset = width / 2 + 1
        at = np.linspace(0, len(heights) - 1, w)
        line = y + inset + (1 - np.interp(at, np.arange(len(heights)), heights)) * (h - 2 * inset)
        slope = np.gradient(line) if w > 1 else np.zeros(w)
        below = np.arange(y, y + h)[:, None] + .5 - line                 # rows below the curve, negative above it
        coverage = np.clip(width / 2 * np.sqrt(1 + slope * slope) + .5 - np.abs(below), 0, 1)
        if shade:
            coverage = np.maximum(coverage, np.clip(below + .5, 0, 1) * shade * np.linspace(1, .3, h)[:, None])
        self.mask(x, y, (coverage * 255).astype(np.uint8), color)

    def text(self, x: float, cy: float, text: str, font: tuple[str, int], color: Color, align: str = "l") -> float:
        """Text whose capitals are centred on cy. font: (weight, size). align: l, c or r. Returns its width."""
        coverage, width, (dx, dy) = fonts.text_mask(text, *font)
        if coverage.size:
            x = x - width if align == "r" else x - width / 2 if align == "c" else x
            self.mask(round(x) + dx, round(cy + fonts.cap_height(*font) / 2) + dy, coverage, color)
        return width

    def icon(self, cx: float, cy: float, name: str, px: float, color: Color, stroke: float = icons.STROKE) -> None:
        """An icon of the given size, centred on (cx, cy)."""
        n = round(px)
        self.mask(round(cx - n / 2), round(cy - n / 2), icons.icon_mask(name, n, stroke), color)
