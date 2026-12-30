"""The icons, drawn from strokes on a 24-unit grid: no icon font, so they look the same on every machine."""
import functools
import math

import numpy as np
from PIL import Image, ImageDraw

Point = tuple[float, float]
Shape = tuple                               # ("line", points), ("fill", points) or ("dot", x, y, radius)
GRID = 24
STROKE = 1.7                                # line width in grid units
_SUPERSAMPLE = 6


def _polar(r: float, degrees: float, cx: float = 12, cy: float = 12) -> Point:
    return cx + r * math.cos(math.radians(degrees)), cy + r * math.sin(math.radians(degrees))


def _arc(cx: float, cy: float, r: float, start: float, end: float, n: int = 48) -> list[Point]:
    return [_polar(r, start + (end - start) * i / n, cx, cy) for i in range(n + 1)]


def _circle(cx: float, cy: float, r: float) -> Shape:
    return "line", _arc(cx, cy, r, 0, 365)


def _spiral(r0: float, r1: float, start: float, turns: float, n: int = 60) -> Shape:
    return "line", [_polar(r0 + (r1 - r0) * i / n, start + 360 * turns * i / n) for i in range(n + 1)]


def _ellipse(a: float, b: float, tilt: float, start: float = 0, end: float = 365, n: int = 72) -> Shape:
    """An arc of an ellipse around the middle, tilted by `tilt` degrees; start and end in degrees along it."""
    c, s = math.cos(math.radians(tilt)), math.sin(math.radians(tilt))
    points = []
    for i in range(n + 1):
        t = math.radians(start + (end - start) * i / n)
        x, y = a * math.cos(t), b * math.sin(t)
        points.append((12 + x * c - y * s, 12 + x * s + y * c))
    return "line", points


def _small_disk(cx: float, cy: float, tilt: float) -> Shape:
    """A disk seen from the side, for pictures with more than one."""
    return "line", [(cx + .55 * (x - 12), cy + .55 * (y - 12)) for x, y in _ellipse(10.4, 4.2, tilt)[1]]


def _box(x0: float, y0: float, x1: float, y1: float, r: float) -> Shape:
    """The outline of a rectangle with round corners."""
    corners = ((x1 - r, y0 + r, -90), (x1 - r, y1 - r, 0), (x0 + r, y1 - r, 90), (x0 + r, y0 + r, 180))
    points = [p for cx, cy, a in corners for p in _arc(cx, cy, r, a, a + 90, 8)]
    return "line", points + points[:2]


def _radial_arrows(inward: bool) -> list[Shape]:
    """Four arrows to a dot, or away from a middle that is empty."""
    shapes: list[Shape] = [("dot", 12, 12, 2.4)] if inward else []
    for a in (45, 135, 225, 315) if inward else (0, 90, 180, 270):
        near, far = _polar(5.2, a) if inward else _polar(4, a), _polar(10.6, a)
        tip, tail, back = (near, far, a) if inward else (far, near, a + 180)
        wings = [(tip[0] + 3.1 * math.cos(math.radians(back + d)), tip[1] + 3.1 * math.sin(math.radians(back + d)))
                 for d in (-45, 45)]
        shapes += [("line", [tail, tip]), ("line", [wings[0], tip, wings[1]])]
    return shapes


def _field_arrows() -> list[Shape]:
    shapes: list[Shape] = []
    for y, x in ((6.2, 4), (12, 7.5), (17.8, 4)):
        shapes += [("line", [(x, y), (x + 12.5, y)]),
                   ("line", [(x + 9.7, y - 2.7), (x + 12.5, y), (x + 9.7, y + 2.7)])]
    return shapes


def _undo(mirror: bool) -> list[Shape]:
    lines = [[(8.4, 4.4), (4.2, 8.6), (8.4, 12.8)],
             [(4.4, 8.6), (14.2, 8.6), *_arc(14.2, 13.7, 5.1, -90, 90), (9, 18.8)]]
    return [("line", [(GRID - x, y) if mirror else (x, y) for x, y in line]) for line in lines]


_LOGO_DOTS = ((1.1, 1.7, 1.1), (1.7, 3.7, 1.7), (1.1, 1.7, 1.1))

ICONS: dict[str, list[Shape]] = {
    # transport and editing
    "play": [("fill", [(7.8, 5.2), (18.8, 12), (7.8, 18.8)])],
    "pause": [("fill", [(7, 5.4), (9.8, 5.4), (9.8, 18.6), (7, 18.6)]),
              ("fill", [(14.2, 5.4), (17, 5.4), (17, 18.6), (14.2, 18.6)])],
    "step": [("fill", [(6.4, 6.4), (14.6, 12), (6.4, 17.6)]), ("line", [(18, 5.8), (18, 18.2)])],
    "restart": [("line", [*_arc(12, 12.4, 8, 5, 315), (20, 8.6)]), ("line", [(20, 3.9), (20, 8.6), (15.3, 8.6)])],
    "undo": _undo(False),
    "redo": _undo(True),
    "trash": [("line", [(4.5, 7), (19.5, 7)]), ("line", [(9, 7), (9.6, 4), (14.4, 4), (15, 7)]),
              ("line", [(6.5, 7), (7.4, 20), (16.6, 20), (17.5, 7)])],
    # window, files and general signs
    "more": [("dot", 5.6, 12, 1.7), ("dot", 12, 12, 1.7), ("dot", 18.4, 12, 1.7)],
    "gauge": [("line", _arc(12, 14, 8.6, 160, 380)), ("line", [(12, 14), (16.4, 8.6)]), ("dot", 12, 14, 1.7)],
    "chevron": [("line", [(7, 10), (12, 15), (17, 10)])],
    "chevron-right": [("line", [(10, 7), (15, 12), (10, 17)])],
    "plus": [("line", [(12, 5.5), (12, 18.5)]), ("line", [(5.5, 12), (18.5, 12)])],
    "minus": [("line", [(5.5, 12), (18.5, 12)])],
    "close": [("line", [(6.5, 6.5), (17.5, 17.5)]), ("line", [(17.5, 6.5), (6.5, 17.5)])],
    "check": [("line", [(5, 12.5), (10, 17.5), (19, 7)])],
    "minimise": [("line", [(6, 17.5), (18, 17.5)])],
    "quit": [("line", [(10, 4.5), (5, 4.5), (5, 19.5), (10, 19.5)]), ("line", [(10.5, 12), (20, 12)]),
             ("line", [(16.2, 8.2), (20, 12), (16.2, 15.8)])],
    "fit": [("line", [(4, 9), (4, 4), (9, 4)]), ("line", [(15, 4), (20, 4), (20, 9)]),
            ("line", [(20, 15), (20, 20), (15, 20)]), ("line", [(9, 20), (4, 20), (4, 15)]), ("dot", 12, 12, 2)],
    "panel": [_box(4, 5, 20, 19, 1.6), ("line", [(14.5, 5), (14.5, 19)])],
    "save": [("line", [(12, 4), (12, 14.5)]), ("line", [(7.8, 10.5), (12, 14.7), (16.2, 10.5)]),
             ("line", [(4.5, 15.5), (4.5, 19.5), (19.5, 19.5), (19.5, 15.5)])],
    "open": [("line", [(20.5, 9.8), (20.5, 7), (12, 7), (9.8, 4.6), (3.5, 4.6), (3.5, 19.2), (18, 19.2), (21.2, 11),
                       (7, 11), (3.8, 19)])],
    "image": [_box(3.8, 4.8, 20.2, 19.2, 1.8), ("dot", 8.6, 9.6, 1.6),
              ("line", [(4.4, 17.4), (9.6, 13), (12.4, 15.6), (15.8, 11.4), (19.8, 15.8)])],
    "camera": [("line", [(8, 7.8), (9.4, 5), (14.6, 5), (16, 7.8)]), _box(3.5, 7.8, 20.5, 19.2, 2),
               _circle(12, 13.3, 3.2)],
    "dice": [_box(4.5, 4.5, 19.5, 19.5, 3), ("dot", 8.7, 8.7, 1.35), ("dot", 15.3, 8.7, 1.35), ("dot", 12, 12, 1.35),
             ("dot", 8.7, 15.3, 1.35), ("dot", 15.3, 15.3, 1.35)],
    "eye": [("line", [(2.6 + 18.8 * i / 40, 12 - 6.2 * math.sin(math.pi * i / 40)) for i in range(41)]),
            ("line", [(2.6 + 18.8 * i / 40, 12 + 6.2 * math.sin(math.pi * i / 40)) for i in range(41)]),
            _circle(12, 12, 2.7)],
    "lock": [_box(5.5, 10.6, 18.5, 20, 1.8), ("line", [(8.2, 10.4), (8.2, 7.8), *_arc(12, 7.8, 3.8, 180, 360),
                                                      (15.8, 10.4)]), ("dot", 12, 15.2, 1.4)],
    "help": [_circle(12, 12, 8.8), ("line", [*_arc(12, 9.7, 2.5, -190, 50), (12, 12.7), (12, 13.5)]),
             ("dot", 12, 16.7, 1.2)],
    "info": [_circle(12, 12, 8.8), ("line", [(12, 11.4), (12, 16.4)]), ("dot", 12, 7.9, 1.2)],
    "warning": [("line", [(12, 4), (21, 19.4), (3, 19.4), (12, 4), (12.4, 4.7)]), ("line", [(12, 10), (12, 13.8)]),
                ("dot", 12, 16.6, 1.15)],
    "error": [_circle(12, 12, 8.8), ("line", [(9.2, 9.2), (14.8, 14.8)]), ("line", [(14.8, 9.2), (9.2, 14.8)])],
    # tools
    "disk": [_spiral(2, 9.6, 20, .6), _spiral(2, 9.6, 200, .6), ("dot", 12, 12, 2.3)],
    "spray": [("dot", 6.6, 8, 1.5), ("dot", 13, 5, 1.3), ("dot", 18, 9.6, 1.6), ("dot", 11.6, 11.6, 1.9),
              ("dot", 5.6, 15, 1.3), ("dot", 17, 16, 1.4), ("dot", 11, 18.8, 1.5)],
    "erase": [("line", [(8.6, 19.4), (3.9, 14.7), (13.5, 5.1), (19.9, 11.5), (12, 19.4), (8.6, 19.4), (6, 16.8)]),
              ("line", [(8.7, 9.9), (15.1, 16.3)]), ("line", [(12, 19.4), (20, 19.4)])],
    "hand": [("line", [(8.6, 14.3), *_arc(10, 6.4, 1.4, 180, 360, 12), (11.4, 11.4)]),
             ("line", [*_arc(12.8, 5, 1.4, 180, 360, 12), (14.2, 11.4)]),
             ("line", [*_arc(15.6, 6.4, 1.4, 180, 360, 12), (17, 11.8)]),
             ("line", [*_arc(18.4, 9.4, 1.4, 180, 360, 12), *_arc(14.2, 14.9, 5.6, 0, 90, 16), (12.2, 20.5),
                       (9.6, 19.2), (4.5, 14.9), (4.2, 13.4), (5.3, 12.3), (6.7, 12.6), (8.6, 14.3)])],
    "drag": [("line", [(7.6, 12.6), (7.6, 9.2), *_arc(9.1, 8.6, 1.5, 180, 360, 12), *_arc(12.1, 7.8, 1.5, 180, 360, 12),
                       *_arc(15.1, 8.4, 1.5, 180, 360, 12), *_arc(18, 9.8, 1.4, 180, 360, 12), (19.4, 14.4),
                       *_arc(14.2, 15.1, 5.2, 0, 90, 12), (11.6, 20.3), *_arc(11.6, 14.3, 6, 90, 150, 8), (4.6, 14.4),
                       *_arc(6, 13.2, 1.7, 140, 290, 10), (7.6, 12.6)])],
    "pin": [("line", [(12, 21), *_arc(12, 9.6, 6.4, 145, 395), (12, 21)]), ("dot", 12, 9.6, 2.3)],
    # what a brush paints, besides the disk
    "round": [("dot", 12, 12, 8.8)],
    "ring": [_circle(12, 12, 9), _circle(12, 12, 5.2)],
    "block": [_box(4.2, 4.2, 19.8, 19.8, 2), *(("dot", x, y, 1.5) for y in (9, 15) for x in (9, 15))],
    "line": [("line", [(6.6, 20.2), (3.8, 17.4), (17.4, 3.8), (20.2, 6.6), (6.6, 20.2), (3.8, 17.4)])],
    "cloud": [("dot", 12, 12, 3), *(("dot", *_polar(6.4, a), 1.5) for a in range(0, 360, 60)),
              *(("dot", *_polar(10.4, a), .9) for a in range(30, 390, 60))],
    "attract": _radial_arrows(True),
    "repel": _radial_arrows(False),
    "swirl": [_spiral(9.4, .8, a, .75) for a in (0, 120, 240)],
    "throw": [("dot", 6.4, 17.6, 3.1), ("line", [(10.4, 13.6), (19.2, 4.8)]),
              ("line", [(12.4, 4.8), (19.2, 4.8), (19.2, 11.6)])],
    # scenes
    "galaxies": [_small_disk(7.4, 15.6, -28), ("dot", 7.4, 15.6, 1.8), _small_disk(16.8, 8, 38), ("dot", 16.8, 8, 1.8)],
    "sheet": [("dot", 5 + 4.7 * i, 6 + 4 * j, 1.15) for j in range(4) for i in range(4)],
    # forces and views
    "gravity": [("dot", 12, 12, 2.6), _ellipse(10.6, 4.9, -32)],
    "coulomb": [_circle(6.9, 12, 4.6), _circle(17.3, 12, 4.6), ("line", [(5, 12), (8.8, 12)]),
                ("line", [(6.9, 10.1), (6.9, 13.9)]), ("line", [(15.4, 12), (19.2, 12)])],
    "spring": [("line", [(2, 12), (5, 12), (6.9, 6.6), (10.3, 17.4), (13.7, 6.6), (17.1, 17.4), (19, 12), (22, 12)])],
    "lj": [("line", [(4.4, 3.4), (5.2, 10), (6.4, 16), (7.4, 18.4), (8.7, 19.2), (10.2, 17.9), (12.2, 14.8),
                     (14.8, 12.6), (17.6, 11.8), (21, 11.5)])],
    "arrows": _field_arrows(),
    "density": [("dot", 12, 12, 3.4), ("dot", 6.2, 9.4, 1.7), ("dot", 16.8, 6.4, 1.7), ("dot", 18.2, 14.2, 1.7),
                ("dot", 8.6, 17.8, 1.7), ("dot", 10, 4, 1), ("dot", 3.6, 15, 1), ("dot", 20.6, 9.4, 1),
                ("dot", 14.8, 20.2, 1)],
    "potential": [("line", [(2.5 + 19 * i / 40, 7 + 12 * math.exp(-((i - 20) / 9) ** 2)) for i in range(41)]),
                  ("dot", 12, 9, 2.4)],
    "palette": [("line", [*_arc(12, 12, 8.8, 60, 360), *_arc(18.4, 12, 2.4, 0, 90, 12),
                          (15.6, 14.6), *_arc(15.9, 17.1, 2.4, 260, 130, 16), (16.4, 19.6)]),
                ("dot", 7.4, 12.6, 1.35), ("dot", 9.6, 8, 1.35), ("dot", 14.6, 7.6, 1.35)],
    "logo": [("dot", 4 + 8 * i, 4 + 8 * j, r) for j, row in enumerate(_LOGO_DOTS) for i, r in enumerate(row)],
}


@functools.lru_cache(512)
def icon_mask(name: str, px: int, stroke: float = STROKE) -> np.ndarray:
    """Coverage of the icon in a px x px square."""
    k = px * _SUPERSAMPLE / GRID
    image = Image.new("L", (px * _SUPERSAMPLE, px * _SUPERSAMPLE), 0)
    draw = ImageDraw.Draw(image)

    def dot(x: float, y: float, r: float) -> None:
        draw.ellipse((x - r, y - r, x + r, y + r), fill=255)

    for kind, *shape in ICONS[name]:
        if kind == "dot":
            x, y, r = (v * k for v in shape)
            dot(x, y, r)
            continue
        points = [(x * k, y * k) for x, y in shape[0]]
        if kind == "line":
            draw.line(points, fill=255, width=max(1, round(stroke * k)), joint="curve")
            dot(*points[0], stroke * k / 2)
            dot(*points[-1], stroke * k / 2)
        else:
            draw.polygon(points, fill=255)
            draw.line(points + points[:2], fill=255, width=round(1.6 * k), joint="curve")       # rounds the corners
    return np.asarray(image.reduce(_SUPERSAMPLE))
