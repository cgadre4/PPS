"""
What a tool would touch, drawn around the pointer: a circle with a mark that says what the tool does, or the outline of a
picture, and the arrow of a throw. All of it is one line, given as a few numbers: as many copies of a short piece as there are
of it around the circle, and three pieces for the arrow. render/window_shader.py and render/compose.py draw it from those.
"""
import math
from typing import NamedTuple

# Lengths in screen pixels: a share of the radius, but at least and at most so much
TICK = 0.12, 8.0, 26.0
CROSS = 0.55, 4.0, 12.0
HEAD = 0.3, 9.0, 26.0           # of an arrow: a share of its length
HEAD_ANGLE = math.radians(35.0)
TICKS, CHEVRONS = 12, 3         # how many around the circle
TURNED = 1 << 14                # the length of a direction in whole numbers
RING_REACH = TICK[2]            # so far out from the circle a mark goes at most


class Ring(NamedTuple):
    """A circle around the pointer, or the outline of a picture."""
    centre: tuple[float, float]             # screen pixels, y down
    radius: float
    color: tuple[int, int, int]             # sRGB, 0 to 255
    half_height: float = 0.0                # not 0: a rectangle, twice this high and twice `radius` wide...
    angle: float = 0.0                      # ...which is turned by so many radians, counterclockwise
    hole: float = 0.0                       # not 0: the radius of a second circle inside of the first one
    mark: str = ""                          # of a circle, a key of MARKS. "": none
    arrow: tuple[float, float] | None = None        # from the centre to there, in screen pixels, y down


class RingNumbers(NamedTuple):
    """A ring for a shader, with y up, all but copies, both, arrow and the direction in sixteenths of a pixel. A piece of a mark
    goes from (start_out, start_on) to (end_out, end_on): how far out from the circle, and how far along it, counterclockwise."""
    x: int
    y: int
    radius: int
    height: int                 # 0: a circle. Else a rectangle...
    turn_x: int = TURNED        # ...whose width goes in this direction
    turn_y: int = 0
    hole: int = 0               # the radius of the inner circle. 0: there is none
    copies: int = 0             # of the mark around the circle. 0: there is none
    both: int = 0               # 1: it is there on both sides of the circle
    start_out: int = 0
    start_on: int = 0
    end_out: int = 0
    end_on: int = 0
    arrow: int = 0              # 1: there is one, from the middle...
    tip_x: int = 0              # ...to there, seen from the middle; and the ends of its head
    tip_y: int = 0
    left_x: int = 0
    left_y: int = 0
    right_x: int = 0
    right_y: int = 0


# Which of them are the ends of the piece, and the points of the arrow
PIECE = RingNumbers._fields[RingNumbers._fields.index("start_out"):][:4]
ARROW = RingNumbers._fields[RingNumbers._fields.index("tip_x"):]


def _within(limits, size):
    share, least, most = limits
    return min(max(share * size, least), most)


def _ticks(way):
    return lambda radius: (TICKS, 0, 0.0, 0.0, way * _within(TICK, radius), 0.0)


def _chevrons(way):
    """The tip of each is where it points to."""
    def mark(radius):
        size = 0.8 * _within(TICK, radius)
        return CHEVRONS, 1, 0.0, way * size / 2, size, -way * size / 2
    return mark


def _cross(arms):
    """In the middle, whence so many arms go out."""
    return lambda radius: (arms, 0, -radius, 0.0, min(_within(CROSS, radius), radius) - radius, 0.0)


# radius -> copies, both, start_out, start_on, end_out, end_on
MARKS = {"in": _ticks(-1.0), "out": _ticks(1.0), "left": _chevrons(1.0), "right": _chevrons(-1.0), "plus": _cross(4),
         "minus": _cross(2)}


def numbers(ring: Ring, screen_h: int) -> RingNumbers:
    """For a screen of this height."""
    def fine(*lengths):
        return tuple(round(16 * length) for length in lengths)
    x, y = ring.centre
    found = RingNumbers(*fine(x, screen_h - y, ring.radius, ring.half_height), round(TURNED * math.cos(ring.angle)),
                        round(TURNED * math.sin(ring.angle)), *fine(ring.hole))
    if ring.mark and not ring.half_height:
        copies, both, *ends = MARKS[ring.mark](ring.radius)
        found = found._replace(copies=copies, both=both, **dict(zip(PIECE, fine(*ends), strict=True)))
    if ring.arrow is not None and (length := math.hypot(*ring.arrow)) >= 1.0:
        across, up = ring.arrow[0], -ring.arrow[1]
        back = math.atan2(-up, -across)
        size = min(_within(HEAD, length), length)
        points = [across, up]
        for angle in back - HEAD_ANGLE, back + HEAD_ANGLE:
            points += [across + size * math.cos(angle), up + size * math.sin(angle)]
        found = found._replace(arrow=1, **dict(zip(ARROW, fine(*points), strict=True)))
    return found
