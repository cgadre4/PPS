"""
Ways to add matter besides the turning disk: the shapes of a stamp, a stamp that is thrown, and a nozzle. Nothing here knows
the engine: these functions only make positions and velocities, for physics.strokes or ParticleEditor.spawn to add.
Lengths are in world units, angles in radians, counterclockwise from the right.
"""
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import NamedTuple

import numpy as np
import torch

TURN = 2.0 * math.pi
# In radii: the inner edge of a ring, the half widths of a line and of a square, and the standard deviation of a cloud
RING_HOLE = 0.8
LINE_WIDTH = 0.06
BLOCK_WIDTH = math.sqrt(0.5)
CLOUD_SIGMA = 0.4

Place = Callable[[int, tuple[float, float], float, float, torch.Generator | None, torch.device], torch.Tensor]


class Shape(NamedTuple):
    key: str
    label: str
    help: str
    icon: str
    place: Place        # count, centre, radius, angle, generator (None: the device's own), device -> (count, 2) positions
    area: float         # of what it covers, in radii squared
    half_width: float = 0.0     # in radii, across the axis of a shape that can be turned. 0: it is the same from every side
    hole: float = 0.0           # in radii: nothing lies closer to the middle

    @property
    def turns(self) -> bool:
        """Whether it gets orbit speeds: what is not round would fall apart."""
        return self.half_width == 0.0

    def covers(self, x: np.ndarray, y: np.ndarray, dx: float = 0.0, dy: float = 0.0) -> np.ndarray:
        """Which of these points the stamp passes over on its way from (0, 0) to (dx, dy), for what has a place for each particle.
        All in radii, x along the axis of a shape that can be turned."""
        if self.half_width:
            (first, last), (first_y, last_y) = _meets(x, dx, half_length(self.half_width)), _meets(y, dy, self.half_width)
            return np.maximum(first, first_y) <= np.minimum(last, last_y)
        t = np.clip((x * dx + y * dy) / max(dx * dx + dy * dy, 1e-12), 0.0, 1.0)           # the nearest point of the way
        covered = (x - t * dx) ** 2 + (y - t * dy) ** 2 <= 1.0
        if self.hole:           # the farthest one is an end of the way
            covered &= np.maximum(x ** 2 + y ** 2, (x - dx) ** 2 + (y - dy) ** 2) >= self.hole ** 2
        return covered


def _meets(at, way, half):
    """(first, last): the part of a way, from 0 to 1, on which something that reaches `half` to each side is over these places.
    If it never is, the first is behind the last."""
    if abs(way) < 1e-9:
        over = np.abs(at) <= half
        return np.where(over, 0.0, 1.0), np.where(over, 1.0, 0.0)
    ends = (at - half) / way, (at + half) / way
    return np.maximum(np.minimum(*ends), 0.0), np.minimum(np.maximum(*ends), 1.0)


def _random(columns, count, generator, device):
    return torch.rand((columns, count), generator=generator, device=device).unbind(0)


def _around(r, angle, centre):
    return torch.stack((r * torch.cos(angle) + centre[0], r * torch.sin(angle) + centre[1]), dim=1)


def _annulus(hole):
    """Evenly over a disk without its middle, up to the part `hole` of its radius."""
    def place(count, centre, radius, angle, generator, device):
        u, turn = _random(2, count, generator, device)
        return _around(torch.sqrt(hole ** 2 + (1.0 - hole ** 2) * u) * radius, turn * TURN, centre)
    return place


def half_length(half_width: float) -> float:
    """Of a rectangle that just fits into the circle, both in radii."""
    return math.sqrt(1.0 - half_width ** 2)


def _bar(half_width):
    """Evenly over a rectangle that is so many radii wide on each side of its axis, and as long as fits into the circle."""
    longer = half_length(half_width)

    def place(count, centre, radius, angle, generator, device):
        along, across = _random(2, count, generator, device)
        along, across = (2.0 * along - 1.0) * (longer * radius), (2.0 * across - 1.0) * (half_width * radius)
        c, s = math.cos(angle), math.sin(angle)
        return torch.stack((along * c - across * s + centre[0], along * s + across * c + centre[1]), dim=1)
    return place


def _cloud(count, centre, radius, angle, generator, device):
    """A Gaussian, cut at the radius."""
    u, turn = _random(2, count, generator, device)
    within = 1.0 - math.exp(-0.5 / CLOUD_SIGMA ** 2)
    r = torch.sqrt(-2.0 * torch.log1p(-within * u)) * (CLOUD_SIGMA * radius)
    return _around(r, turn * TURN, centre)


# In the order in which they are shown
SHAPES: Mapping[str, Shape] = MappingProxyType({shape.key: shape for shape in (
    Shape("disk", "Disk", "Filled up to a soft edge", "round", _annulus(0.0), math.pi),
    Shape("ring", "Ring", "Hollow in the middle", "ring", _annulus(RING_HOLE), math.pi * (1.0 - RING_HOLE ** 2), hole=RING_HOLE),
    Shape("block", "Block", "A square that can be turned", "block", _bar(BLOCK_WIDTH), 4.0 * BLOCK_WIDTH ** 2, BLOCK_WIDTH),
    Shape("line", "Line", "A thin bar that can be turned", "line", _bar(LINE_WIDTH),
          4.0 * LINE_WIDTH * half_length(LINE_WIDTH), LINE_WIDTH),
    Shape("cloud", "Cloud", "Dense in the middle, thin at the rim", "cloud", _cloud, math.pi),
)})


class Throw(NamedTuple):
    """From a press to a release: the stamp gets the velocity of the drag, as if it had been thrown."""
    start: tuple[float, float]
    end: tuple[float, float]
    radius: float                       # of the brush: the unit in which the drag is measured

    def velocity(self, speed_scale: float) -> tuple[float, float]:
        """A drag of one radius throws at the typical speed of the scene (Potential.speed_scale), a longer one faster."""
        if self.radius <= 0.0:
            return 0.0, 0.0
        factor = speed_scale / self.radius
        return (self.end[0] - self.start[0]) * factor, (self.end[1] - self.start[1]) * factor


class Stream:
    """
    A nozzle that adds particles at a steady rate while it is held, with a spread in angle and speed. How it is cut into
    frames does not show: particles leave one after the other, each has already flown for as long as it has been out when
    the frame ends, and what is less than a whole particle is carried over to the next frame.
    """

    def __init__(self, rate: float, speed: float, angle: float, spread: float, radius: float):
        """rate: particles per second. spread: the angle of the cone in radians; the speeds differ by the same part, up to
        half of the mean either way: with more, a wide cone would throw some of them backwards.
        radius: half the width of the mouth, which lies across the direction."""
        self.rate = rate
        self.speed = speed
        self.angle = angle
        self.spread = spread
        self.radius = radius
        self._carry = 0.0               # part of a particle left over from the last frame
        self._at: tuple[float, float] | None = None         # where the nozzle was then

    def emit(self, x: float, y: float, seconds: float, generator: torch.Generator | None,
             device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """The (n, 2) positions and velocities of what has left the nozzle on its way to (x, y) in the last `seconds`. Those
        are seconds of the simulation, whatever the time scale: the particles have moved on meanwhile."""
        x0, y0 = self._at or (x, y)
        self._at = x, y
        due = self._carry + self.rate * max(seconds, 0.0)
        count = int(due)
        first, self._carry = 1.0 - self._carry, due - count         # when the first one left, in particles
        if count == 0:
            return torch.empty((0, 2), device=device), torch.empty((0, 2), device=device)
        left = (torch.arange(count, device=device, dtype=torch.float32) + first) / self.rate        # seconds into the frame
        turn, faster, across = _random(3, count, generator, device)
        angle = self.angle + (turn - 0.5) * self.spread
        speed = self.speed * (1.0 + (faster - 0.5) * min(self.spread, 1.0))
        vel = torch.stack((torch.cos(angle) * speed, torch.sin(angle) * speed), dim=1)
        way, across = left / seconds, (2.0 * across - 1.0) * self.radius
        mouth = torch.stack((x0 + (x - x0) * way - math.sin(self.angle) * across,
                             y0 + (y - y0) * way + math.cos(self.angle) * across), dim=1)
        return mouth + vel * (seconds - left)[:, None], vel
