"""
What a particle looks like when it is more than a single pixel: zoomed in, or in a scene of few particles. The picture of
counts is blurred with a Gaussian, so the cost does not depend on the number of particles.
"""
import functools
import math
import time
from collections.abc import Callable

import torch

from particle_mesh.kernels.grid_ops import gaussian_smooth, gaussian_weights
from particle_mesh.render.tone import SOFT, Edge

# Standard deviation of a particle's footprint, relative to a world unit: neighbours at density 1 just run together
SPREAD = 0.35
# Screen pixels. Further zoomed in, dots stay as they are: larger ones would only cost more. The second is for those of few
# particles, which grow beyond what they stand for: it is reached at zoom 43, and takes 1.4 ms at 4K instead of 0.9
MAX_SIGMA, MAX_GROWN = 16.0, 27.0
# Zooming in spreads the light of a dot over more pixels, as long as it is larger than the world unit it stands for. So it
# grows with this power of the zoom, and its light only falls with that power of how much thinner it has become in the world
# With less growth a picture of few particles has few lit places near by: 0.6 left it half as bright at zoom 32
GROWTH, FAINTER = 0.75, 0.35
# Zoomed out, where dots cover more of the world, the gain falls with this power of the zoom (2 would keep the light of an
# even patch, but lone particles would vanish sooner)
AWAY = 1.6
# The smallest dot (standard deviation in screen pixels) is MAX_POINT up to FEW particles. With more it shrinks slowly, by SLOWLY
# for ten times as many, so that a stroke looks nearly alike in an empty world and in a full one. From a million on, where it is
# 0.7, it shrinks fast, by FAST, as if it had been 2 at 224,000, to nothing at 1.6 million. There single pixels would be a dark
# and grainy picture
FEW, MAX_POINT, SLOWLY = 41_000, 1.6, 0.65
FAST_FROM, FAST_POINT, FAST = 224_000, 2.0, 2.0
MIN_POINT = 0.3         # smaller ones look like single pixels, so they are left out
# While one paints or erases, it covers 63 % of the way to what belongs to the new number of particles in this many seconds
TIME_CONSTANT = 0.15
# What the user calls the size of a dot is its diameter: so many standard deviations from rim to rim (edge)
ACROSS = 3.0

# Sizes of dots are multiples of this many pixels, so that _weights and _peak find them again while the zoom glides. Making the
# weights takes the CPU 0.05 ms, a third of what it needs for the whole density picture
STEP = 0.05


def _wanted(count):
    """The smallest dot for so many particles as the rule has it: below 0 for very many."""
    count = max(count, 1)
    return min(MAX_POINT, MAX_POINT - SLOWLY * math.log10(count / FEW), FAST_POINT - FAST * math.log10(count / FAST_FROM))


def _usable(size):
    return round(size / STEP) * STEP if size >= MIN_POINT else 0.0


def point_size(count: int) -> float:
    """The smallest dot in a scene of this many particles, in screen pixels; 0: a single pixel will do."""
    return _usable(_wanted(count))


class SmallestDot:
    """point_size of a scene that changes. While particles come and go it follows in small steps, so that not all dots become
    others at once. Only for another scene does it jump."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        """clock: seconds."""
        self._clock, self._last = clock, clock()
        self._scene = self._size = None

    def follow(self, count: int, scene: int) -> float:
        """The size for this frame. scene: another number for other particles (engine.scene_version)."""
        now = self._clock()
        part, self._last = -math.expm1(-max(now - self._last, 0.0) / TIME_CONSTANT), now
        wanted = max(_wanted(count), MIN_POINT - STEP)          # no further down than where it is left out
        self._size = wanted if self._size is None or scene != self._scene else self._size + part * (wanted - self._size)
        self._scene = scene
        return _usable(self._size)


@functools.lru_cache(maxsize=512)
def _weights(sigma, device):
    """gaussian_weights that begin and end at 0: the cut at the end of a bright dot would be seen, as a faint square."""
    weights = gaussian_weights(sigma, device)
    weights = weights - weights[0]
    return weights / weights.sum()


@functools.lru_cache(maxsize=512)
def _peak(sigma):
    """The highest weight of gaussian_weights(sigma)."""
    reach = math.ceil(4.0 * sigma)
    return 1.0 / sum(math.exp(-0.5 * (x / sigma) ** 2) for x in range(-reach, reach + 1))


def _own(sigma, point):
    """The gain with which a lone dot reaches 1 in its middle, or a little more."""
    return (1.0 + 0.15 * min(point, 2.0)) / _peak(sigma) ** 2


def _rounded(sigma):
    return max(round(sigma / STEP), 1) * STEP


def dot(scale: float, point: float, spread: float = SPREAD) -> tuple[float, float]:
    """
    The standard deviation of a particle's dot in screen pixels, and the gain on a picture of counts per screen pixel.
    scale: screen pixels per world unit. point: the smallest dot at zoom 1, in screen pixels; 0: the picture is to show the
    density and nothing else. spread: the dot in world units, once it is larger than that.
    At zoom 1 a lone particle reaches 1 in its middle. The gain at other zooms follows from that, so that the light of a
    place does not depend on the zoom: see GROWTH, FAINTER and AWAY. Once the dots do not grow any more, neither does the
    gain: it would only make more and more of a dot white, up to the square that its weights are.
    """
    start = max(spread, point)
    largest = MAX_SIGMA / spread            # the zoom at which they are as large as they get
    if point > 0.0:
        largest = min(largest, max(MAX_GROWN / point, 1.0) ** (1.0 / GROWTH))
    scale = min(scale, largest)
    sigma = _rounded(max(spread * scale, point * max(scale, 1.0) ** GROWTH))
    if point <= 0.0:
        return sigma, scale ** 2
    thinner = start * scale / sigma         # than at zoom 1, in the world
    return sigma, max(_own(_rounded(start), point), 1.0) * scale ** 2 * thinner ** (FAINTER if thinner > 1.0 else AWAY - 2.0)


def _dot_in_cells(scale, point, cell, size):
    """dot for a picture whose cells are `cell` screen pixels wide: the standard deviation in cells, and the gain on its counts.
    There a dot can be wider than it should be. It is fainter then, so that it gives as much light."""
    sigma, gain = dot(scale * cell, point, size)
    return (_rounded(sigma / cell), gain / cell ** 2) if cell > 1 else (sigma, gain)


def brighter(scale: float, point: float, cell: int = 1, size: float = SPREAD) -> float:
    """By how much the middle of a lone particle's dot is higher in the picture of spread() than at zoom 1."""
    (sigma, gain), (sigma_1, gain_1) = (_dot_in_cells(s, point, cell, size) for s in (scale, 1.0 / cell))
    return max(0.0, gain * _peak(sigma) ** 2 - gain_1 * _peak(sigma_1) ** 2)


def edge(scale: float, point: float, cell: int = 1, size: float = SPREAD) -> Edge:
    """How the colours are to end the dots of spread(), so that they have a rim about one cell wide instead of fading away. In
    coarse steps, because a table of colours goes with it. Dots as small as those of a million particles stay as they are."""
    sigma, gain = _dot_in_cells(scale, point, cell, size)
    half = 2.0 ** (-1.5 - round(4.0 * math.log2(sigma)) / 4.0)
    if half >= 0.5:
        return SOFT                 # whatever `lone` is: or there would be a new table with every notch of the wheel
    lone = min(1.0, gain * _peak(sigma) ** 2)                   # less in a coarse picture, where a dot has to be fainter
    return Edge(half, max(round(lone * 64.0), 1) / 64.0)


def spread(counts: torch.Tensor, scale: float, point: float, cell: int = 1,
           size: float = SPREAD) -> tuple[torch.Tensor, float]:
    """
    The density image (float32, particles per world unit squared) of a picture of counts, in which every particle is a
    round dot, and by which factor it is too high (see dot). scale: render cells per world unit. point: the smallest dot, a
    standard deviation in screen pixels. cell: how many of these wide a render cell is. size: the dot in world units.
    Several pictures (n, w, h) can be spread at once.
    """
    sigma, gain = _dot_in_cells(scale, point, cell, size)
    # Symmetric weights, so it does not matter that these images are [x, y]
    return gaussian_smooth(counts.float(), _weights(sigma, counts.device)).mul_(gain), gain / scale ** 2
