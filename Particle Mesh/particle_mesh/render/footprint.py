"""
What a particle looks like when it is more than a single pixel: zoomed in, or in a scene of few particles. The picture of
counts is blurred with a Gaussian, so the cost does not depend on the number of particles.
"""
import functools
import math

import torch

from particle_mesh.kernels.grid_ops import gaussian_smooth, gaussian_weights

# Standard deviation of a particle's footprint, relative to a world unit: neighbours at density 1 just run together
SPREAD = 0.35
MAX_SIGMA = 16.0        # screen pixels. Further zoomed in, dots stay as they are: larger ones would only cost more
# Zooming in spreads the light of a dot over more pixels, as long as it is larger than the world unit it stands for. So it
# grows with this power of the zoom, and its light only falls with that power of how much thinner it has become in the world
GROWTH, FAINTER = 0.6, 0.35
# Zoomed out, where dots cover more of the world, the gain falls with this power of the zoom (2 would keep the light of an
# even patch, but lone particles would vanish sooner)
AWAY = 1.6
# The smallest dot (standard deviation in screen pixels) is MAX_POINT up to this many particles, and shrinks to nothing
# at seven times as many. At a million it is 0.7: single pixels would be a dark and grainy picture
FEW = 224_000
MAX_POINT = 2.0
MIN_POINT = 0.3         # smaller ones look like single pixels, so they are left out


def point_size(count: int) -> float:
    """The smallest dot in a scene of this many particles, in screen pixels; 0: a single pixel will do."""
    size = MAX_POINT - 2.0 * math.log10(max(count, 1) / FEW)
    return round(min(size, MAX_POINT) * 20.0) / 20.0 if size >= MIN_POINT else 0.0


# Sizes of dots are multiples of this many pixels, so that these two find them again while the zoom glides. Making the
# weights takes the CPU 0.05 ms, a third of what it needs for the whole density picture
STEP = 0.05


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
    return (1.0 + 0.15 * min(point, MAX_POINT)) / _peak(sigma) ** 2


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
    sigma = _rounded(min(max(spread * scale, point * max(scale, 1.0) ** GROWTH), MAX_SIGMA))
    largest = MAX_SIGMA / spread            # the zoom at which they are as large as they get
    if point > 0.0:
        largest = min(largest, max(MAX_SIGMA / point, 1.0) ** (1.0 / GROWTH))
    scale = min(scale, largest)
    if point <= 0.0:
        return sigma, scale ** 2
    thinner = start * scale / sigma         # than at zoom 1, in the world
    return sigma, max(_own(_rounded(start), point), 1.0) * scale ** 2 * thinner ** (FAINTER if thinner > 1.0 else AWAY - 2.0)


def spread(counts: torch.Tensor, scale: float, point: float, cell: int = 1, least: float = 0.5,
           size: float = SPREAD) -> tuple[torch.Tensor, float]:
    """
    The density image (float32, particles per world unit squared) of a picture of counts, in which every particle is a
    round dot, and by which factor it is too high (see dot). scale: render cells per world unit. point: the smallest dot, a
    standard deviation in screen pixels. cell: how many of these wide a render cell is. size: the dot in world units.
    Several pictures (n, w, h) can be spread at once.
    In a coarse picture a dot is wider than it should be, and fainter. There a lone particle reaches at least `least` in its
    middle, but no more: with more gain, places with several particles would be much brighter than in a fine picture.
    """
    sigma, gain = dot(scale * cell, point, size)
    if cell > 1:
        sigma = _rounded(sigma / cell)
        gain = max(gain / cell ** 2, least * _own(sigma, point / cell))
    # Symmetric weights, so it does not matter that these images are [x, y]
    return gaussian_smooth(counts.float(), _weights(sigma, counts.device)).mul_(gain), gain / scale ** 2
