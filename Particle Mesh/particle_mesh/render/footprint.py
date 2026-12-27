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
MAX_SIGMA = 11.5        # render cells. Further zoomed in, dots stay as they are: larger ones would only cost more
# The smallest dot (standard deviation in screen pixels) is MAX_POINT up to this many particles, and shrinks to nothing
# at ten times as many
FEW = 100_000
MAX_POINT = 2.0
MIN_POINT = 0.3         # smaller ones look like single pixels, so they are left out


def point_size(count: int) -> float:
    """The smallest dot in a scene of this many particles, in screen pixels; 0: a single pixel will do."""
    size = MAX_POINT - 2.0 * math.log10(max(count, 1) / FEW)
    return round(min(size, MAX_POINT) * 20.0) / 20.0 if size >= MIN_POINT else 0.0


# Kept: making them takes the CPU 0.05 ms, a third of what it needs for the whole density picture
_weights = functools.lru_cache(maxsize=4)(gaussian_weights)


@functools.lru_cache(maxsize=4)
def _peak(sigma):
    """The highest weight of gaussian_weights(sigma)."""
    reach = math.ceil(4.0 * sigma)
    return 1.0 / sum(math.exp(-0.5 * (x / sigma) ** 2) for x in range(-reach, reach + 1))


def spread(counts: torch.Tensor, scale: float, point: float) -> torch.Tensor:
    """
    The density image (float32, particles per world unit squared) of a picture of counts, in which every particle is a
    round dot. scale: render cells per world unit. point: the smallest dot, a standard deviation in render cells. Where
    dots are larger than the world unit that they stand for, the density is too high by the same factor everywhere, so
    that even a lone particle reaches 1 in its middle. Several pictures (n, w, h) can be spread at once.
    """
    sigma = min(max(SPREAD * scale, point), MAX_SIGMA)
    gain = max(scale ** 2, (1.0 + 0.15 * min(point, MAX_POINT)) / _peak(sigma) ** 2)
    # Symmetric weights, so it does not matter that these images are [x, y]
    return gaussian_smooth(counts.float(), _weights(sigma, counts.device)).mul_(gain)
