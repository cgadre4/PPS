"""
The automatic exposure: which particle density the bright end of the palette stands for, measured on the picture itself
and followed smoothly (render.follow).
"""
import math
import time
from collections.abc import Callable
from typing import NamedTuple

import torch

from particle_mesh.render.follow import Follower, quantile_above, thinned
from particle_mesh.render.tone import MIN_TOP

QUANTILE = 0.997        # of the lit cells reach the top. The cores beyond are few, and may be white
MIN_CHANGE = 1.0 / 32   # octaves: at most 1.5 % of brightness. Each change takes another colour table, 0.3 ms


class Measured(NamedTuple):
    """How the numbers of a picture become densities (particles per world unit squared)."""
    unit: float             # the density that a 1 in the picture stands for
    lit: float = 0.0        # densities up to this count as empty
    scatter: float = 0.0    # this many square roots of the density are added: see density.scatter
    dot: float = 0.0        # so much of the density is only the dot of a single particle: see footprint.brighter


class AutoExposure:
    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        """clock: seconds."""
        self.top = MIN_TOP      # the density at the end of the palette, to be used now
        self._level = Follower(clock)       # where its logarithm to base 2 is and where it is going

    def jump(self) -> None:
        """The scene is another one: take the next measurement as it is. Until then the exposure stays."""
        self._level.jump()

    def follow(self, picture: torch.Tensor, measured: Measured, active: bool = True) -> float:
        """Call once per frame, with the numbers that are about to be coloured. Returns the density for the end of the
        palette. active: False leaves it where it is. The very first picture waits for its measurement, or the first ones
        of a dense scene would be white."""
        def goal(density):
            if density <= measured.lit:
                return None             # nothing in the picture: that says nothing about the exposure
            return [math.log2(max(MIN_TOP, density + measured.scatter * math.sqrt(density) - measured.dot))]
        level = self._level.follow(lambda: (_bright(picture, measured), goal), active, wait=True)
        if level is not None and (self._level.jumped or abs(level[0] - math.log2(self.top)) >= MIN_CHANGE):
            self.top = 2.0 ** level[0]
        return self.top


def _bright(picture, measured):
    """The density that QUANTILE of the lit cells do not exceed, as a 0-dim tensor; at most `lit` if there are none."""
    return quantile_above(thinned(picture) * measured.unit, measured.lit, QUANTILE)
