"""
The automatic exposure: which particle density the bright end of the palette stands for, measured on the picture itself
and followed smoothly. The GPU is never waited for, except by the first picture of all.
"""
import math
import time
from collections.abc import Callable
from typing import NamedTuple

import torch

from particle_mesh.render.tone import MIN_TOP
from particle_mesh.runtime.device import Readback

EVERY = 4               # frames per measurement. It takes 0.15 ms at 4K
STEP = 4                # it looks at every 4th cell each way
QUANTILE = 0.997        # of the lit cells reach the top. The cores beyond are few, and may be white
# Seconds in which the exposure covers 63 % of the way to what was measured, if that is near. Shorter in proportion when it
# is further off, by 1 + the octaves: a cluster that swings must not make the picture pulse (0.35 s did), but zooming in by
# a factor of 100 must not leave it white for long either
TIME_CONSTANT = 1.2
MIN_CHANGE = 1.0 / 32   # octaves: at most 1.5 % of brightness. Each change takes another colour table, 0.3 ms
MAX_PAUSE = 0.1         # seconds; a longer frame counts as this


class Measured(NamedTuple):
    """How the numbers of a picture become densities (particles per world unit squared)."""
    unit: float             # the density that a 1 in the picture stands for
    lit: float = 0.0        # densities up to this count as empty
    scatter: float = 0.0    # this many square roots of the density are added: see density.scatter


class AutoExposure:
    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        """clock: seconds."""
        self.top = MIN_TOP      # the density at the end of the palette, to be used now
        self._clock = clock
        self._last = clock()
        self._frames = 0        # since the last measurement began
        self._reading = None    # (Readback, Measured) of the measurement under way
        self._level = self._goal = math.log2(MIN_TOP)       # where it is and where it is going, in octaves
        self._jump = True       # the next measurement counts at once
        self._first = True      # nothing has been measured yet

    def jump(self) -> None:
        """The scene is another one: take the next measurement as it is. Until then the exposure stays."""
        self._jump, self._reading = True, None

    def follow(self, picture: torch.Tensor, measured: Measured, active: bool = True) -> float:
        """Call once per frame, with the numbers that are about to be coloured. Returns the density for the end of the
        palette. active: False leaves it where it is (but it is measured once, because it has to be somewhere)."""
        now = self._clock()
        seconds, self._last = min(max(now - self._last, 0.0), MAX_PAUSE), now
        if not (active or self._first):
            self._reading = None
            return self.top
        self._read(picture, measured)
        distance = self._goal - self._level
        self._level += distance * -math.expm1(-seconds * (1.0 + abs(distance)) / TIME_CONSTANT)
        if abs(self._level - math.log2(self.top)) >= MIN_CHANGE:
            self.top = 2.0 ** self._level
        return self.top

    def _read(self, picture, measured):
        """Collect the measurement under way, and start another one if it is time."""
        self._frames += 1
        if self._reading is not None:
            self._collect(self._reading[0].poll())
        if self._reading is None and (self._jump or self._frames >= EVERY):
            self._reading = Readback(_bright(picture, measured)), measured
            self._frames = 0
            if self._first:         # or the first pictures of a dense scene would be white
                self._first = False
                self._collect(self._reading[0].wait())

    def _collect(self, density):
        if density is None:
            return
        (_, measured), self._reading = self._reading, None
        if density <= measured.lit:
            return                  # nothing in the picture: that says nothing about the exposure
        self._goal = math.log2(max(MIN_TOP, density + measured.scatter * math.sqrt(density)))
        if self._jump:
            self._jump = False
            self._level = self._goal
            self.top = 2.0 ** self._level


def _bright(picture, measured):
    """The density that QUANTILE of the lit cells do not exceed, as a 0-dim tensor; at most `lit` if there are none."""
    values = picture[STEP // 2::STEP, STEP // 2::STEP].reshape(-1).sort().values * measured.unit
    last = len(values) - 1
    dark = (values <= measured.lit).sum()
    place = dark + ((last - dark) * QUANTILE).long()
    return values.gather(0, place.clamp_(max=last).view(1))[0]
