"""
Numbers that are measured on the picture itself, such as the exposure and the ends of a colour scale, and followed
smoothly from frame to frame. The GPU is never waited for, except by the first picture of all.
"""
import math
import time
from collections.abc import Callable, Sequence

import torch

from particle_mesh.runtime.device import Readback

EVERY = 4               # frames per measurement. One takes 0.15 ms at 4K
STEP = 4                # measurements look at every 4th cell each way
# Seconds in which a value covers 63 % of the way to what was measured, if that is near. Shorter in proportion when it is
# further off, by 1 + the octaves: a cluster that swings must not make the picture pulse (0.35 s did), but zooming in by a
# factor of 100 must not leave it white for long either
TIME_CONSTANT = 1.2
MAX_PAUSE = 0.1         # seconds; a longer frame counts as this

# What a measurement returns: a small tensor, and what turns its values (a number or a list) into the new goals, or into
# None if there was nothing to see
Measurement = tuple[torch.Tensor, Callable[[float | list], Sequence[float] | None]]


class Follower:
    def __init__(self, clock: Callable[[], float] = time.perf_counter,
                 octave: Callable[[Sequence[float]], float] = lambda values: 1.0, time_constant: float = TIME_CONSTANT,
                 rise: float | None = None):
        """clock: seconds. octave: how far apart two values are that count as an octave, given the present ones. The default
        is for logarithms to base 2. time_constant: see TIME_CONSTANT. rise: that of a value whose goal is above it. None: the
        same."""
        self.values: tuple[float, ...] | None = None    # to be used now; None: nothing has been measured yet
        self.jumped = False         # the values of this frame do not follow from those of the last one
        self._goals = None
        self._clock, self._last = clock, clock()
        self._octave = octave
        self._time_constant, self._rise = time_constant, time_constant if rise is None else rise
        self._frames = 0            # since the last measurement began
        self._reading = None        # (Readback, conversion) of the measurement under way
        self._jump = True           # the next measurement counts at once
        self._first = True          # nothing has been measured yet, not even in vain

    def jump(self) -> None:
        """The scene is another one: take the next measurement as it is. Until then the values stay."""
        self._jump, self._reading = True, None

    def follow(self, measure: Callable[[], Measurement], active: bool = True,
               wait: bool = False) -> tuple[float, ...] | None:
        """
        Call once per frame. measure: called in every EVERYth of them. active: False leaves the values where they are (but
        something is measured once, because they have to be somewhere). wait: the first measurement is waited for, instead
        of returning None for a few frames.
        """
        now = self._clock()
        seconds, self._last = min(max(now - self._last, 0.0), MAX_PAUSE), now
        self.jumped = False
        if not active and self.values is not None:
            self._reading = None
            return self.values
        self._frames += 1
        if self._reading is not None:
            self._collect(self._reading[0].poll())
        if self._reading is None and (self._jump or self._frames >= EVERY):
            source, convert = measure()
            self._reading, self._frames = (Readback(source), convert), 0
            if wait and self._first:
                self._collect(self._reading[0].wait())
            self._first = False
        if self.values is not None:
            octave = self._octave(self.values)
            self.values = tuple(
                value - (goal - value) * math.expm1(-seconds * (1.0 + abs(goal - value) / octave)
                                                    / (self._rise if goal > value else self._time_constant))
                for value, goal in zip(self.values, self._goals, strict=True))
        return self.values

    def _collect(self, measured):
        if measured is None:
            return
        (_, convert), self._reading = self._reading, None
        goals = convert(measured)
        if goals is None:
            return
        self._goals = tuple(goals)
        if self._jump:
            self._jump, self.jumped, self.values = False, True, self._goals


def thinned(picture: torch.Tensor) -> torch.Tensor:
    """The cells that a measurement looks at: every STEPth along the last two axes."""
    return picture[..., STEP // 2::STEP, STEP // 2::STEP]


def quantile_above(values: torch.Tensor, low: float, share: float) -> torch.Tensor:
    """The value that `share` of those above `low` do not exceed, as a 0-dim tensor; at most `low` if there are none."""
    values = values.reshape(-1).sort().values
    last = len(values) - 1
    dark = (values <= low).sum()
    place = dark + ((last - dark) * share).long()
    return values.gather(0, place.clamp_(max=last).view(1))[0]
