"""
What the colours of a picture stand for: as numbers and words (Legend), and as the colours themselves (LegendRamp), both for
the user interface.
"""
from collections.abc import Callable, Hashable
from typing import NamedTuple

import numpy as np
import torch

from particle_mesh.number_text import format_number
from particle_mesh.runtime.device import Readback

COLORS = 256                        # in the ramp
EVERY = 12                          # calls from one ramp to the next while the exposure moves


class Legend(NamedTuple):
    """A colour scale in words. The colours go from `low`, on the left, to `high`."""
    quantity: str
    unit: str
    low: float
    high: float
    # What is halfway along the colours: "linear", "log", or "directions", which go once around from the right
    scale: str = "linear"

    @property
    def text(self) -> str:
        return f"{self.quantity}: {format_number(self.low)} to {format_number(self.high)} {self.unit}"


class ColorScale(NamedTuple):
    """The scale of a picture and its colours."""
    legend: Legend
    colors: Callable[[int], torch.Tensor]       # how many -> that many packed colours, evenly from low to high
    key: Hashable                               # as long as it is the same, so are the colours of a palette
    color_map: torch.Tensor


class LegendRamp:
    """The colours of a scale on the CPU, a few frames late: it never waits for the device."""

    def __init__(self):
        self._colors: np.ndarray | None = None
        self._of = None, None           # (key, color_map) of the last ones that were asked for
        self._reading: Readback | None = None
        self._calls = 0                 # since then

    def poll(self, scale: ColorScale | None) -> np.ndarray | None:
        """Once per frame: (COLORS, 3) uint8, evenly from low to high, the newest that have arrived. None: none yet, or there
        is no scale."""
        self._calls += 1
        if scale is None:
            self._colors, self._of, self._reading = None, (None, None), None
            return None
        key, color_map = self._of
        other_palette = color_map is not scale.color_map
        if other_palette or (scale.key != key and self._reading is None and self._calls >= EVERY):
            self._reading = Readback(scale.colors(COLORS))
            self._of, self._calls = (scale.key, scale.color_map), 0
        if self._reading is not None and (packed := self._reading.poll()) is not None:
            self._colors = np.array(packed, np.int32).view(np.uint8).reshape(COLORS, 4)[:, :3].copy()
            self._reading = None
        return self._colors
