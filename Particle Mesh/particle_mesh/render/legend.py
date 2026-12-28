"""
What the colours of a picture stand for: as numbers and words for the panel (Legend), and as a bar with the colours
themselves, drawn into the image (LegendBar).
"""
from collections.abc import Callable, Hashable
from typing import NamedTuple

import torch

from particle_mesh.geometry import ViewSpec
from particle_mesh.number_text import format_number
from particle_mesh.render.colormap import ALPHA

# In pixels of a screen of 1080 lines
LENGTH, THICKNESS = 280, 14
MARGIN = 24                         # to the corner of the picture
EDGE = 1                            # a dark line around the bar, for bright pictures
EDGE_COLOR = ALPHA + 0x0C0A0A


class Legend(NamedTuple):
    """A colour scale in words. The colours go from `low`, on the left, to `high`."""
    quantity: str
    unit: str
    low: float
    high: float
    scale: str = "linear"           # or "log": what is halfway along the colours

    @property
    def text(self) -> str:
        return f"{self.quantity}: {format_number(self.low)} to {format_number(self.high)} {self.unit}"


class ColorScale(NamedTuple):
    """The scale of a picture and its colours."""
    legend: Legend
    colors: Callable[[int], torch.Tensor]       # how many -> that many packed colours, evenly from low to high
    key: Hashable                               # as long as it is the same, so are the colours of a palette
    color_map: torch.Tensor


class LegendBar:
    """Draws the colours of a scale into the lower right corner of the picture."""

    def __init__(self, view: ViewSpec):
        """view: the size of the picture."""
        pixels = view.screen_h / 1080 / view.cell                   # render cells per pixel of a screen of 1080 lines
        length, thickness, margin, edge = (max(1, round(size * pixels)) for size in (LENGTH, THICKNESS, MARGIN, EDGE))
        self.length = min(length, view.width - 2 * margin)
        x, y = view.width - margin - self.length, margin
        self._bar = slice(x, x + self.length), slice(y, y + thickness)
        self.around = slice(x - edge, x + self.length + edge), slice(y - edge, y + thickness + edge)
        self._colors = self._scale = None

    def colors(self, scale: ColorScale) -> torch.Tensor:
        """(length,) the packed colours of the bar."""
        last = self._scale
        if last is None or last.key != scale.key or last.color_map is not scale.color_map:
            self._colors = scale.colors(self.length)
        self._scale = scale
        return self._colors

    def draw(self, image: torch.Tensor, colors: torch.Tensor, edge: int = EDGE_COLOR) -> None:
        """image: [x, y], packed colours like `colors` and `edge`; or all of them are numbers."""
        image[self.around] = edge
        image[self._bar] = colors[:, None]
