"""
The potential as a landscape seen from above: linear colours over the range that is on the screen, and contour lines. Where
forces pull, it is bright. For charges and atoms (registry.Potential.signed) it is dark at zero, orange above and blue
below: atoms repel each other where it is orange. If all that is on the screen lies on one side of zero, it is dark where it
is closest to it.
"""
import time
from collections.abc import Callable

import torch

from particle_mesh.render.colormap import ALPHA, Indexed, gradient, pack, to_linear, to_srgb
from particle_mesh.render.follow import Follower
from particle_mesh.render.legend import ColorScale, Legend
from particle_mesh.render.palettes import DIVERGING
from particle_mesh.runtime.device import const_tensor

CLIPPED = 0.01          # share of the cells beyond either end of the colours: the bottom of a deep well is small
STEP = 8                # the range is measured on every 8th cell each way: sorting 480 x 270 of them takes 0.1 ms
TIME_CONSTANT = 0.05    # seconds, for the range. The potential is smooth, so it may follow more closely than an exposure: a
                        # cluster that falls together deepens its well within a second
CONTOURS = 12           # lines over the range
LINE = 1.5              # their width in screen pixels
LINE_LIGHT = 0.3        # of the light under them
SHADES = 8              # how much of a line covers a cell, in this many steps
COLORS = 256            # from end to end
BLACK = COLORS * SHADES # the number of the colour for everything else


class PotentialPicture:
    """Colours the potential, with the range that goes with it from frame to frame."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        """clock: seconds, for the range that follows the picture."""
        # The lowest and the highest potential in the picture, but for CLIPPED
        self.range = Follower(clock, octave=lambda ends: ends[1] - ends[0],
                              time_constant=TIME_CONSTANT)
        self.scale: ColorScale | None = None    # that of the last picture. None: the potential is the same everywhere
        self._scene = None
        self._table = self._table_key = self._table_map = None

    def warm_up(self, color_map: torch.Tensor) -> None:
        """Colour a small slope once in every way, so that no frame waits while torch loads the code of an operation. The
        real potential will not do: there is none before the first step, and then the picture is just black."""
        phi = torch.linspace(-1.0, 1.0, (4 * STEP) ** 2, device=color_map.device).view(4 * STEP, 4 * STEP)
        for signed in (False, True):
            self.draw(phi, color_map, signed)
            self.scale.colors(8)

    def draw(self, phi: torch.Tensor, color_map: torch.Tensor, signed: bool = False, automatic: bool = True,
             scene: int = 0, cell: int = 1) -> Indexed:
        """
        The picture of the potential, of the same shape. signed: its zero means something.
        automatic: follow the range of the picture, otherwise it stays. scene: another number means that this
        has nothing to do with the last picture. cell: screen pixels per render cell, for the width of the lines.
        """
        if (scene, signed) != self._scene:
            self._scene = scene, signed
            self.range.jump()

        def measure():
            values = phi[STEP // 2::STEP, STEP // 2::STEP].reshape(-1).sort().values
            last = len(values) - 1
            ends = torch.stack((values[round(CLIPPED * last)], values[round((1.0 - CLIPPED) * last)]))
            return ends, lambda ends: ends if ends[1] > ends[0] else None
        ends = self.range.follow(measure, automatic, wait=True) if min(phi.shape) > STEP else self.range.values
        self.scale = None
        table = self._table_for(color_map, signed)
        if ends is None:
            return Indexed(torch.full(phi.shape, BLACK, dtype=torch.int32, device=phi.device), table)     # the same everywhere
        # 0 to 1 along the colours: upwards if it is signed, down into the wells for everything else
        first, last = _signed_ends(*ends) if signed else ends[::-1]
        at = (phi - first).div_(last - first)
        lines = _lines(at * CONTOURS, cell)
        # On one side of zero there is no other colour, not even for the few cells beyond the range
        lowest, highest = (0.5 if signed and ends[0] > 0.0 else 0.0), (0.5 if signed and ends[1] < 0.0 else 1.0)
        index = at.clamp_(lowest, highest).mul_(COLORS - 1).round_().add_(lines.mul_(SHADES - 1).round_(), alpha=COLORS)
        # The bar has the lowest potential on the left, and of two halves only those that there are
        if signed:
            low, high = max(first, ends[0]) if lowest else first, min(last, ends[1]) if highest < 1.0 else last
            start, end = lowest, highest
        else:
            low, high, start, end = last, first, 1.0, 0.0

        def colors(length):
            return table[torch.linspace(start, end, length, device=table.device).mul_(COLORS - 1).round_().int()]
        legend = Legend("Potential", "(units per second)\u00b2", low, high)
        self.scale = ColorScale(legend, colors, (signed, start, end), color_map)
        return Indexed(index.int(), table)

    def _table_for(self, color_map, signed):
        """The colours, once for each shade of a line, and black."""
        if self._table_map is not color_map or self._table_key != signed:
            colors = color_map
            if signed:
                colors = const_tensor(tuple(map(tuple, DIVERGING.ramp.tolist())), color_map.device, torch.float32)
            light = to_linear(gradient(torch.linspace(0.0, 1.0, COLORS, device=color_map.device), colors) / 255.0)
            shade = torch.linspace(1.0, LINE_LIGHT, SHADES, device=color_map.device)[:, None, None]
            colors = pack(to_srgb(light * shade) * 255.0).view(-1)
            self._table = torch.nn.functional.pad(colors, (0, 1), value=ALPHA)
            self._table_map, self._table_key = color_map, signed
        return self._table


def _signed_ends(low, high):
    """The ends of colours with a middle, for values between these. The middle is zero, or what comes closest to it."""
    middle = min(max(low, 0.0), high)
    reach = max(high - middle, middle - low)
    return middle - reach, middle + reach


def _lines(level, cell):
    """How much of each cell a line covers, 0 to 1. There is a line where `level` is a whole number. Where lines would lie
    closer together than a few widths, they fade away."""
    slope = torch.zeros_like(level)
    slope[1:-1, 1:-1] = torch.hypot(level[2:, 1:-1] - level[:-2, 1:-1], level[1:-1, 2:] - level[1:-1, :-2]).mul_(0.5)
    away = (level - level.round()).abs_().div_(slope.clamp(min=1e-6))               # in cells
    width = max(LINE / cell, 1.0)
    room = (1.5 - slope * (2.0 * width)).clamp_(0.0, 1.0)       # 1 as long as they are 4 widths apart, 0 from 1.3 on
    # A line thinner than a cell is as wide as a cell and lighter
    return away.neg_().add_((width + 1.0) / 2.0).clamp_(0.0, 1.0).mul_(room).mul_(min(1.0, LINE / cell))
