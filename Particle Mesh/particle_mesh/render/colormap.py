"""
Colour mapping: gradients through a palette, linear light and packed RGBA8 words.
A palette is an (n, 3) float tensor of sRGB colours, 0 to 255 (render.palettes).
"""
from typing import NamedTuple

import torch

# Opaque alpha in the packed RGBA8 word (little-endian bytes R, G, B, A), as a signed int32
ALPHA = -(1 << 24)  # 0xFF000000
# A window takes pictures of up to this many colours as 16-bit numbers. The numbers above are for what is drawn into them
MAX_COLORS = 252 * 256
# Or as 10-bit numbers, three in 32 bits: so many colours, the last of them for what is drawn into them
SHORT_COLORS = 1 << 10
SHORT_MARK = SHORT_COLORS - 1
MOST = 1000             # different neighbours in the table of a compact(). No palette has as many: test_indexed_image.py


class Compact(NamedTuple):
    """A table of colours in which neighbours are often the same, with one number for all of these."""
    rank: torch.Tensor                  # (n + 1,) int32: the number of each entry, and at last SHORT_MARK
    colors: torch.Tensor                # (SHORT_COLORS,) packed RGBA8


class Indexed(NamedTuple):
    """A picture of numbers and the colours that they stand for."""
    index: torch.Tensor                 # integers, [x, y]
    colors: torch.Tensor                # (n,) packed RGBA8
    marks: torch.Tensor | None = None   # (1,) the colour of the number `mark`, for what is drawn into the picture
    compact: Compact | None = None      # of the colours, if they are few enough

    @property
    def mark(self) -> int:
        """The number that none of the colours has: see marks."""
        return MAX_COLORS if self.compact is None else len(self.colors)

    @property
    def per_texel(self) -> int:
        """How many of its numbers a window takes in 32 bits (render.window_shader)."""
        return 2 if self.compact is None else 3

    def image(self) -> torch.Tensor:
        """The picture in packed colours. Not for one with marks."""
        return self.colors[self.index]


def compact(colors: torch.Tensor) -> Compact:
    """The table with fewer numbers: equal neighbours share one. Of more than MOST different ones some would share the number
    of a neighbour that is only similar. Nothing waits for the device."""
    first = torch.ones_like(colors)
    first[1:] = colors[1:] != colors[:-1]
    rank = first.cumsum(0) - 1
    last = rank[-1:]
    rank = torch.where(last < MOST, rank, rank * (MOST - 1) // last.clamp(min=1))
    few = torch.zeros(SHORT_COLORS, dtype=torch.int32, device=colors.device)
    few.scatter_reduce_(0, rank, colors, "amax", include_self=False)
    return Compact(torch.nn.functional.pad(rank.int(), (0, 1), value=SHORT_MARK), few)


def numbered(colors: torch.Tensor) -> Compact:
    """A table of at most MOST colours as it is."""
    few = torch.nn.functional.pad(colors, (0, SHORT_COLORS - len(colors)))
    rank = torch.arange(len(colors) + 1, dtype=torch.int32, device=colors.device)
    rank[-1:] = SHORT_MARK
    return Compact(rank, few)


def gradient(norm: torch.Tensor, color_map: torch.Tensor) -> torch.Tensor:
    """The palette's colour at norm (0 to 1, any shape), interpolated -> (..., 3) float 0-255."""
    last = len(color_map) - 1
    idx_f = norm * last
    lower = torch.floor(idx_f).to(torch.int64).clamp_(0, last)
    upper = (lower + 1).clamp_(max=last)
    weight = (idx_f - lower.to(idx_f.dtype)).unsqueeze(-1)
    return color_map[lower] * (1.0 - weight) + color_map[upper] * weight


def to_linear(srgb: torch.Tensor) -> torch.Tensor:
    """sRGB (0 to 1) -> linear light."""
    return torch.where(srgb <= 0.04045, srgb / 12.92, ((srgb + 0.055) / 1.055) ** 2.4)


def to_srgb(linear: torch.Tensor) -> torch.Tensor:
    """Linear light -> sRGB (0 to 1). What is brighter than the screen becomes 1."""
    linear = linear.clamp(0.0, 1.0)
    return torch.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)


def pack(rgb: torch.Tensor) -> torch.Tensor:
    """(..., 3) float 0-255 -> (...) int32 packed RGBA8 (R in the low byte, alpha 255)."""
    rgb = rgb.round().to(torch.int32)
    return rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16) | ALPHA
