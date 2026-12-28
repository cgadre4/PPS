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


class Indexed(NamedTuple):
    """A picture of numbers and the colours that they stand for."""
    index: torch.Tensor                 # integers, [x, y]
    colors: torch.Tensor                # (n,) packed RGBA8
    marks: torch.Tensor | None = None   # the colours of the numbers from MAX_COLORS on

    def image(self) -> torch.Tensor:
        """The picture in packed colours. Not for one with marks."""
        return self.colors[self.index]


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
