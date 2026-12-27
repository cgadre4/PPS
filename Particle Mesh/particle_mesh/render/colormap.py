"""
Colour mapping: gradients through a palette, log normalisation, packed RGBA8 words and the 257-entry table of each palette.
A palette is an (n, 3) float tensor of sRGB colours, 0 to 255 (render.palettes).
"""
import torch
from torch.utils.weak import WeakTensorKeyDictionary

# Opaque alpha in the packed RGBA8 word (little-endian bytes R, G, B, A), as a signed int32
ALPHA = -(1 << 24)  # 0xFF000000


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


def log_norm(values: torch.Tensor, min_log: float, max_log: float) -> torch.Tensor:
    """log10(values + 0.1), scaled so that min_log..max_log becomes 0..1, and clamped to that."""
    log_v = torch.log10(values + 0.1)
    return ((log_v - min_log) / max(max_log - min_log, 1e-6)).clamp_(0.0, 1.0)


def pack(rgb: torch.Tensor) -> torch.Tensor:
    """(..., 3) float 0-255 -> (...) int32 packed RGBA8 (R in the low byte, alpha 255)."""
    rgb = rgb.round().to(torch.int32)
    return rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16) | ALPHA


# Palette tensor -> its table. Weak keys: an address would be reused by the next tensor once a palette is freed
_LUT_CACHE = WeakTensorKeyDictionary()


def color_lut(color_map: torch.Tensor) -> torch.Tensor:
    """257-entry packed-RGBA8 table for a palette: 256 gradient steps plus opaque black for empty cells."""
    lut = _LUT_CACHE.get(color_map)
    if lut is None:
        steps = gradient(torch.linspace(0.0, 1.0, 256, device=color_map.device), color_map)
        lut = pack(torch.cat((steps, torch.zeros((1, 3), device=color_map.device))))
        _LUT_CACHE[color_map] = lut
    return lut


def colorize(values: torch.Tensor, color_map: torch.Tensor, min_log: float, max_log: float, scale: float,
             faintest: float = 0.0) -> torch.Tensor:
    """Float values (any shape) -> packed RGBA8 int32 of the same shape via log10 of values * scale; zero/empty -> black.
    faintest: what is not empty is coloured as if its scaled value were at least this."""
    idx = (log_norm((values * scale).clamp_(min=faintest), min_log, max_log) * 255.0).round_().to(torch.int64)
    idx = torch.where(values > 0, idx, 256)
    return color_lut(color_map)[idx]
