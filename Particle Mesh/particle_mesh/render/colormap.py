"""
Colour mapping: 9-stop theme gradients, log normalisation, packed RGBA8 words and the per-theme 257-entry LUT.
"""
from collections.abc import Mapping, Sequence

import torch
from torch.utils.weak import WeakTensorKeyDictionary

# Opaque alpha in the packed RGBA8 word (little-endian bytes R, G, B, A), as a signed int32
ALPHA = -(1 << 24)  # 0xFF000000


def gradient(norm: torch.Tensor, color_map: torch.Tensor) -> torch.Tensor:
    """Interpolate the 9-stop theme gradient. norm in [0, 1], any shape -> (..., 3) float 0-255."""
    idx_f = norm * 8.0
    lower = torch.floor(idx_f).to(torch.int64).clamp_(0, 8)
    upper = (lower + 1).clamp_(max=8)
    weight = (idx_f - lower.to(idx_f.dtype)).unsqueeze(-1)
    return color_map[lower] * (1.0 - weight) + color_map[upper] * weight


def log_norm(values: torch.Tensor, min_log: float, max_log: float) -> torch.Tensor:
    """log10(values + 0.1), scaled so that min_log..max_log becomes 0..1, and clamped to that."""
    log_v = torch.log10(values + 0.1)
    return ((log_v - min_log) / max(max_log - min_log, 1e-6)).clamp_(0.0, 1.0)


def _pack_rgb(rgb):
    """(..., 3) float/uint8 0-255 -> (...) int32 packed RGBA8 (R in the low byte, alpha 255)."""
    rgb = rgb.to(torch.int32)
    return rgb[..., 0] | (rgb[..., 1] << 8) | (rgb[..., 2] << 16) | ALPHA


# Theme tensor -> its table. Weak keys: an address would be reused by the next tensor once a theme is freed
_LUT_CACHE = WeakTensorKeyDictionary()


def color_lut(color_map: torch.Tensor) -> torch.Tensor:
    """257-entry packed-RGBA8 table for a theme: 256 gradient steps plus opaque black for empty cells."""
    lut = _LUT_CACHE.get(color_map)
    if lut is None:
        steps = gradient(torch.linspace(0.0, 1.0, 256, device=color_map.device), color_map)
        rgb = torch.cat((steps, torch.zeros((1, 3), device=color_map.device))).to(torch.uint8)
        lut = _pack_rgb(rgb)
        _LUT_CACHE[color_map] = lut
    return lut


def colorize(values: torch.Tensor, color_map: torch.Tensor, min_log: float, max_log: float, scale: float,
             faintest: float = 0.0) -> torch.Tensor:
    """Float values (any shape) -> packed RGBA8 int32 of the same shape via log10 of values * scale; zero/empty -> black.
    faintest: what is not empty is coloured as if its scaled value were at least this."""
    idx = (log_norm((values * scale).clamp_(min=faintest), min_log, max_log) * 255.0).round_().to(torch.int64)
    idx = torch.where(values > 0, idx, 256)
    return color_lut(color_map)[idx]


class Palettes:
    """The colour themes as (9, 3) float tensors on the sim device."""

    def __init__(self, themes: Mapping[str, Sequence], device: torch.device):
        self.names = list(themes.keys())
        self.maps = [torch.tensor(themes[name], dtype=torch.float32, device=device) for name in self.names]

    def __len__(self):
        return len(self.names)

    def get(self, index: int) -> torch.Tensor:
        return self.maps[index]

    def cycle(self, index: int, step: int = 1) -> int:
        return (index + step) % len(self.names)
