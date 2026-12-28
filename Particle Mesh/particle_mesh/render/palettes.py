"""
The colour palettes. Each is a ramp of 256 colours whose lightness rises evenly from near black to near white, so that a
lighter place always means more, whatever the hue, on a grey print and to colour-blind eyes. They are described by a few
knots in OKLCH, a colour space whose lightness is what people see.

Two more ramps are not on offer to the user, because they mean something else: DIVERGING (below and above zero) and CYCLIC
(directions).
"""
from collections.abc import Sequence
from typing import NamedTuple

import numpy as np
import torch

SIZE = 256      # colours per ramp


class Palette(NamedTuple):
    name: str
    ramp: np.ndarray            # (SIZE, 3) uint8 sRGB
    signed: bool = False        # its middle stands for 0


def _oklch_to_linear(lightness, chroma, hue):
    """(n, 3) linear sRGB from OKLCH (arrays of n; hue in degrees). Outside 0..1 where a screen cannot show it."""
    a, b = chroma * np.cos(np.radians(hue)), chroma * np.sin(np.radians(hue))
    # OKLab -> cone responses -> linear sRGB (Ottosson 2020)
    long = (lightness + 0.3963377774 * a + 0.2158037573 * b) ** 3
    medium = (lightness - 0.1055613458 * a - 0.0638541728 * b) ** 3
    short = (lightness - 0.0894841775 * a - 1.2914855480 * b) ** 3
    return np.stack((4.0767416621 * long - 3.3077115913 * medium + 0.2309699292 * short,
                       -1.2684380046 * long + 2.6097574011 * medium - 0.3413193965 * short,
                       -0.0041960863 * long - 0.7034186147 * medium + 1.7076147010 * short), axis=1)


def _oklch_to_srgb(lightness, chroma, hue):
    """(n, 3) sRGB in 0..1 from OKLCH, cut to what a screen can show."""
    linear = _oklch_to_linear(lightness, chroma, hue).clip(0.0, 1.0)
    return np.where(linear <= 0.0031308, 12.92 * linear, 1.055 * linear ** (1.0 / 2.4) - 0.055)


def _ramp(*knots, size=SIZE):
    """The ramp through (lightness, chroma, hue in degrees) at even distances, rounded off a little at the knots, where
    the eye would see a line. Hues are taken literally: 330 to 390 goes up through red."""
    at, places = np.linspace(0.0, 1.0, size), np.linspace(0.0, 1.0, len(knots))
    reach = np.minimum(0.3 / (len(knots) - 1), np.minimum(at, 1.0 - at))        # nothing to the ends
    around = at + np.linspace(-1.0, 1.0, 9)[:, None] * reach
    lightness, chroma, hue = (np.interp(around, places, values).mean(axis=0) for values in zip(*knots, strict=True))
    return (_oklch_to_srgb(lightness, chroma, hue) * 255.0).round().astype(np.uint8)


def _wheel(lightness, limit):
    """All hues at the same lightness, each as strong as a screen can show it, up to a chroma of `limit`."""
    hues, reach = np.arange(SIZE) * 360.0 / SIZE, 8
    chroma = np.zeros(SIZE)
    for some in np.linspace(0.0, limit, 100):
        light = _oklch_to_linear(np.full(SIZE, lightness), some, hues)
        chroma = np.where(((light >= 0.0) & (light <= 1.0)).all(axis=1), some, chroma)

    def around(values):
        return np.stack([np.roll(values, shift) for shift in range(-reach, reach + 1)])
    chroma = around(around(chroma).min(axis=0)).mean(axis=0)            # rounded off, and still within the limits
    return (_oklch_to_srgb(lightness, chroma, hues) * 255.0).round().astype(np.uint8)


PALETTES: tuple[Palette, ...] = (
    Palette("Ember", _ramp((.17, .06, 300), (.36, .15, 345), (.55, .20, 382), (.73, .17, 415), (.88, .13, 445),
                           (.985, .03, 460))),
    Palette("Nebula", _ramp((.17, .08, 280), (.36, .17, 292), (.54, .21, 330), (.71, .16, 372), (.87, .09, 420),
                            (.985, .02, 450))),
    Palette("Dusk", _ramp((.17, .06, 262), (.37, .12, 262), (.55, .14, 305), (.72, .15, 390), (.87, .12, 432),
                          (.985, .03, 455))),
    Palette("Ice", _ramp((.17, .05, 260), (.38, .12, 256), (.58, .13, 236), (.76, .10, 210), (.90, .05, 195),
                         (.99, .01, 200))),
    Palette("Aurora", _ramp((.17, .04, 230), (.37, .08, 200), (.55, .12, 168), (.73, .16, 145), (.88, .15, 115),
                            (.985, .06, 105))),
    Palette("Silver", _ramp((.17, .012, 260), (.36, .015, 260), (.54, .015, 260), (.72, .012, 260), (.88, .006, 260),
                            (.99, .0, 260))),
)

# Blue below zero, orange above it. The same OKLCH lightness looks a little darker in blue, hence the higher values there
DIVERGING = Palette("Diverging", np.concatenate((
    _ramp((.15, .01, 255), (.47, .15, 258), (.72, .13, 245), (.90, .05, 225), size=SIZE // 2)[::-1],
    _ramp((.15, .01, 50), (.47, .13, 45), (.72, .15, 60), (.90, .08, 80), size=SIZE // 2))), signed=True)

# Hues of the same two meanings that are to be combined with a brightness, so they are all equally light, and grey between
SIGNED_HUES = Palette("Signed hues", _ramp((.70, .16, 252), (.72, .10, 250), (.75, .0, 250), (.75, .0, 60), (.75, .11, 58),
                                           (.74, .16, 55)), signed=True)

# The last colour is followed by the first
CYCLIC = Palette("Direction", _wheel(.72, .17))


def lightness(colors: np.ndarray) -> np.ndarray:
    """CIE L* (0 black, 100 white) of (..., 3) uint8 sRGB colours."""
    y = luminance(colors)
    return np.where(y > (6.0 / 29.0) ** 3, 116.0 * np.cbrt(y) - 16.0, y * (29.0 / 3.0) ** 3)


def luminance(colors: np.ndarray) -> np.ndarray:
    """Relative luminance (0 to 1) of (..., 3) uint8 sRGB colours. (a + 0.05) / (b + 0.05) is the contrast of two of them,
    as the accessibility guidelines (WCAG) count it."""
    c = np.asarray(colors, dtype=np.float64) / 255.0
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4) @ np.array([0.2126, 0.7152, 0.0722])


class Palettes:
    """The palettes on offer, as (SIZE, 3) float tensors (0-255) on the simulation device."""

    def __init__(self, device: torch.device, palettes: Sequence[Palette] = PALETTES):
        self.names = [palette.name for palette in palettes]
        self.maps = [torch.tensor(palette.ramp, dtype=torch.float32, device=device) for palette in palettes]

    def __len__(self):
        return len(self.names)

    def get(self, index: int) -> torch.Tensor:
        return self.maps[index]

    def cycle(self, index: int, step: int = 1) -> int:
        return (index + step) % len(self.names)
