"""
What the colours of the particles can stand for, as a table. A new mode is a new row here (and, if it needs other sums of
the particles, a row in kernels.interface.SUMS); it gets its command and its place on the screen by itself.

In every mode the brightness of a place says how many particles there are, as in the density picture. All but "density"
take the hue from what those particles have in common: a mean over the particles of a render cell, whose sums
kernels.splat_sums makes. The hue is a row of a table of shades, the brightness its column.
"""
import functools
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from types import MappingProxyType

import numpy as np
import torch

from particle_mesh.physics.registry import Potential
from particle_mesh.render.colormap import MAX_COLORS, pack, to_linear, to_srgb
from particle_mesh.render.palettes import CYCLIC, PALETTES, SIGNED_HUES
from particle_mesh.runtime.device import const_tensor
from particle_mesh.view_state import ViewWindow

AUTO = "auto"
LEVELS = 256                    # brightnesses per hue: the sRGB grey with the same luminance
# No mode may have more rows: with more colours than there are numbers, a 4K picture has to be handed over as colours, which
# is twice as much. Above 32 MiB GGUI's new memory for each picture sometimes takes over 100 ms
HUES = MAX_COLORS // LEVELS
# Those of the directions: hues, and steps from grey to the full hue. So few that they are dithered: see _flow_row
ANGLES, FRESHNESS = 36, 7
# Of a picture that is to have at most colormap.MOST colours: rows and brightnesses, dithered as well. See few_shades
FEW_HUES, FEW_LEVELS = 25, 40
# More particles than this are not needed for a mean: of larger scenes only every so many-th is looked at
MAX_SAMPLES = 25_000_000
# The part of the palette that stands for the slowest to the fastest: its ends have hardly any hue
PALETTE_PART = 0.12, 0.75
# A palette is grey if the components of its colours differ by less than this part on average. Dusk lends it its hues
GREY = 0.3
INSTEAD = next(palette for palette in PALETTES if palette.name == "Dusk")
# The upper end is this much brighter than the lower one: dark yellow does not look like more than bright violet
EMPHASIS = 1.5
# A place turns white by at most this part, however many particles there are: a dense core would lose its hue otherwise
WHITEST = 0.06
# What a hue has of white in it is raised to a power of up to 1 + this, for the same reason. What is nearly grey stays so
PURER = 5.0
# Grey places get at most this part of the light of the others, and pale ones more than that by a power of how much colour
# they have: they would be the brightest of all, and say the least
GREY_LIGHT, PALE = 0.6, 3.0
# The part of SIGNED_HUES that is grey
GREY_PART = 0.2
# The brightness of the legend's bar, and of the samples of the palettes
BAR_LEVEL = 160
# A flow has its full hue from this part of the scale's end on
FULL_FLOW = 0.4

LUMINANCE = 0.2126, 0.7152, 0.0722      # of linear red, green and blue


SIGNS = "orange and blue stand for the two signs"

# In a scene of at most so many particles each keeps its own colour where a mode has ColorMode.near, however small its dot is
LONE = 224_000


@dataclass(frozen=True)
class ColorMode:
    key: str
    label: str
    help: str
    sums: str = ""              # which sums it needs, a key of kernels.interface.SUMS. "": it colours the density alone
    # The means of a cell (channels, w, h), made from the sums -> the number that the scale measures. None: the scale is fixed
    amount: Callable[[torch.Tensor], torch.Tensor] | None = None
    # The means and the end of the scale -> the row of the shades, as float. NaN where there are no particles
    row: Callable[[torch.Tensor, float], torch.Tensor] | None = None
    # The palette -> the hues, (rows, 3) linear light. Only their ratios count
    hues: Callable[[torch.Tensor], torch.Tensor] | None = None
    # For the legend: what the ends of the scale are, given its upper end, in which unit, and the row at 0 to 1 between them
    ends: Callable[[float], tuple[float, float]] = lambda top: (0.0, top)
    unit: str = ""
    # What is halfway along it, and how it is labelled: render.legend.Legend.scale. Or "bodies": any hue, and no numbers
    scale: str = "linear"
    bar: Callable[[torch.Tensor], torch.Tensor] = lambda at: at * (HUES - 1)
    unknown: int = HUES // 2    # the row of cells whose particles were all left out
    emphasis: float = 0.0       # how much brighter the last row is than the first, relative to it
    crowd: int = 0              # take the means over about this many particles, not over those of a single cell
    near: int = 0               # take them over about three times this many screen pixels each way, unless dots are larger
    wider: int = 0              # by how many of those cells further each way, where the mean is near 0: what is left is chance
    share: float = 0.98         # the scale ends where the amount of this share of the lit cells does
    uses_charge: bool = False   # only for potentials that do
    only_near: bool = False     # only for those that act between neighbours: no others have bodies
    even: bool = True           # rows beside each other are alike, so fewer of them do: few_shades
    fixed: str = ""             # what its colours stand for, if they are the same with every palette


def _constant(ramp):
    """(n, 3) linear light of a uint8 ramp, on the palette's device."""
    return lambda color_map: to_linear(const_tensor(tuple(map(tuple, ramp.tolist())), color_map.device, torch.float32) / 255.0)


def _signed(ramp):
    """HUES colours of a ramp with two hues and a grey middle. The grey is one row, not a fifth of them, and the hues get
    full sooner than linearly: where charges of both signs are mixed, most places are near the middle."""
    at = np.linspace(-1.0, 1.0, HUES)
    at = np.sign(at) * (GREY_PART + (1.0 - GREY_PART) * np.abs(at) ** 0.7)
    return ramp[((at + 1.0) * (len(ramp) - 1) / 2.0).round().astype(int)]


def _palette_hues(color_map):
    """The palette without its nearly black and nearly white ends. A grey one cannot tell anything by its hues, so those of
    another are taken."""
    hues = _hues_of(color_map)
    most = hues.amax(dim=1)
    grey = (1.0 - hues.amin(dim=1) / most).mean() < GREY                # stays on the device: nothing waits for it
    instead = const_tensor(tuple(map(tuple, INSTEAD.ramp.tolist())), color_map.device, torch.float32)
    return torch.where(grey, _hues_of(instead), hues)


def _hues_of(color_map):
    low, high = PALETTE_PART
    at = torch.linspace(low * (len(color_map) - 1), high * (len(color_map) - 1), HUES, device=color_map.device)
    lower = at.long().clamp_(max=len(color_map) - 2)
    part = (at - lower)[:, None]
    ramp = to_linear(color_map / 255.0)
    return ramp[lower] * (1.0 - part) + ramp[lower + 1] * part


def _flow_hues(color_map):
    """For every direction FRESHNESS rows, from grey to the full hue, all with the same luminance."""
    at = np.arange(ANGLES) * len(CYCLIC.ramp) / ANGLES
    full = _constant(CYCLIC.ramp[at.round().astype(int)])(color_map)[:, None]
    grey = full @ const_tensor(LUMINANCE, color_map.device, torch.float32)[:, None]
    fresh = torch.linspace(0.0, 1.0, FRESHNESS, device=color_map.device)[None, :, None]
    return (grey + (full - grey) * fresh).view(-1, 3)


# The order in which 4 x 4 cells beside each other are rounded up, as the value gets larger: all of them spread evenly
DITHER = (0, 8, 2, 10), (12, 4, 14, 6), (3, 11, 1, 9), (15, 7, 13, 5)


@functools.lru_cache(maxsize=1)
def _dither(width, height, device):
    """(width, height) numbers from -0.5 to 0.5 to add before rounding: then the mean over 4 x 4 cells is that of the exact
    values. Kept, because it is the same in every frame."""
    tile = const_tensor(DITHER, device, torch.float32)
    return ((tile + 0.5) / 16.0 - 0.5).repeat(-(-width // 4), -(-height // 4))[:width, :height]


def _flow_row(means, top):
    """The dither is mirrored for how fresh the hue is, or both numbers would be rounded up in the same places."""
    x, y = means
    dither = _dither(*x.shape, x.device)
    angle = torch.atan2(y, x).mul_(ANGLES / (2.0 * torch.pi)).add_(dither).round_().remainder_(ANGLES)
    fresh = torch.hypot(x, y).mul_((FRESHNESS - 1) / (FULL_FLOW * top)).clamp_(max=FRESHNESS - 1)
    return angle.mul_(FRESHNESS).add_(fresh.add_(dither.flip(0)).round_().clamp_(0, FRESHNESS - 1))


def _flow_bar(at):
    """The full hue of the directions from 0 to 360 degrees."""
    return at.mul(ANGLES).round_().remainder_(ANGLES).mul_(FRESHNESS).add_(FRESHNESS - 1)


def _spread(means):
    x, y, square = means
    return (square - x * x - y * y).clamp_(min=0.0).sqrt_()


def _table(*rows):
    return MappingProxyType({row.key: row for row in rows})


# In the order in which they are shown
MODES: Mapping[str, ColorMode] = _table(
    ColorMode("density", "Density", "How many particles there are", unit="per px at zoom 1"),
    ColorMode("speed", "Speed", "How fast the particles are", "speed",
              amount=lambda means: means[0], row=lambda means, top: means[0] * ((HUES - 1) / top), hues=_palette_hues,
              unit="units/s", emphasis=EMPHASIS),
    ColorMode("direction", "Direction", "Where they move: a hue for every direction, grey where they do not agree or rest",
              "velocity", amount=lambda means: torch.hypot(*means), row=_flow_row, hues=_flow_hues,
              ends=lambda top: (0.0, 360.0), unit="degrees", scale="directions", bar=_flow_bar, unknown=0,
              even=False, fixed="every direction has its own"),
    ColorMode("spread", "Spread", "How different the velocities at one place are: the temperature of the crowd", "spread",
              amount=_spread, row=lambda means, top: _spread(means).mul_((HUES - 1) / top), hues=_palette_hues,
              unit="units/s", emphasis=EMPHASIS, crowd=12),
    ColorMode("charge", "Charge", "Orange: more positive than negative, blue: the reverse, grey: as many of both", "charge",
              amount=lambda means: means[0].abs(), row=lambda means, top: (means[0] / top + 1.0).mul_((HUES - 1) / 2.0),
              hues=_constant(_signed(SIGNED_HUES.ramp)), ends=lambda top: (-top, top), unit="per particle",
              near=6, wider=3, share=0.95, uses_charge=True, fixed=SIGNS),
    ColorMode("body", "Blob", "Every blob has a colour of its own, and its pieces keep it. Grey: several blobs mixed", "body",
              row=lambda means, top: _flow_row(means, 1.0), hues=_flow_hues, ends=lambda top: (0.0, 1.0), scale="bodies",
              bar=_flow_bar, unknown=0, even=False, only_near=True, fixed="every blob has its own"),
)


def in_use(choice: str, potential: Potential, has_field: bool) -> ColorMode:
    """
    The mode that a choice (ViewState.color_by) stands for. AUTO: the charge where there are charges, otherwise the density
    with the mesh solver (has_field) and the speed with the exact one, whose few particles would all look the same. So would
    atoms, which keep their distance (Potential.lattice). A mode that this potential has not stands for the same.
    """
    mode = MODES.get(choice)
    if mode is not None and (potential.uses_charge or not mode.uses_charge) and (potential.near or not mode.only_near):
        return mode
    return MODES["charge" if potential.uses_charge else "density" if has_field and not potential.lattice else "speed"]


def stride(count: int) -> int:
    """Every so many-th of `count` particles is looked at."""
    return max(1, -(-count // MAX_SAMPLES))


def crowd_cell(mode: ColorMode, window: ViewWindow, count: int, area: float, dot: float = 0.0, cell: int = 1) -> int:
    """
    The side of the cells for the means of a mode, in cells of the window (`cell` screen pixels wide); 0: those of the
    window themselves. With mode.crowd about that many of `count` particles are in one, if they are strewn over `area` world
    units squared; at most the whole window. With mode.near it is that many screen pixels, unless there are so few particles
    that each is to be seen by itself (LONE), or their dots (dot: a standard deviation in screen pixels) are large enough to be
    neighbourhoods of their own.
    """
    if mode.near:
        return max(1, round(mode.near / cell)) if count > LONE and 3.0 * dot < mode.near else 0
    if not mode.crowd:
        return 0
    size = round(math.sqrt(mode.crowd * area / max(count, 1)) * window.scale)
    return min(max(1, size), max(window.width, window.height))


def crowd_window(window: ViewWindow, size: int) -> ViewWindow:
    """The window with cells `size` times as large. The first one begins where that of the window does; the last ones may
    reach beyond it."""
    return window._replace(scale=window.scale / size, width=-(-window.width // size), height=-(-window.height // size))


def pure_hues(mode: ColorMode, color_map: torch.Tensor) -> torch.Tensor:
    """(rows, 3) linear light: the hues of the mode as bright as they can be, with hardly any white in those that are one."""
    hue = mode.hues(color_map)
    hue = hue / hue.amax(dim=1, keepdim=True)
    color = (1.0 - hue.amin(dim=1, keepdim=True)).clamp(min=1e-6)           # 0: grey, 1: without any white
    return 1.0 - (1.0 - hue) * ((1.0 - (1.0 - color).clamp(min=0.0) ** (1.0 + PURER * color)) / color)


def shades(mode: ColorMode, color_map: torch.Tensor, levels: Sequence[int] = range(LEVELS)) -> torch.Tensor:
    """
    (rows * levels,) packed colours: every hue of the mode with every luminance, those of the level times the emphasis. A
    hue is darkened as it is, and lightened, once its strongest component is at its maximum, by adding white, up to WHITEST.
    That is the most it can have, which the last level does. Towards it the luminance rises more and more slowly, so brighter
    places stay brighter and nothing is cut off. Dark ones have the luminance of their level.
    """
    hue = pure_hues(mode, color_map)
    own = (hue @ const_tensor(LUMINANCE, hue.device, torch.float32))[:, None]
    wanted = to_linear(const_tensor(tuple(levels), hue.device, torch.float32) / (LEVELS - 1))[None]
    gain = torch.linspace(1.0, 1.0 + mode.emphasis, len(hue), device=hue.device)[:, None]
    wanted = 1.0 - (1.0 - wanted) ** gain               # times the gain where it is dark, and never above white
    most = own + (1.0 - own) * WHITEST
    color = (1.0 - hue.amin(dim=1)[:, None]) ** PALE
    most = torch.lerp(GREY_LIGHT * (most * color).sum() / color.sum(), most, color)
    wanted = wanted / (1.0 + wanted * (1.0 / most - 1.0))
    dark = hue[:, None] * (wanted / own)[..., None]
    white = ((wanted - own) / (1.0 - own).clamp(min=1e-6)).clamp(min=0.0)
    light = 1.0 - (1.0 - hue[:, None]) * (1.0 - white)[..., None]
    return pack(to_srgb(torch.where((wanted <= own)[..., None], dark, light)) * 255.0).view(-1)


@functools.cache
def samples(mode: ColorMode) -> tuple[np.ndarray, ...]:
    """What the palettes look like in this mode: (256, 3) uint8 for each, its legend from left to right."""
    if mode.hues is None:
        return tuple(palette.ramp for palette in PALETTES)
    rows = mode.bar(torch.linspace(0.0, 1.0, 256)).round_().int()
    made = (shades(mode, torch.tensor(palette.ramp, dtype=torch.float32), (BAR_LEVEL,))[rows] for palette in PALETTES)
    return tuple(torch.stack([(colors >> shift) & 255 for shift in (0, 8, 16)], dim=1).byte().numpy() for colors in made)


def few_shades(table: torch.Tensor) -> torch.Tensor:
    """(FEW_HUES * FEW_LEVELS,) of the shades of an even mode, evenly in both directions, for few_numbers. A window takes three
    numbers of so few in the place of two, and with few bodies a frame waits for just that."""
    rows, levels = (torch.linspace(0, most - 1, few, device=table.device).round_().long()
                    for most, few in ((len(table) // LEVELS, FEW_HUES), (LEVELS, FEW_LEVELS)))
    return table[(rows[:, None] * LEVELS + levels).view(-1)]


def few_numbers(rows: torch.Tensor, levels: torch.Tensor) -> torch.Tensor:
    """The numbers in few_shades for the row and the brightness (0 to LEVELS - 1) of every cell. Dithered, so the mean over 4 x 4
    cells is that of all the shades. Overwrites rows. What is black stays black."""
    dither = _dither(*rows.shape, rows.device)
    number = rows.mul_((FEW_HUES - 1) / (HUES - 1)).add_(dither.flip(0)).round_().clamp_(0, FEW_HUES - 1)
    level = (levels * ((FEW_LEVELS - 1) / (LEVELS - 1))).add_(dither).round_().clamp_(0, FEW_LEVELS - 1)
    return number.mul_(FEW_LEVELS).add_(level).int()


def grey_map(color_map: torch.Tensor) -> torch.Tensor:
    """The palette without its hues: greys with the luminance of its colours."""
    light = to_linear(color_map / 255.0) @ const_tensor(LUMINANCE, color_map.device, torch.float32)
    return (to_srgb(light) * 255.0)[:, None].expand(-1, 3)
