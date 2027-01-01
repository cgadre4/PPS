"""
From particles to colours. Everything here works in u, particles per world unit squared: at zoom 1 that is per screen
pixel. So neither the zoom nor the size of the render cells changes what a colour means.

The curve: a single particle (u = 1) sits at Tone.first on the palette's ramp, Tone.top particles at its end, on a
logarithmic scale between them. Below 1, the light of a single particle fades with u.

Both kinds of picture go through a table of packed colours: particle counts, which index it directly, and densities.
Averages are taken in linear light, because that is what an eye or a camera averages.
"""
import math
from typing import NamedTuple

import torch

from particle_mesh.render.colormap import Compact, Indexed, pack, to_linear, to_srgb

# The end of the ramp stands for at least this many particles: a scene of single ones must not look like dense clouds
MIN_TOP = 4.0
# Where a single particle lies on the ramp: high while the scene is thin, lower when the ramp has to span more. At LOWEST
# it has a contrast of 3 : 1 to the black around it in every palette, which is what a graphic needs to be seen
LOWEST, HIGHEST = 0.35, 0.65
# A cell that shows more than one world unit squared is never darker than this part of a single particle's light
FLOOR = 0.5
AWAY = 1.75             # zoomed out, it is at most this power of the zoom
# With a top of more than this the ramp gets darker in its middle, by up to a power of 1 + DEEPER: a picture whose places
# all have many particles would be pale and flat otherwise
DEEP, DEEPER = 30.0, 0.6
# Tables are at most this long. Beyond it the top of the ramp stands for fewer particles
MAX_ENTRIES = 1 << 20

# Densities are looked up by log2(u + SMALLEST), in a table of this length
DENSITY_ENTRIES = 4096
SMALLEST = 0.05
# From this many particles expected per pixel on, how they happen to be spread does not change the mean colour
MANY = 24.0


class Tone(NamedTuple):
    """The curve from density to colour."""
    top: float                      # what the end of the ramp stands for
    contrast: float = 1.0           # above 1: the middle of the range is darker
    gain: float = 1.0               # on the light of every colour

    @property
    def first(self) -> float:
        """Where a single particle lies on the ramp."""
        return min(HIGHEST, max(LOWEST, HIGHEST - 0.2 * math.log10(self.top)))


def tone(top: float, exposure: float = 0.0, contrast: float = 1.0) -> Tone:
    """top: the density to show at the end of the ramp, before the exposure (in stops: +1 twice as bright)."""
    measured = max(MIN_TOP, top)
    top = measured * 2.0 ** -exposure
    contrast *= 1.0 + DEEPER * min(max(math.log10(measured / DEEP), 0.0), 1.0)
    # A curve that ends below 1.5 would show single particles only. The rest of the exposure brightens the light itself
    return Tone(max(top, 1.5), contrast, max(1.0, 1.5 / top))


class Edge(NamedTuple):
    """How the light of a place ends where there is less than one particle: see _rim. As it is here, it falls with the density."""
    half: float = 0.5               # half of the range of densities in which it ends, in units of `lone`
    lone: float = 1.0               # the density in the middle of a dot that stands alone


SOFT = Edge()


def _rim(u, edge):
    """
    The part of the light of a single particle that a place with less than that has. A dot is a Gaussian (render.footprint), and
    with the density as its light it would fade away over several pixels. This ramp is the steeper the smaller edge.half is, and
    it lies where a dot gives nearly as much light as with that fading. A lone one with a sudden end gives the same at 1/e; 0.4 is
    a little less, because where rims overlap they gain.
    """
    middle = 0.4 + 0.1 * (2.0 * edge.half) ** 3
    rim = (u / edge.lone - middle).div_(2.0 * edge.half).add_(0.5).clamp_(0.0, 1.0).mul_(edge.lone)
    return torch.where(u < edge.lone, rim, u.clamp(max=1.0))


def _light(ramp, curve, u, edge=SOFT):
    """(..., 3) linear light of densities u. ramp: linear."""
    place = torch.log(u.clamp(min=1.0)).div_(math.log(curve.top)).clamp_(max=1.0).pow_(curve.contrast)
    place = place.mul_(1.0 - curve.first).add_(curve.first).mul_(len(ramp) - 1)
    lower = place.long().clamp_(max=len(ramp) - 2)
    part = (place - lower)[..., None]
    light = ramp[lower] * (1.0 - part) + ramp[lower + 1] * part
    return light.mul_(_rim(u, edge)[..., None]).mul_(curve.gain)


def floor(share: float, typical: float, zoom: float = 1.0) -> float:
    """
    What is to stand for FLOOR: less in a picture whose cells hold several particles nearly everywhere. A floor that
    all of them reach would paint thin and empty areas in the same flat colour. share: as in count_light. typical: the
    density of the whole scene (particles per world unit squared). zoom: screen pixels per world unit; below 1 the floor
    gets lower, or zooming out would brighten the scene. Rounded, because a table goes with it.
    """
    part = min(1.0, share / typical) if typical > 0.0 else 1.0
    return min(FLOOR, zoom ** AWAY) * 2.0 ** (round(14.0 * math.log2(part)) / 14.0)


def within_table(curve: Tone, share: float) -> Tone:
    """The curve as a table of counts can hold it (count_light): its ramp ends earlier if the table would get too long."""
    return curve._replace(top=min(curve.top, 0.9 * MAX_ENTRIES * share))


def count_light(color_map: torch.Tensor, curve: Tone, share: float, floor: float = FLOOR) -> torch.Tensor:
    """
    (n, 3) linear light of a render cell that contains 0, 1, 2, ... particles; more than n - 1 look like n - 1. curve: one
    that within_table() has cut.
    share: the world units squared that a cell covers are 1 / share, at least 1. Its particles lie in them at random, and
    the cell shows their mean colour (binomial distribution).
    """
    ramp = to_linear(color_map / 255.0)
    # Where the end of the ramp stands for few particles, a mean of it takes more of them: some places get none by chance
    full = curve.top + 5.0 * math.sqrt(curve.top) if share < 1.0 else curve.top
    entries = min(MAX_ENTRIES, math.ceil(full / share) + 2)
    counts = torch.arange(entries, device=ramp.device, dtype=torch.float32)
    light = _light(ramp, curve, counts * share)
    if share < 1.0:
        few = min(entries, math.ceil(MANY / share))
        j = torch.arange(1, 4 * int(MANY), device=ramp.device, dtype=torch.float64)
        c = counts[:few, None].double()
        # log of C(c, j) share^j (1 - share)^(c - j). There is no way to have more in one place than there are
        log_p = (torch.lgamma(c + 1) - torch.lgamma(j + 1) - torch.lgamma((c - j).clamp(min=0) + 1)
                 + j * math.log(share) + (c - j) * math.log1p(-share)).masked_fill_(j > c, -math.inf)
        light[:few] = log_p.exp_().float() @ _light(ramp, curve, j.float())
        single = _light(ramp, curve, counts[1:2])       # not counts[1]: with a 0-dim index the CPU waits for the GPU
        light[1:] = torch.maximum(light[1:], single * floor)
    return light


def bar(color_map: torch.Tensor, curve: Tone, length: int) -> torch.Tensor:
    """(length,) packed colours of 1 to curve.top particles per world unit squared, evenly in the logarithm."""
    u = torch.linspace(0.0, math.log2(curve.top), length, device=color_map.device).exp2_()
    return pack(to_srgb(_light(to_linear(color_map / 255.0), curve, u)) * 255.0)


def color_counts(counts: torch.Tensor, table: torch.Tensor, few: Compact | None = None) -> Indexed:
    """The colours of integer counts through a table with an entry for each. Overwrites counts. few: colormap.compact of the
    table."""
    return Indexed(counts.clamp_(max=len(table) - 1), table, compact=few)


def count_table(color_map: torch.Tensor, curve: Tone, share: float, floor: float = FLOOR) -> torch.Tensor:
    """count_light as packed colours, for color_counts."""
    return pack(to_srgb(count_light(color_map, curve, share, floor)) * 255.0)


def _density_scale(top):
    """(offset, factor) from log2(u + SMALLEST) to a place in the table of densities."""
    low = math.log2(SMALLEST)
    return low, (DENSITY_ENTRIES - 1) / (math.log2(top + SMALLEST) - low)


def density_table(color_map: torch.Tensor, curve: Tone, edge: Edge = SOFT) -> torch.Tensor:
    """The packed colours of densities, for color_densities."""
    low, factor = _density_scale(curve.top)
    u = torch.arange(DENSITY_ENTRIES, device=color_map.device, dtype=torch.float32)
    u = u.div_(factor).add_(low).exp2_().sub_(SMALLEST).clamp_(min=0.0)
    return pack(to_srgb(_light(to_linear(color_map / 255.0), curve, u, edge)) * 255.0)


def color_densities(u: torch.Tensor, table: torch.Tensor, top: float, few: Compact | None = None) -> Indexed:
    """The colours of the densities u through a density_table whose curve ends at `top`. Overwrites u. few: colormap.compact
    of the table."""
    low, factor = _density_scale(top)
    place = u.add_(SMALLEST).log2_().sub_(low).mul_(factor).round_().clamp_(0.0, DENSITY_ENTRIES - 1)
    return Indexed(place.int(), table, compact=few)
