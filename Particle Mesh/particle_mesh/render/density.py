"""
The picture of the particles: counts per render cell in, colours out. If the colours are to stand for more than the
density (render.color_modes), the sums of what they stand for come along with the counts.
"""
import math
import time
from collections.abc import Callable, Iterator
from typing import NamedTuple

import torch

from particle_mesh.kernels.interface import SUMS
from particle_mesh.render import color_modes, footprint, tone
from particle_mesh.render.color_modes import ColorMode
from particle_mesh.render.colormap import Indexed, compact, numbered
from particle_mesh.render.exposure import AutoExposure, Measured
from particle_mesh.render.follow import Follower, quantile_above, thinned
from particle_mesh.render.legend import ColorScale, Legend
from particle_mesh.view_state import ViewState

# Seconds in which the scale of a speed goes up by 63 % of the way: what is faster than its end all has the same colour, and a
# collision is over before the usual constant (follow.TIME_CONSTANT) has found out how fast it was
RISE = 0.03


class Picture(NamedTuple):
    """The particles in every render cell, and what these cells are. DensityPicture.draw uses up the tensors."""
    counts: torch.Tensor | None     # how many there are, integers. None: the last of the sums says so (only if not crowd_cell)
    scale: float                    # render cells per world unit
    cell: int = 1                   # how many screen pixels wide a render cell is
    point: float = 0.0              # the smallest dot of a particle, a standard deviation in screen pixels; 0: one cell will do
    size: float = footprint.SPREAD  # the dot of a particle, a standard deviation in world units: seen from near by
    typical: float = 0.0            # particles per world unit squared, if all were spread over the window at zoom 1
    scene: int = 0                  # another number: other particles than in the last frame (engine.scene_version)
    mode: ColorMode = color_modes.MODES["density"]      # what the colours stand for
    sums: torch.Tensor | None = None    # what the mode needs for that (kernels.splat_sums)
    crowd_cell: int = 0             # how much larger the cells of the sums are (color_modes.crowd_cell). 0: the same cells
    least: float = 0.0              # where the scale of a mode ends at the earliest
    few: bool = False               # in at most colormap.MOST colours, if the mode can do that


class DensityPicture:
    """Colours particle counts, with the exposure and the colour tables that go with them from frame to frame."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        """clock: seconds, for whatever adapts itself to the picture."""
        self.exposure = AutoExposure(clock)
        self.scale: ColorScale | None = None    # that of the last picture. None: not known yet
        self._clock = clock
        self._scene = None
        self._table = self._table_key = self._table_map = self._compact = None
        self._hue = None                # _HueScale of the colour mode, if it has one

    def jump(self) -> None:
        """What comes next has nothing to do with the last picture: take the next measurements as they are."""
        self.exposure.jump()
        if self._hue is not None:
            self._hue.end.jump()

    def draw(self, picture: Picture, color_map: torch.Tensor, view: ViewState) -> Indexed:
        """The particles in the colours of a palette."""
        counts, scale, cell, point, size, typical, scene, mode, sums, crowd_cell, least, few = picture
        first = self._scene is None
        if scene != self._scene:
            self._scene = scene
            self.jump()
        hue = self._hue_scale(mode, color_map)
        greys = hue and hue.greys           # then only the brightness is taken from the density
        share = min(scale, 1.0) ** 2        # of a world unit squared, per cell
        excess = 1.0                        # how much higher the numbers are that get coloured than the density
        if scale > 1.0 or point > 0.0:
            if hue and not crowd_cell:
                sums, excess = footprint.spread(sums, scale, point, cell, size)
            if counts is not None:
                u, excess = footprint.spread(counts, scale, point, cell, size)
            else:
                u = sums[-1].clone()
            # Lit: not by the outskirts of a dot alone. And where only single dots are in view, they are not what is dense
            top = self.exposure.follow(u, Measured(1.0, lit=tone.SMALLEST, dot=footprint.brighter(scale, point, cell, size)),
                                       view.auto_exposure)
            curve = tone.tone(top, view.exposure, view.contrast)
            table = self._table_for(tone.density_table, greys if hue else color_map, curve,
                                    footprint.edge(scale, point, cell, size))
            image = tone.color_densities(u, table, curve.top, None if hue else self._few())
        else:
            counts = counts if counts is not None else sums[-1].int()
            top = self.exposure.follow(counts, Measured(share, scatter=scatter(scale)), view.auto_exposure)
            curve = tone.within_table(tone.tone(top, view.exposure, view.contrast), share)
            table = self._table_for(tone.count_table, greys if hue else color_map, curve, share,
                                    tone.floor(share, typical, scale * cell))
            image = tone.color_counts(counts, table, None if hue else self._few())
        if hue:
            image = hue.color(image.image(), sums, crowd_cell, view.auto_exposure, first, few and mode.even, least)
            self.scale = hue.scale
        else:
            self.scale = ColorScale(Legend(mode.label, mode.unit, 1.0 / excess, curve.top / excess, "log"),
                                    lambda length: tone.bar(color_map, curve, length), curve, color_map)
        return image

    @staticmethod
    def warm_up(color_map: torch.Tensor, view: ViewState) -> Iterator[str]:
        """Run each operation once on a tiny picture, a part for each way to colour: torch loads the code of an operation when
        it is first used."""
        for mode in color_modes.MODES.values():
            apart = 2 if mode.crowd or mode.near else 0         # then the sums have cells of their own
            for scale, point, crowd_cell in ((1.0, 0.0, 0), (0.5, 0.0, apart), (1.0, 1.0, apart)):
                counts = torch.zeros((8, 8), dtype=torch.int32, device=color_map.device)
                sums = None
                if mode.sums:       # with these numbers every mode has something to measure
                    sums = torch.arange(1.0, SUMS[mode.sums] + 1.0, device=color_map.device)[:, None, None].repeat(1, 8, 8)
                density = DensityPicture()
                density.draw(Picture(counts, scale, point=point, mode=mode, sums=sums, crowd_cell=crowd_cell, few=point > 0.0),
                             color_map, view)
                if density.scale is not None:
                    density.scale.colors(8)
            yield mode.label

    def _table_for(self, make, color_map, *key):
        """make(color_map, *key), kept until one of them is another."""
        if self._table_key != (make, key) or self._table_map is not color_map:
            self._table = make(color_map, *key)
            self._table_key, self._table_map, self._compact = (make, key), color_map, None
        return self._table

    def _few(self):
        """The Compact of the table."""
        if self._compact is None:
            self._compact = compact(self._table)
        return self._compact

    def _hue_scale(self, mode, color_map):
        """The _HueScale of a mode, kept until it or the palette is another."""
        if not mode.sums:
            self._hue = None
        elif self._hue is None or self._hue.mode is not mode or self._hue.color_map is not color_map:
            end = self._hue.end if self._hue is not None and self._hue.mode is mode else Follower(
                self._clock, rise=RISE if mode.unit == "units/s" else None)
            self._hue = _HueScale(mode, color_map, end)
        return self._hue


class _HueScale:
    """The hues of a colour mode in a palette, and where their scale ends."""

    def __init__(self, mode, color_map, end):
        self.mode = mode
        self.color_map = color_map
        self.greys = color_modes.grey_map(color_map)
        self.end = end                      # Follower of the logarithm to base 2 of the end of the scale
        self._shades = color_modes.shades(mode, color_map)
        self._few = None                    # few_shades and their Compact, once they are asked for
        self.scale = None if mode.amount else self._scale_to(1.0)

    def _scale_to(self, top):
        mode = self.mode
        return ColorScale(Legend(mode.label, mode.unit, *mode.ends(top), mode.scale), self._bar, mode.key, self.color_map)

    def _bar(self, length):
        rows = self.mode.bar(torch.linspace(0.0, 1.0, length, device=self._shades.device)).round_().int()
        return self._shades[rows.mul_(color_modes.LEVELS).add_(color_modes.BAR_LEVEL)]

    def color(self, image, sums, crowd_cell, automatic, wait, few, least):
        """Give a grey image the hues for these sums (Picture.crowd_cell: how large their cells are). As long as the scale is
        not known, that is that of `unknown`. few: with few_shades. least: Picture.least."""
        mode, part = self.mode, thinned
        if crowd_cell:
            means, part = _means(sums, 1), lambda means: means
            if mode.wider:
                means = torch.lerp(_means(sums, 1 + mode.wider), means, means.abs())
        else:
            means = sums[:-1].div_(sums[-1])            # NaN where there are no particles
        top = 1.0
        if mode.amount is not None:
            def measure():
                amounts = mode.amount(part(means)).nan_to_num_(0.0)
                return quantile_above(amounts, 0.0, mode.share), lambda top: [math.log2(top)] if top > 0.0 else None
            known = self.end.follow(measure, automatic, wait)
            if known is None:
                if few:
                    return self._in_few(torch.full(image.shape, float(mode.unknown), device=image.device), image)
                return Indexed((image & 0xFF).add_(mode.unknown * color_modes.LEVELS), self._shades)
            top = max(2.0 ** known[0], least)
            self.scale = self._scale_to(top)
        last = len(self._shades) // color_modes.LEVELS - 1
        rows = mode.row(means, top).nan_to_num_(mode.unknown).clamp_(0, last)
        if crowd_cell:
            rows = _enlarged(rows, crowd_cell, *image.shape)
        if few:
            return self._in_few(rows, image)
        return Indexed((image & 0xFF).add_(rows.round_().int(), alpha=color_modes.LEVELS), self._shades)

    def _in_few(self, rows, image):
        if self._few is None:
            table = color_modes.few_shades(self._shades)
            self._few = table, numbered(table)
        return Indexed(color_modes.few_numbers(rows, image & 0xFF), self._few[0], compact=self._few[1])


def _means(sums, reach):
    """Those of every cell and its neighbours up to `reach` cells away. NaN where there are no particles."""
    sums = torch.nn.functional.avg_pool2d(sums[None], 2 * reach + 1, stride=1, padding=reach)[0]
    return sums[:-1].div_(sums[-1])


def _enlarged(picture, size, width, height):
    """width x height cells of a picture whose cells are `size` times as large, smoothly between their centres."""
    whole = [cells * size for cells in picture.shape]
    return torch.nn.functional.interpolate(picture[None, None], whole, mode="bilinear")[0, 0, :width, :height]


def scatter(scale: float) -> float:
    """
    How much more a picture zoomed in would scatter than one with this scale (render cells per world unit, at most 1), at
    its bright end, in square roots of the density. The number of particles in a cell varies by chance, by the square root
    of what is expected; one that covers more of the world averages some of that out, and so does the footprint of the
    particles in a picture that is zoomed in (to 0.81 of it). Without this, the exposure would jump between the two.
    """
    return 2.1 * (0.81 - min(scale, 1.0))
