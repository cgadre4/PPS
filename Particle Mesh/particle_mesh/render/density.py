"""
The picture of the particles: counts per render cell in, packed colours out.
"""
import time
from collections.abc import Callable

import torch

from particle_mesh.render import footprint, tone
from particle_mesh.render.exposure import AutoExposure, Measured
from particle_mesh.view_state import ViewState


class DensityPicture:
    """Colours particle counts, with the exposure and the colour tables that go with them from frame to frame."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        """clock: seconds, for the automatic exposure."""
        self.exposure = AutoExposure(clock)
        self._scene = None
        self._table = self._table_key = self._table_map = None

    def draw(self, counts: torch.Tensor, scale: float, color_map: torch.Tensor, view: ViewState,
             scene: int = 0, point: float = 0.0) -> torch.Tensor:
        """
        The packed RGBA8 image of integer counts, which are used up. scale: render cells per world unit. scene: another
        number means that these are other particles than in the last frame (engine.scene_version). point: the smallest dot
        of a particle, a standard deviation in render cells; 0: one cell will do.
        """
        if scene != self._scene:
            self._scene = scene
            self.exposure.jump()
        if scale > 1.0 or point > 0.0:
            u = footprint.spread(counts, scale, point)
            # Lit: not by the outskirts of a dot alone
            top = self.exposure.follow(u, Measured(1.0, lit=tone.SMALLEST), view.auto_exposure)
            curve = tone.tone(top, view.exposure, view.contrast)
            return tone.color_densities(u, self._table_for(tone.density_table, color_map, curve), curve.top)
        share = scale ** 2                      # of a world unit squared, per cell
        top = self.exposure.follow(counts, Measured(share, scatter=scatter(scale)), view.auto_exposure)
        curve = tone.tone(top, view.exposure, view.contrast)
        return tone.color_counts(counts, self._table_for(tone.count_table, color_map, curve, share))

    @staticmethod
    def warm_up(color_map: torch.Tensor, view: ViewState) -> None:
        """Run each operation once on a tiny picture: torch loads the code of an operation when it is first used."""
        for scale, point in ((1.0, 0.0), (0.5, 0.0), (1.0, 1.0)):
            counts = torch.zeros((8, 8), dtype=torch.int32, device=color_map.device)
            DensityPicture().draw(counts, scale, color_map, view, point=point)

    def _table_for(self, make, color_map, *key):
        """make(color_map, *key), kept until one of them is another."""
        if self._table_key != (make, key) or self._table_map is not color_map:
            self._table = make(color_map, *key)
            self._table_key, self._table_map = (make, key), color_map
        return self._table


def scatter(scale: float) -> float:
    """
    How much more a picture zoomed in would scatter than one with this scale (render cells per world unit, at most 1), at
    its bright end, in square roots of the density. The number of particles in a cell varies by chance, by the square root
    of what is expected; one that covers more of the world averages some of that out, and so does the footprint of the
    particles in a picture that is zoomed in (to 0.81 of it). Without this, the exposure would jump between the two.
    """
    return 2.1 * (0.81 - min(scale, 1.0))
