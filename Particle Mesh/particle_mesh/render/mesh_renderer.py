"""
Particle-Mesh frames: the particle density or the potential, with optional force arrows.
"""
import math

import torch

from particle_mesh.render.arrows import ForceArrows
from particle_mesh.render.colormap import (  # noqa: F401  (re-exported)
    ALPHA, _LUT_CACHE, _color_lut, _gradient, _log_norm, _pack_rgb, colorize,
)
from particle_mesh.render.frame_presenter import FramePresenter
from particle_mesh.render.viewport import _sample, build_view_grid  # noqa: F401  (re-exported)
from particle_mesh.settings import SETTINGS

WIDTH = SETTINGS.width
HEIGHT = SETTINGS.height
RENDER_CELL_SIZE = SETTINGS.render_cell_size

VIEW_W = SETTINGS.view_w
VIEW_H = SETTINGS.view_h

# Largest count-indexed colour LUT (entries); beyond this the float colour path is used
MAX_COUNT_LUT = 1 << 20


class MeshRenderer:
    def __init__(self, kernels, settings=SETTINGS, overlap=False):
        """kernels: the particle backend (its splat_view draws the frames whose step did not). overlap: show each frame
        one frame late, so that the GPU computes the next one meanwhile (see FramePresenter)."""
        self.kernels = kernels
        # Render settings, captured once (no per-frame config reads)
        self.min_log_density = settings.min_log_density
        self.max_log_density = settings.max_log_density
        self.zoom_intensity_scale = settings.zoom_intensity_scale
        self._count_lut = None
        self._count_lut_key = self._count_lut_table = None
        self._view_grid = None
        self._view_grid_key = None
        self._arrows = ForceArrows(VIEW_W, VIEW_H, settings)
        self._presenter = FramePresenter(VIEW_W, VIEW_H, overlap, line_width=settings.arrow_width)

    def window(self, camera):
        """The visible part of the world in this renderer's render cells. Pass it to engine.step, so that the step's own
        particle pass draws the particles."""
        return camera.window(VIEW_W, VIEW_H, RENDER_CELL_SIZE)

    # ------------------------------------------------------------------ caches

    def _counts_lut(self, color_map, min_log, max_log, scale):
        """
        Packed colour for every particle count 0..C: count c maps through the same log10 curve as colorize().
        C is the count at which the curve saturates, so clamping larger counts to C is exact. Returns None if
        that would exceed MAX_COUNT_LUT entries (then the float path is used).
        """
        table = _color_lut(color_map)
        key = (min_log, max_log, scale)
        if self._count_lut_key != key or self._count_lut_table is not table:
            self._count_lut_table = table
            c_max = int(math.ceil(max(10.0 ** max_log - 0.1, 0.0) / max(scale, 1e-12))) + 1
            if c_max > MAX_COUNT_LUT:
                self._count_lut, self._count_lut_key = None, key
                return None
            counts = torch.arange(c_max + 1, device=color_map.device, dtype=torch.float32)
            idx = (_log_norm(counts * scale, min_log, max_log) * 255.0).round_().to(torch.int64)
            idx[:1].fill_(256)      # empty cell -> black. (idx[0] = 256 would wait for the GPU, in every zooming frame)
            self._count_lut, self._count_lut_key = table[idx], key
        return self._count_lut

    def _view_grid_for(self, camera, engine):
        """build_view_grid, cached while the camera and universe are unchanged."""
        key = (camera.cam_x, camera.cam_y, camera.zoom, engine.universe_w, engine.universe_h)
        if self._view_grid_key != key:
            self._view_grid = build_view_grid(camera, engine.universe_w, engine.universe_h, engine.device)
            self._view_grid_key = key
        return self._view_grid

    # ------------------------------------------------------------------ frames

    def render_pm(self, canvas, engine, camera, color_map, view=None, counts=None):
        """
        Draws a full PM-mode frame: the particle density (or the potential view) and the optional force arrows.
        view: a ViewState (default engine.view). counts: the particles per render cell, if engine.step(dt, window)
        returned them (they are used up); otherwise they are counted here.
        """
        view = engine.view if view is None else view
        if view.show_potential:
            image = self._potential_image(engine, camera, color_map, view)
        else:
            if counts is None:
                counts = self.kernels.splat_view(engine.pos, engine.num_active, self.window(camera))
            image = self._density_image(counts, camera, color_map)
        lines = None
        if view.show_field:
            lines = self._arrows.vertices(engine, self.window(camera), color_map, view.field_min_log,
                                          view.field_max_log)
        self._presenter.submit(image, lines)
        self._presenter.present(canvas)

    def reset(self):
        """Call for a frame without a mesh picture (N-body, or no particles left), so that the next one does not start
        with an old picture."""
        self._presenter.reset()

    # Images are (VIEW_W, VIEW_H) packed RGBA8 int32 on the sim device: GGUI's [x, y] layout

    def _density_image(self, counts, camera, color_map):
        """Colours the (VIEW_W, VIEW_H) particle counts on a log scale. Overwrites counts."""
        scale = float(max(1.0, camera.zoom) ** self.zoom_intensity_scale)
        lut = self._counts_lut(color_map, self.min_log_density, self.max_log_density, scale)
        if lut is not None:
            # Count-indexed LUT: one clamp + one gather per cell (AUDIT §8 F09)
            return lut[counts.clamp_(max=lut.shape[0] - 1)]
        return colorize(counts.to(torch.float32), color_map, self.min_log_density, self.max_log_density, scale)

    def _potential_image(self, engine, camera, color_map, view):
        """|phi| on a log scale. The solver keeps phi per unit strength; rescaling the (small) viewport is cheaper than
        rescaling the whole grid."""
        solver = engine.pm_solver
        phi = _sample(solver.phi_scaled, self._view_grid_for(camera, engine)).abs_()
        phi.mul_(solver.phi_unit * solver.strength)
        # Coloured through the transposed view, so the packed image comes out in GGUI's [x, y] layout
        return colorize(phi.t(), color_map, view.pot_min_log, view.pot_max_log, 1.0)
