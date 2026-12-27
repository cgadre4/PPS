"""
Particle-Mesh frames: the particle density or the potential, with optional force arrows.
"""
import dataclasses
import math

import taichi as ti
import torch

from particle_mesh.geometry import RENDER_MULTIPLIERS
from particle_mesh.kernels.interface import ParticleKernels
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.render.arrows import ForceArrows
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.colormap import colorize
from particle_mesh.render.frame_presenter import FramePresenter
from particle_mesh.render.viewport import build_view_grid, sample_view
from particle_mesh.settings import Settings
from particle_mesh.view_state import ViewState, ViewWindow

# Largest count-indexed colour LUT (entries); beyond this the float colour path is used
MAX_COUNT_LUT = 1 << 20


class MeshRenderer:
    def __init__(self, kernels: ParticleKernels, settings: Settings, overlap: bool = False):
        """kernels: the particle backend (its splat_view draws the frames whose step did not). overlap: show each frame
        one frame late, so that the GPU computes the next one meanwhile (see FramePresenter)."""
        self.kernels = kernels
        self.settings = settings
        self.overlap = overlap
        self._use_picture(settings.view)

    def _use_picture(self, picture):
        """Make everything that depends on the picture's size (a geometry.ViewSpec). Frames that are still queued are
        dropped, so the next one shows itself."""
        self.picture = picture              # its size in render cells
        self._count_lut = self._count_lut_key = self._count_lut_map = None
        self._view_grid = self._view_grid_key = None
        self._arrows = ForceArrows(picture, self.settings)
        self._presenter = FramePresenter(picture.width, picture.height, self.overlap,
                                         line_width=self.settings.arrow_width)

    @property
    def render_multiplier(self) -> int:
        """How many screen pixels wide a render cell is."""
        return self.picture.cell

    def set_render_multiplier(self, multiplier: int) -> None:
        """Make the render cells `multiplier` screen pixels wide (one of geometry.RENDER_MULTIPLIERS, else ValueError), from
        the next frame on. What the step before has already counted no longer fits: call it before engine.step."""
        if multiplier not in RENDER_MULTIPLIERS:
            raise ValueError(f"render multiplier {multiplier!r}: use one of {RENDER_MULTIPLIERS}")
        if multiplier != self.render_multiplier:
            self._use_picture(dataclasses.replace(self.picture, cell=multiplier))

    def window(self, camera: SimulationCamera) -> ViewWindow:
        """The visible part of the world in this renderer's render cells. Pass it to engine.step, so that the step's own
        particle pass draws the particles."""
        return camera.window(self.picture.width, self.picture.height, self.picture.cell)

    def warm_up(self, engine: SimulationEngine, camera: SimulationCamera, color_map: torch.Tensor) -> None:
        """Compute the potential view and the force arrows once, without drawing them: torch loads the code of each
        operation when it is first used, which would hold up the first frame that shows them."""
        view = engine.view
        self._potential_image(engine, camera, color_map, view)
        self._arrows.vertices(engine, self.window(camera), color_map, view.field_min_log, view.field_max_log)
        self._view_grid = self._view_grid_key = None        # 66 MB at 4K, for a view that may never be opened

    # ------------------------------------------------------------------ caches

    def _counts_lut(self, color_map, min_log, max_log, scale, faintest):
        """
        The colour of every particle count 0..C, as colorize() has it. C is the count at which its curve saturates, so
        clamping larger counts to C is exact. Returns None if that would exceed MAX_COUNT_LUT entries (then the float path
        is used).
        """
        key = (min_log, max_log, scale, faintest)
        if self._count_lut_key != key or self._count_lut_map is not color_map:
            self._count_lut_key, self._count_lut_map, self._count_lut = key, color_map, None
            c_max = int(math.ceil(max(10.0 ** max_log - 0.1, 0.0) / max(scale, 1e-12))) + 1
            if c_max <= MAX_COUNT_LUT:
                counts = torch.arange(c_max + 1, device=color_map.device, dtype=torch.float32)
                self._count_lut = colorize(counts, color_map, min_log, max_log, scale, faintest)
        return self._count_lut

    def _view_grid_for(self, camera, engine):
        """build_view_grid, cached while the camera and universe are unchanged."""
        key = (camera.cam_x, camera.cam_y, camera.zoom, engine.universe_w, engine.universe_h)
        if self._view_grid_key != key:
            self._view_grid = build_view_grid(self.picture, camera, engine.universe_w, engine.universe_h, engine.device)
            self._view_grid_key = key
        return self._view_grid

    # ------------------------------------------------------------------ frames

    def render_pm(self, canvas: ti.ui.Canvas, engine: SimulationEngine, camera: SimulationCamera,
                  color_map: torch.Tensor, view: ViewState | None = None, counts: torch.Tensor | None = None) -> None:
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

    def reset(self) -> None:
        """Call for a frame without a mesh picture (N-body, or no particles left), so that the next one does not start
        with an old picture."""
        self._presenter.reset()

    # Images are (picture.width, picture.height) packed RGBA8 int32 on the sim device: GGUI's [x, y] layout

    def _density_image(self, counts, camera, color_map):
        """Colours the particle counts on a log scale. Overwrites counts."""
        settings = self.settings
        # The colour stands for particles per screen pixel, so that larger cells do not brighten the picture. But a cell
        # with a single particle is never darker than it would be at multiplier 1: it would vanish
        per_pixel = float(max(1.0, camera.zoom) ** settings.zoom_intensity_scale)
        curve = settings.min_log_density, settings.max_log_density, per_pixel / self.picture.cell ** 2, per_pixel
        lut = self._counts_lut(color_map, *curve)
        if lut is not None:
            # Count-indexed LUT: one clamp + one gather per cell (AUDIT §8 F09)
            return lut[counts.clamp_(max=lut.shape[0] - 1)]
        return colorize(counts.to(torch.float32), color_map, *curve)

    def _potential_image(self, engine, camera, color_map, view):
        """|phi| on a log scale. The solver keeps phi per unit strength; rescaling the (small) viewport is cheaper than
        rescaling the whole grid."""
        solver = engine.pm_solver
        phi = sample_view(solver.phi_scaled, self._view_grid_for(camera, engine)).abs_()
        phi.mul_(solver.phi_unit * solver.strength)
        # Coloured through the transposed view, so the packed image comes out in GGUI's [x, y] layout
        return colorize(phi.t(), color_map, view.pot_min_log, view.pot_max_log, 1.0)
