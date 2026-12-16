import math
import taichi as ti
import torch

from particle_mesh.settings import SETTINGS
from particle_mesh.runtime.device import to_taichi
from particle_mesh.render.ggui_present import HostFramePresenter

WIDTH = SETTINGS.width
HEIGHT = SETTINGS.height
RENDER_CELL_SIZE = SETTINGS.render_cell_size

VIEW_W = SETTINGS.view_w
VIEW_H = SETTINGS.view_h

# --- Vector arrow grid (spacing in render cells) ---
PIXELS_PER_ARROW = SETTINGS.pixels_per_arrow
NUM_ARROWS_X = VIEW_W // PIXELS_PER_ARROW
NUM_ARROWS_Y = VIEW_H // PIXELS_PER_ARROW
TOTAL_ARROWS = NUM_ARROWS_X * NUM_ARROWS_Y

# Largest count-indexed colour LUT (entries); beyond this the float colour path is used
MAX_COUNT_LUT = 1 << 20
from particle_mesh.render.colormap import (  # noqa: E402,F401  (re-exported)
    ALPHA, _LUT_CACHE, _color_lut, _gradient, _log_norm, _pack_rgb, colorize,
)


from particle_mesh.render.viewport import _sample, build_view_grid  # noqa: E402,F401  (re-exported)


class MeshRenderer:
    def __init__(self, kernels, settings=SETTINGS):
        self.kernels = kernels  # particle backend; provides splat_view on the sim device
        # Render settings, captured once (no per-frame config reads)
        self.min_log_density = settings.min_log_density
        self.max_log_density = settings.max_log_density
        self.zoom_intensity_scale = settings.zoom_intensity_scale
        self.arrow_style = (settings.arrow_length_scale, settings.arrow_head_size, settings.arrow_head_angle,
                            settings.arrow_width)
        self._count_lut = None
        self._count_lut_key = None
        self._view_grid = None
        self._view_grid_key = None
        # Presentation: the finished frame goes to GGUI through one persistent (pinned) host buffer
        self._presenter = HostFramePresenter(VIEW_W, VIEW_H)
        self._host = self._presenter.host
        self._host_np = self._presenter.host_np
        # Arrow vertex buffers (Taichi fields; created here, after ti.init, never at import)
        self.vector_verts = self.vector_colors = None
        if TOTAL_ARROWS > 0:
            # Each arrow has 6 vertices (3 lines: shaft, left wing, right wing)
            self.vector_verts = ti.Vector.field(2, dtype=ti.f32, shape=TOTAL_ARROWS * 6)
            self.vector_colors = ti.Vector.field(3, dtype=ti.f32, shape=TOTAL_ARROWS * 6)

    # ------------------------------------------------------------------ caches

    def _counts_lut(self, color_map, min_log, max_log, scale):
        """
        Packed colour for every particle count 0..C: count c maps through the same log10 curve as colorize().
        C is the count at which the curve saturates, so clamping larger counts to C is exact. Returns None if
        that would exceed MAX_COUNT_LUT entries (then the float path is used).
        """
        key = (color_map.data_ptr(), min_log, max_log, scale)
        if self._count_lut_key != key:
            c_max = int(math.ceil(max(10.0 ** max_log - 0.1, 0.0) / max(scale, 1e-12))) + 1
            if c_max > MAX_COUNT_LUT:
                self._count_lut, self._count_lut_key = None, key
                return None
            counts = torch.arange(c_max + 1, device=color_map.device, dtype=torch.float32)
            idx = (_log_norm(counts * scale, min_log, max_log) * 255.0).round_().to(torch.int64)
            idx[0] = 256  # empty cell -> black
            self._count_lut, self._count_lut_key = _color_lut(color_map)[idx], key
        return self._count_lut

    def _view_grid_for(self, camera, engine):
        """build_view_grid, cached while the camera and universe are unchanged."""
        key = (camera.cam_x, camera.cam_y, camera.zoom, engine.universe_w, engine.universe_h)
        if self._view_grid_key != key:
            self._view_grid = build_view_grid(camera, engine.universe_w, engine.universe_h, engine.device)
            self._view_grid_key = key
        return self._view_grid

    # ------------------------------------------------------------------ frames

    def render_pm(self, canvas, engine, camera, color_map, view=None):
        """
        Draws a full PM-mode frame: the particle density (or the potential view) and the optional force arrows.
        view: a ViewState (default engine.view).
        """
        view = engine.view if view is None else view
        solver = engine.pm_solver

        if view.show_potential:
            # The solver keeps phi / phi_unit; rescale on the (small) viewport rather than the whole grid
            image = _sample(solver.phi_scaled, self._view_grid_for(camera, engine)).abs_().mul_(solver.phi_unit)
            self.render_grid(canvas, image, color_map, view.pot_min_log, view.pot_max_log, 1.0)
        else:
            self.render(canvas, engine.pos, engine.num_active, camera.cam_x, camera.cam_y, camera.zoom, color_map,
                        self.min_log_density, self.max_log_density, self.zoom_intensity_scale)

        if view.show_field:
            self.render_vectors(
                canvas, solver.fx, solver.fy, camera, engine.universe_w, engine.universe_h, color_map,
                view.field_min_log, view.field_max_log, *self.arrow_style
            )

    def render(self, canvas, pos_tensor, num_active, cam_x, cam_y, zoom, color_map_tensor, min_log, max_log, zoom_intensity_scale):
        """Splats particles onto the viewport grid, maps counts through the colour map and presents it."""
        counts = self.kernels.splat_view(pos_tensor, num_active, cam_x, cam_y, zoom, VIEW_W, VIEW_H, RENDER_CELL_SIZE)
        scale = float(max(1.0, zoom) ** zoom_intensity_scale)
        lut = self._counts_lut(color_map_tensor, min_log, max_log, scale)
        if lut is not None:
            # Count-indexed LUT: one clamp + one gather per cell (AUDIT §8 F09)
            image = lut[counts.clamp_(max=lut.shape[0] - 1)]
        else:
            image = colorize(counts.to(torch.float32), color_map_tensor, min_log, max_log, scale)
        self._present(canvas, image)

    def render_grid(self, canvas, view_dens_tensor, color_map_tensor, min_log, max_log, scale):
        """Renders a grid-sampled map (VIEW_H, VIEW_W), e.g. the potential, directly."""
        # Colour through the transposed view so the packed image comes out in GGUI's [x, y] layout
        self._present(canvas, colorize(view_dens_tensor.t(), color_map_tensor, min_log, max_log, float(scale)))

    def _present(self, canvas, image):
        """image: (VIEW_W, VIEW_H) packed RGBA8 int32 on the sim device (see HostFramePresenter.present)."""
        self._presenter.present(canvas, image)

    def render_vectors(self, canvas, fx_grid, fy_grid, camera, universe_w, universe_h, color_map_tensor, min_log, max_log,
                       length_scale, head_size, head_angle, width):
        """
        Grid of force arrows (shaft + two head wings), drawn as lines. The force grids are sampled only at the
        arrow centres (AUDIT §8 F20), not resampled over the whole viewport.
        """
        if TOTAL_ARROWS <= 0:
            return
        device = fx_grid.device
        spacing = PIXELS_PER_ARROW
        cx = torch.arange(NUM_ARROWS_X, device=device) * spacing + spacing // 2
        cy = torch.arange(NUM_ARROWS_Y, device=device) * spacing + spacing // 2
        px, py = torch.meshgrid(cx, cy, indexing='ij')           # (nx, ny), arrow index = i * ny + j

        # World position of each arrow's render-cell centre -> normalised grid_sample coordinates
        world_x = (px.to(torch.float32) + 0.5) * RENDER_CELL_SIZE / camera.zoom + camera.cam_x
        world_y = (py.to(torch.float32) + 0.5) * RENDER_CELL_SIZE / camera.zoom + camera.cam_y
        coords = torch.stack((world_x / universe_w * 2.0 - 1.0, world_y / universe_h * 2.0 - 1.0), dim=-1)[None]
        f_x = torch.nn.functional.grid_sample(fx_grid[None, None], coords, align_corners=False, padding_mode='zeros')[0, 0]
        f_y = torch.nn.functional.grid_sample(fy_grid[None, None], coords, align_corners=False, padding_mode='zeros')[0, 0]

        f_mag = torch.sqrt(f_x * f_x + f_y * f_y)
        colors = _gradient(_log_norm(f_mag, min_log, max_log), color_map_tensor) / 255.0

        safe = f_mag > 1e-5
        dir_x = torch.where(safe, f_x / f_mag.clamp(min=1e-5), 0.0)
        dir_y = torch.where(safe, f_y / f_mag.clamp(min=1e-5), 0.0)

        max_val = 10.0 ** max_log
        min_val = 10.0 ** min_log
        linear_frac = ((f_mag - min_val) / max(1e-5, max_val - min_val)).clamp_(0.0, 1.0)
        length = linear_frac * length_scale * spacing

        sx = px.to(torch.float32) / VIEW_W
        sy = py.to(torch.float32) / VIEW_H
        ex = sx + dir_x * length / VIEW_W
        ey = sy + dir_y * length / VIEW_H

        wing = length * head_size
        cos_a, sin_a = math.cos(head_angle), math.sin(head_angle)
        wx1 = ex + (-dir_x * cos_a + dir_y * sin_a) * wing / VIEW_W
        wy1 = ey + (-dir_x * sin_a - dir_y * cos_a) * wing / VIEW_H
        wx2 = ex + (-dir_x * cos_a - dir_y * sin_a) * wing / VIEW_W
        wy2 = ey + (dir_x * sin_a - dir_y * cos_a) * wing / VIEW_H

        verts = torch.stack((sx, sy, ex, ey, ex, ey, wx1, wy1, ex, ey, wx2, wy2), dim=-1).reshape(-1, 2)
        vert_colors = colors.unsqueeze(2).expand(-1, -1, 6, -1).reshape(-1, 3)

        self.vector_verts.from_torch(to_taichi(verts.contiguous()))
        self.vector_colors.from_torch(to_taichi(vert_colors.contiguous()))
        canvas.lines(self.vector_verts, width=width, per_vertex_color=self.vector_colors)
