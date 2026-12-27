import taichi as ti
import torch

from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.colormap import gradient
from particle_mesh.runtime.device import to_taichi

# N-body dot radius (normalised GGUI units) at zoom <= 1. Zooming in grows the dots like world objects, up to
# DOT_MAX_SCALE times this, so a zoomed-in view shows bigger dots rather than the same specks spread apart.
DOT_RADIUS = 0.0005
DOT_MAX_SCALE = 16.0
MAX_SPEED = 50.0        # world units per time unit: the last colour of the theme


def dot_radius(zoom: float) -> float:
    """Circle radius for the N-body view at this camera zoom."""
    return DOT_RADIUS * min(max(zoom, 1.0), DOT_MAX_SCALE)


class CircleRenderer:
    def __init__(self, capacity: int):
        """capacity: the most particles it can draw (settings.circle_buffer_size); more are left out."""
        self.capacity = capacity
        # GGUI vertex buffers, created here (after ti.init) rather than at import
        self.render_pos_field = ti.Vector.field(2, dtype=ti.f32, shape=self.capacity)
        self.render_color_field = ti.Vector.field(3, dtype=ti.f32, shape=self.capacity)
        self._charge_colors = None  # (positive, negative) Coulomb colours, created on the first Coulomb frame

    def render_nbody(self, canvas: ti.ui.Canvas, engine: SimulationEngine, camera: SimulationCamera,
                     color_map: torch.Tensor) -> None:
        """Draws an N-body frame: one circle per on-screen particle, coloured by speed (or by charge in Coulomb mode)."""
        if engine.num_active == 0:
            return
        self.render(
            canvas,
            engine.pos[:engine.num_active],
            self._nbody_colors(engine, color_map),
            engine.num_active,
            camera.cam_x, camera.cam_y,
            camera.width / camera.zoom, camera.height / camera.zoom,  # Visible world extent
            dot_radius(camera.zoom)
        )

    def _nbody_colors(self, engine, color_map):
        """(N, 3) colours 0-255 on the sim device: red/blue for +/- charges in Coulomb mode, else the theme
        gradient over speed (0 to MAX_SPEED)."""
        n = engine.num_active
        if engine.potential_type == 'coulomb':
            if self._charge_colors is None:
                self._charge_colors = (torch.tensor([255.0, 50.0, 50.0], device=engine.device),
                                       torch.tensor([50.0, 150.0, 255.0], device=engine.device))
            positive_color, negative_color = self._charge_colors
            positive = (engine.masses[:n] > 0).unsqueeze(1)
            return torch.where(positive, positive_color, negative_color)
        return gradient((engine.vel[:n].norm(dim=1) / MAX_SPEED).clamp_(0.0, 1.0), color_map)

    def render(self, canvas: ti.ui.Canvas, pos_tensor: torch.Tensor, color_tensor: torch.Tensor, num_active: int,
               cam_x: float, cam_y: float, screen_w: float, screen_h: float, particle_radius: float) -> None:
        """
        Normalises on-screen particles to [0, 1] screen space on the sim device, uploads them to the GGUI
        vertex buffers and draws circle primitives. screen_w / screen_h are the visible world extent.
        """
        if num_active == 0:
            return
        device = pos_tensor.device
        p = pos_tensor[:num_active]
        u = (p[:, 0] - cam_x) / screen_w
        v = (p[:, 1] - cam_y) / screen_h
        on_screen = torch.nonzero((u >= 0) & (u <= 1) & (v >= 0) & (v <= 1)).squeeze(1)[:self.capacity]
        count = on_screen.numel()

        # Unused slots are parked off-screen
        pos_buf = torch.full((self.capacity, 2), -10.0, device=device)
        col_buf = torch.zeros((self.capacity, 3), device=device)
        if count > 0:
            pos_buf[:count, 0] = u[on_screen]
            pos_buf[:count, 1] = v[on_screen]
            col_buf[:count] = color_tensor[on_screen] / 255.0

        self.render_pos_field.from_torch(to_taichi(pos_buf))
        self.render_color_field.from_torch(to_taichi(col_buf))
        canvas.circles(
            self.render_pos_field,
            radius=particle_radius,
            per_vertex_color=self.render_color_field
        )
