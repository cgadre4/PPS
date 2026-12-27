"""
Force arrows: a regular screen grid of arrows that show the acceleration (field plus gas pressure) at their feet.
"""
import math

import torch

from particle_mesh.geometry import ViewSpec
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.render.colormap import gradient, log_norm
from particle_mesh.render.ggui_present import VERTEX_POSITION, VERTEX_RGBA, VERTEX_STRIDE
from particle_mesh.settings import Settings
from particle_mesh.view_state import ViewWindow

VERTICES_PER_ARROW = 6      # three lines: the shaft and the two wings of the head
MIN_FORCE = 1e-5            # weaker ones have no direction worth drawing


class ForceArrows:
    """
    Builds the arrows' line vertices on the simulation device, in as few operations as possible: launching them is what
    the arrows cost. After the first frame it uploads nothing, because even a tiny tensor would wait for the GPU and so
    defeat the overlapped frames.
    """

    def __init__(self, view: ViewSpec, settings: Settings):
        """view: the picture's size (geometry.ViewSpec). settings: the arrows' spacing and shape."""
        self.view = view
        # In render cells, but as far apart on the screen whatever their size. Also the length of the longest arrow
        self.spacing = max(1, round(settings.pixels_per_arrow / view.cell))
        self.length_scale = settings.arrow_length_scale
        self.head_size = settings.arrow_head_size           # wing length relative to the shaft
        self.head_angle = settings.arrow_head_angle         # between wing and shaft, radians
        self.count = (view.width // self.spacing) * (view.height // self.spacing)
        self._feet = None               # (count, 2): the render cells the arrows start in
        self._zero_length = None        # their vertices, (count, VERTICES_PER_ARROW, VERTEX_STRIDE), in black
        self._shape = None              # (2, 2 * VERTICES_PER_ARROW): shaft (x, y) -> offsets of the vertices
        self._samples = None            # where to sample the forces: see _sample_points
        self._samples_key = None

    def _build_constants(self, device):
        half = self.spacing // 2
        self._feet = torch.cartesian_prod(*(
            torch.arange(half, half + size // self.spacing * self.spacing, self.spacing, device=device,
                         dtype=torch.float32) for size in (self.view.width, self.view.height)))
        view = torch.tensor([self.view.width, self.view.height], device=device)
        self._zero_length = torch.zeros((self.count, VERTICES_PER_ARROW, VERTEX_STRIDE), device=device)
        self._zero_length[..., VERTEX_POSITION] = (self._feet / view)[:, None]
        self._zero_length[..., VERTEX_RGBA.stop - 1] = 1.0

        # Each vertex lies `along` shafts from the foot and `side` shafts to the shaft's right
        back = 1.0 - self.head_size * math.cos(self.head_angle)
        out = self.head_size * math.sin(self.head_angle)
        along = torch.tensor([0.0, 1.0, 1.0, back, 1.0, back], device=device)
        side = torch.tensor([0.0, 0.0, 0.0, out, 0.0, -out], device=device)
        from_x = torch.stack((along, -side), dim=1) / view
        from_y = torch.stack((side, along), dim=1) / view
        self._shape = torch.stack((from_x.view(-1), from_y.view(-1)))

    def _sample_points(self, engine, window):
        """(solver.corners and gas_corners of the feet, (count, 1) mask of the feet on the mesh), cached while the camera,
        the mesh and the grid of the gas stay the same."""
        solver = engine.pm_solver
        key = window, engine.grid_version, solver.gas and solver.gas.cell_size
        if self._samples_key != key:
            world = (self._feet + 0.5) / window.scale       # the centre of the foot's render cell
            world[:, 0] += window.cam_x
            world[:, 1] += window.cam_y
            self._samples = solver.corners(world), solver.gas_corners(world), engine.particles.inside(world)[:, None]
            self._samples_key = key
        return self._samples

    def vertices(self, engine: SimulationEngine, window: ViewWindow, color_map: torch.Tensor, min_log: float,
                 max_log: float) -> torch.Tensor | None:
        """
        (count * VERTICES_PER_ARROW, VERTEX_STRIDE) float32 line vertices in GGUI's layout, or None if the view is too
        small for an arrow. window: the visible part of the world (view_state.ViewWindow). The size of the acceleration
        (zero outside the mesh) sets the colour, on a log scale from min_log to max_log, and linearly the length.
        """
        if self.count == 0:
            return None
        if self._feet is None:
            self._build_constants(engine.device)
        corners, gas_corners, inside = self._sample_points(engine, window)
        accel = torch.stack(engine.pm_solver.sample_forces(corners, gas_corners), dim=1) * inside
        size = accel.norm(dim=1)
        low, high = 10.0 ** min_log, 10.0 ** max_log
        fraction = ((size - low) / max(1e-5, high - low)).clamp_(0.0, 1.0)
        scale = fraction * (size > MIN_FORCE) / size.clamp(min=MIN_FORCE) * (self.length_scale * self.spacing)

        shaft_x, shaft_y = (accel * scale[:, None]).split(1, dim=1)
        from_x, from_y = self._shape
        out = self._zero_length.clone()
        out[..., VERTEX_POSITION] += (shaft_x * from_x).addcmul_(shaft_y, from_y).view(-1, VERTICES_PER_ARROW, 2)
        color = gradient(log_norm(size, min_log, max_log), color_map) / 255.0
        out[..., VERTEX_RGBA.start:VERTEX_RGBA.stop - 1] = color[:, None]
        return out.view(-1, VERTEX_STRIDE)
