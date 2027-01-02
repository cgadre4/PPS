"""
Viewport sampling: maps every render cell of the viewport onto the physics grid (for grid_sample).
"""
import math

import torch

from particle_mesh.geometry import ViewSpec
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.colormap import ALPHA
from particle_mesh.view_state import ViewWindow

EDGE = ALPHA + (0x5C << 16 | 0x50 << 8 | 0x4A)      # the outline of the mesh: a dark bluish grey
WALL = ALPHA + (0xD2 << 16 | 0xBE << 8 | 0xAA)      # of the box that throws particles back: a light one
FLASH = ALPHA + (0xFF << 16 | 0xFA << 8 | 0xF4)     # the same, when it has just been put up: nearly white


def cells_within(window: ViewWindow, left: float, bottom: float, right: float, top: float) -> tuple[slice, slice]:
    """The render cells, along x and along y, whose centres lie in this part of the world. Both are empty if none does."""
    def along(start, cells, low, high):
        first = math.ceil((low - start) * window.scale - 0.5)
        end = math.ceil((high - start) * window.scale - 0.5)
        return slice(min(max(first, 0), cells), min(max(end, 0), cells))
    x, y = along(window.cam_x, window.width, left, right), along(window.cam_y, window.height, bottom, top)
    return (x, y) if x.stop > x.start and y.stop > y.start else (slice(0, 0), slice(0, 0))


def draw_outline(image: torch.Tensor, window: ViewWindow, box: tuple[float, float, float, float], width: int,
                 color: int = EDGE) -> None:
    """A line around a part of the world (left, bottom, right, top) where its edge is in view, `width` render cells wide and
    outside of it. image: packed colours, [x, y], or numbers like `color`."""
    x, y = cells_within(window, *box)
    if x.start == x.stop:
        return
    along_x = slice(max(x.start - width, 0), x.stop + width)
    if x.start > 0:
        image[max(x.start - width, 0):x.start, y] = color
    if x.stop < window.width:
        image[x.stop:x.stop + width, y] = color
    if y.start > 0:
        image[along_x, max(y.start - width, 0):y.start] = color
    if y.stop < window.height:
        image[along_x, y.stop:y.stop + width] = color


def build_view_grid(view: ViewSpec, camera: SimulationCamera, universe_w: float, universe_h: float,
                    device: torch.device) -> torch.Tensor:
    """
    grid_sample coordinates that map every render cell of the picture (a geometry.ViewSpec) onto the physics grid.
    Returns a (1, view.height, view.width, 2) tensor of normalised [-1, 1] coordinates (for align_corners=False).
    """
    screen_y, screen_x = torch.meshgrid(
        torch.arange(view.height, device=device, dtype=torch.float32),
        torch.arange(view.width, device=device, dtype=torch.float32),
        indexing='ij'
    )
    # Render cell (gx, gy) covers screen pixels [gx, gx + 1) * view.cell (same binning as splat_view);
    # sample the physics grid at the world position of that cell's centre.
    world_gx = (screen_x + 0.5) * view.cell / camera.zoom + camera.cam_x
    world_gy = (screen_y + 0.5) * view.cell / camera.zoom + camera.cam_y

    grid_x_norm = (world_gx / universe_w) * 2.0 - 1.0
    grid_y_norm = (world_gy / universe_h) * 2.0 - 1.0
    return torch.stack((grid_x_norm, grid_y_norm), dim=-1).unsqueeze(0)


def sample_view(grid: torch.Tensor, view_grid: torch.Tensor) -> torch.Tensor:
    """grid_sample one (H, W) physics grid onto the viewport -> (view.height, view.width). Beyond the edges it goes on as it
    is at the edge."""
    return torch.nn.functional.grid_sample(grid[None, None], view_grid, align_corners=False,
                                           padding_mode='border')[0, 0]
