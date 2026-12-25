"""
Grid-level operations shared by the kernels, the field solver and the pressure model (pure PyTorch, any device).
"""
import math
from typing import NamedTuple

import torch

from particle_mesh.kernels.interface import Gas


def neg_gradient(src: torch.Tensor, out_x: torch.Tensor, out_y: torch.Tensor, cell_size: float,
                 prescaled: bool = False) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Writes -grad(src) into out_x / out_y (each (H, W); may be non-contiguous views, e.g. the interiors of a padded
    buffer). Central differences in the interior, one-sided at the edges (matching torch.gradient's edge_order=1:
    the boundary is open, so nothing wraps).

    Uses slices written straight into the outputs instead of torch.roll copies or torch.gradient's temporaries:
    measured 2.7 -> 1.2 ms on a 2048^2 grid on the Arc B390 (AUDIT §8 F03).

    prescaled: src already carries the 1 / (2 * cell_size) factor (the PM solver folds it into its cached kernel),
    so the two full-grid scaling passes are skipped (AUDIT §9 B1: they were 0.94 of 1.70 ms on 8192^2, RTX 5090).
    """
    inv_2dx = 0.5 / cell_size
    # x direction (columns): -d/dx at i = (src[i-1] - src[i+1]) / (2 dx)
    torch.sub(src[:, :-2], src[:, 2:], out=out_x[:, 1:-1])
    # y direction (rows)
    torch.sub(src[:-2, :], src[2:, :], out=out_y[1:-1, :])
    # One-sided: -(src[1] - src[0]) / dx = 2 * (src[0] - src[1]) * inv_2dx
    torch.sub(src[:, 0], src[:, 1], out=out_x[:, 0]).mul_(2.0)
    torch.sub(src[:, -2], src[:, -1], out=out_x[:, -1]).mul_(2.0)
    torch.sub(src[0, :], src[1, :], out=out_y[0, :]).mul_(2.0)
    torch.sub(src[-2, :], src[-1, :], out=out_y[-1, :]).mul_(2.0)
    if not prescaled:
        out_x.mul_(inv_2dx)
        out_y.mul_(inv_2dx)
    return out_x, out_y


def _row_block_sums(grid, size):
    """(H, ceil(W / size)): sums over `size` consecutive columns; the last one may span fewer."""
    count = grid.shape[1] // size
    whole = count * size
    sums = grid[:, :whole].unflatten(1, (count, size)).sum(2)
    if whole < grid.shape[1]:
        sums = torch.cat((sums, grid[:, whole:].sum(1, keepdim=True)), 1)
    return sums


def block_sums(grid: torch.Tensor, size: int) -> torch.Tensor:
    """
    Sums of an (H, W) grid, which may be a non-contiguous view, over blocks of size x size cells; the blocks at the far
    edges may be cut off. Returned transposed, (columns, rows) of blocks. One axis at a time, which keeps every thread's
    sum short: 0.3 ms at 8192^2 for any size from 10 to 200 on an RTX 5090, against 0.4 to 8 ms with avg_pool2d.
    """
    if size == 1:
        return grid.t()
    return _row_block_sums(_row_block_sums(grid, size).t(), size)


class Corners(NamedTuple):
    """The four cells around each of M positions, and what sampling a gradient there needs. All (4, M), indices int64."""
    i: torch.Tensor
    j: torch.Tensor
    west: torch.Tensor              # the neighbouring columns and rows, clamped at the mesh edge
    east: torch.Tensor
    south: torch.Tensor
    north: torch.Tensor
    weight_x: torch.Tensor          # cloud-in-cell weight of each cell's difference west - east, and south - north;
    weight_y: torch.Tensor          # double on the first and last cell, where it spans one cell instead of two


def cic_corners(positions: torch.Tensor, cell_size: float, grid_w: int, grid_h: int) -> Corners:
    """
    The Corners of (M, 2) positions, clamped at the mesh edge exactly like the deposit and gather of both kernel backends
    (within the outer half cell all the weight goes to the edge cell).
    """
    x = (positions[:, 0] / cell_size - 0.5).clamp_(0.0, grid_w - 1.0)
    y = (positions[:, 1] / cell_size - 0.5).clamp_(0.0, grid_h - 1.0)
    i0, j0 = x.long(), y.long()
    i1, j1 = (i0 + 1).clamp_(max=grid_w - 1), (j0 + 1).clamp_(max=grid_h - 1)
    wx1, wy1 = x - i0, y - j0
    wx0, wy0 = 1.0 - wx1, 1.0 - wy1
    i, j = torch.stack((i0, i1, i0, i1)), torch.stack((j0, j0, j1, j1))
    weight = torch.stack((wx0 * wy0, wx1 * wy0, wx0 * wy1, wx1 * wy1))
    west, east = (i - 1).clamp_(min=0), (i + 1).clamp_(max=grid_w - 1)
    south, north = (j - 1).clamp_(min=0), (j + 1).clamp_(max=grid_h - 1)
    return Corners(i, j, west, east, south, north, weight * (2.0 / (east - west)), weight * (2.0 / (north - south)))


def _neighbours(grid, corners):
    """The grid's values west, east, south and north of every corner cell."""
    i, j = corners.i, corners.j
    return grid[j, corners.west], grid[j, corners.east], grid[corners.south, i], grid[corners.north, i]


def sample_gradient(phi: torch.Tensor, corners: Corners) -> tuple[torch.Tensor, torch.Tensor]:
    """
    (x, y) components of -grad(phi) at the positions behind `corners`: what neg_gradient(..., prescaled=True) followed
    by a bilinear gather gives, without building the two gradient grids. phi is prescaled by 1 / (2 * cell_size).
    """
    west, east, south, north = _neighbours(phi, corners)
    return ((west - east) * corners.weight_x).sum(dim=0), ((south - north) * corners.weight_y).sum(dim=0)


def pressure_acceleration(gas: Gas, cell_size: float, out_x: torch.Tensor,
                          out_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Writes the acceleration -grad(P) / rho of a kernels.interface.Gas into out_x / out_y (as for neg_gradient)."""
    rho = gas.density
    p = rho if gas.gamma == 1.0 else rho ** gas.gamma          # no pow pass when isothermal (AUDIT §8 F22)
    # Differences of P / strength; strength / (2 dx) rides on the division by rho
    neg_gradient(p, out_x, out_y, cell_size, prescaled=True)
    divisor = rho.clamp(min=gas.floor).mul_(2.0 * cell_size / gas.strength)
    return out_x.div_(divisor), out_y.div_(divisor)


def sample_pressure(gas: Gas, corners: Corners, cell_size: float) -> tuple[torch.Tensor, torch.Tensor]:
    """The (x, y) components of pressure_acceleration at the positions behind `corners`, without the grids."""
    west, east, south, north = _neighbours(gas.density, corners)
    if gas.gamma != 1.0:
        west, east, south, north = (rho ** gas.gamma for rho in (west, east, south, north))
    scale = gas.strength / (2.0 * cell_size) / gas.density[corners.j, corners.i].clamp_(min=gas.floor)
    return (((west - east) * corners.weight_x * scale).sum(dim=0),
            ((south - north) * corners.weight_y * scale).sum(dim=0))


def gaussian_weights(sigma_cells: float, device: torch.device) -> torch.Tensor:
    """Normalised (2 r + 1,) weights of a Gaussian with standard deviation sigma_cells, cut at r = ceil(4 sigma).
    Computed on the device: an upload would wait for the GPU, in every frame in which the softening slider moves."""
    r = math.ceil(4.0 * sigma_cells)
    x = torch.arange(-r, r + 1, dtype=torch.float64, device=device)
    w = torch.exp(-0.5 * (x / sigma_cells) ** 2)
    return (w / w.sum()).to(torch.float32)


def gaussian_smooth(grid: torch.Tensor, weights: torch.Tensor) -> torch.Tensor:
    """
    Separable smoothing of an (H, W) grid with symmetric 1D weights, as if the grid were surrounded by zeros (open
    boundary: nothing wraps or leaks across an edge). Non-negative weights keep a non-negative grid non-negative.
    Each pass treats its lines as a batch of 1D signals: 2.3 / 2.9 / 4.5 ms in total at 8192^2 for sigma 1.5 / 4 / 10
    cells on an RTX 5090, against 2.4 / 4.6 / 9.6 ms with conv2d. Columns first, so the result is row-major.
    """
    kernel, pad = weights.view(1, 1, -1), len(weights) // 2
    columns = torch.nn.functional.conv1d(grid.t()[:, None], kernel, padding=pad)[:, 0]
    return torch.nn.functional.conv1d(columns.t()[:, None], kernel, padding=pad)[:, 0]
