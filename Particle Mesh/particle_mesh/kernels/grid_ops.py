"""
Grid-level operations shared by the kernels, the field solver and the pressure model (pure PyTorch, any device).
"""
import math
from typing import NamedTuple

import torch

from particle_mesh.kernels.interface import Gas

# See smoothing_stride. Measured at 8192^2 (rms difference of the pressure acceleration at 1M, 16M and 100M particles,
# whichever is largest): 3.7 % at 2.0, 2.8 % at 2.38 (one case of 3.1), 1 % at 3.75
MIN_COARSE_SIGMA = 2.3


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


def own_block_count(counts: torch.Tensor, size: int) -> torch.Tensor:
    """How many particles share a particle's own block of size x size cells, itself included, on average: sum(c^2) / sum(c)
    over the blocks' counts c, and 0 on an empty grid. counts: particles per cell."""
    c = block_sums(counts, size)
    return (c * c).sum() / c.sum().clamp(min=1.0)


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


def pressure_of(gas: Gas, rho: torch.Tensor) -> torch.Tensor:
    """P / strength of a Gas at the densities rho: rho itself if it is isothermal."""
    if gas.gamma == 1.0:                    # no pow pass when isothermal (AUDIT §8 F22)
        return rho
    return rho * (rho / gas.reference).pow_(gas.gamma - 1.0).clamp_(max=gas.cap)


def pressure_acceleration(gas: Gas, out_x: torch.Tensor, out_y: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Writes the acceleration -grad(P) / rho of a kernels.interface.Gas into out_x / out_y (as for neg_gradient), which
    have the shape of its density."""
    # Differences of P / strength; strength / (2 dx) rides on the division by rho
    neg_gradient(pressure_of(gas, gas.density), out_x, out_y, gas.cell_size, prescaled=True)
    divisor = gas.density.clamp(min=gas.floor).mul_(2.0 * gas.cell_size / gas.strength)
    return out_x.div_(divisor), out_y.div_(divisor)


def sample_pressure(gas: Gas, corners: Corners) -> tuple[torch.Tensor, torch.Tensor]:
    """The (x, y) components of pressure_acceleration at the positions behind `corners`, which are those of the gas's own
    grid, without building the two grids."""
    west, east, south, north = (pressure_of(gas, rho) for rho in _neighbours(gas.density, corners))
    scale = gas.strength / (2.0 * gas.cell_size) / gas.density[corners.j, corners.i].clamp_(min=gas.floor)
    return (((west - east) * corners.weight_x * scale).sum(dim=0),
            ((south - north) * corners.weight_y * scale).sum(dim=0))


def smoothing_stride(sigma_cells: float, grid_w: int, grid_h: int) -> int:
    """How many cells of the mesh a cell of the smoothed density may span: 1, 2 or 4. With at least MIN_COARSE_SIGMA of
    its cells per standard deviation, the pressure acceleration is within 3 % (rms) of the one on the full mesh."""
    return next((m for m in (4, 2) if sigma_cells >= MIN_COARSE_SIGMA * m and grid_w % m == grid_h % m == 0), 1)


def gaussian_weights(sigma_cells: float, device: torch.device, stride: int = 1) -> torch.Tensor:
    """
    Normalised weights of a Gaussian with standard deviation sigma_cells, cut at 4 of them, for smoothing onto a grid of
    every stride-th cell (kernels.smooth). Taking differences over two cells of a coarse grid smooths as well, by a
    variance of stride^2 / 3, so the Gaussian is narrower by what that is more than on the full grid: without that the
    pressure was off by 2 to 3 times as much.
    Computed on the device: an upload would wait for the GPU, in every frame in which the smoothing length changes.
    """
    sigma = math.sqrt(sigma_cells ** 2 - (stride ** 2 - 1) / 3.0)
    count = 2 * math.ceil(4.0 * sigma) + stride % 2         # centred on a cell, or between two for an even stride
    x = torch.arange(count, dtype=torch.float64, device=device) - (count - 1) / 2
    w = torch.exp(-0.5 * (x / sigma) ** 2)
    return (w / w.sum()).to(torch.float32)


def gaussian_smooth(grid: torch.Tensor, weights: torch.Tensor, stride: int = 1) -> torch.Tensor:
    """
    Separable smoothing of an (H, W) grid, or of several at once (n, H, W), with symmetric 1D weights, as if the grid were
    surrounded by zeros (open boundary: nothing wraps or leaks across an edge), onto (H // stride, W // stride) cells.
    Non-negative weights keep a non-negative grid non-negative.
    Each pass treats its lines as a batch of 1D signals: 2.3 / 2.9 / 4.5 ms in total at 8192^2 for sigma 1.5 / 4 / 10
    cells on an RTX 5090, against 2.4 / 4.6 / 9.6 ms with conv2d. Columns first, so the result is row-major.
    """
    kernel, pad = weights.view(1, 1, -1), (len(weights) - stride) // 2
    for _ in range(2):          # along the last axis but one, which becomes the last: twice gives the old order again
        lines = grid.mT
        smooth = torch.nn.functional.conv1d(lines.reshape(-1, 1, lines.shape[-1]), kernel, stride=stride, padding=pad)
        grid = smooth.view(*lines.shape[:-1], -1)
    return grid
