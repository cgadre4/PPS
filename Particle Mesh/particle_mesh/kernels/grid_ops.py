"""
Grid-level operations shared by the kernels, the field solver and the pressure model (pure PyTorch, any device).
"""
import math

import torch


def neg_gradient(src, out_x, out_y, cell_size, prescaled=False):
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


def cic_corners(positions, cell_size, grid_w, grid_h):
    """
    The four cells around each (M, 2) position and the cloud-in-cell weights: (i0, j0, i1, j1, wx, wy), int64 indices.
    Clamped at the mesh edge exactly like the deposit and gather of both kernel backends (within the outer half cell
    all the weight goes to the edge cell).
    """
    x = (positions[:, 0] / cell_size - 0.5).clamp_(0.0, grid_w - 1.0)
    y = (positions[:, 1] / cell_size - 0.5).clamp_(0.0, grid_h - 1.0)
    fx, fy = x.floor(), y.floor()
    i0, j0 = fx.long(), fy.long()
    return i0, j0, (i0 + 1).clamp_(max=grid_w - 1), (j0 + 1).clamp_(max=grid_h - 1), x - fx, y - fy


def _blend(value_at, corners):
    """Bilinear blend of value_at(i, j) over the four corners."""
    i0, j0, i1, j1, wx, wy = corners
    low = torch.lerp(value_at(i0, j0), value_at(i1, j0), wx)
    return torch.lerp(low, torch.lerp(value_at(i0, j1), value_at(i1, j1), wx), wy)


def sample_grid(grid, corners):
    """Bilinear value of an (H, W) grid at the positions behind `corners` (cic_corners)."""
    return _blend(lambda i, j: grid[j, i], corners)


def _edge_factor(index, size):
    """2 on the first and last cell, where the difference is one-sided over one cell instead of two; else 1."""
    return 1.0 + ((index == 0) | (index == size - 1)).float()


def sample_gradient(phi, corners):
    """
    (x, y) components of -grad(phi) at the positions behind `corners`: what neg_gradient(..., prescaled=True) followed
    by sample_grid gives, without building the two gradient grids. phi is prescaled by 1 / (2 * cell_size).
    """
    h, w = phi.shape

    def grad_x(i, j):
        return (phi[j, (i - 1).clamp_(min=0)] - phi[j, (i + 1).clamp_(max=w - 1)]) * _edge_factor(i, w)

    def grad_y(i, j):
        return (phi[(j - 1).clamp_(min=0), i] - phi[(j + 1).clamp_(max=h - 1), i]) * _edge_factor(j, h)

    return _blend(grad_x, corners), _blend(grad_y, corners)


def gaussian_weights(sigma_cells, device):
    """Normalised (2 r + 1,) weights of a Gaussian with standard deviation sigma_cells, cut at r = ceil(4 sigma)."""
    r = math.ceil(4.0 * sigma_cells)
    x = torch.arange(-r, r + 1, dtype=torch.float64)
    w = torch.exp(-0.5 * (x / sigma_cells) ** 2)
    return (w / w.sum()).to(device=device, dtype=torch.float32)


def gaussian_smooth(grid, weights):
    """
    Separable smoothing of an (H, W) grid with symmetric 1D weights, as if the grid were surrounded by zeros (open
    boundary: nothing wraps or leaks across an edge). Non-negative weights keep a non-negative grid non-negative.
    Each pass treats its lines as a batch of 1D signals: 2.3 / 2.9 / 4.5 ms in total at 8192^2 for sigma 1.5 / 4 / 10
    cells on an RTX 5090, against 2.4 / 4.6 / 9.6 ms with conv2d. Columns first, so the result is row-major.
    """
    kernel, pad = weights.view(1, 1, -1), len(weights) // 2
    columns = torch.nn.functional.conv1d(grid.t()[:, None], kernel, padding=pad)[:, 0]
    return torch.nn.functional.conv1d(columns.t()[:, None], kernel, padding=pad)[:, 0]
