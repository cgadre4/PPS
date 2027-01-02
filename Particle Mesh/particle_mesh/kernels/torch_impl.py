"""
Particle hot paths in pure PyTorch.

Runs on any torch device (Intel XPU, CUDA, CPU) with no host copies, so it is the backend used whenever Taichi
cannot share memory with the torch device (e.g. torch on XPU + Taichi on Vulkan). Every function is a plain
tensor-in / tensor-out op; those that need scratch memory are given the backend's Buffers.

Cloud-in-cell (CIC) assignment and interpolation use PyTorch's fused bilinear sampler (AUDIT §8 F02):
  - gather  = torch.nn.functional.grid_sample (bilinear, align_corners=False), which on a cell-centred grid is
              exactly CIC interpolation;
  - deposit = aten::grid_sampler_2d_backward with the particle masses as the incoming gradient, which scatters
              each mass to the 4 surrounding cells with the same bilinear weights, i.e. exactly CIC assignment.
Both work on a one-cell-padded grid (H+2, W+2) whose halo replicates the edge (deposit folds it back onto the edge
cells, gather sees edge copies), which equals the clamped CIC of the open boundary.
Measured on the Arc B390: stencil + deposit + gather 6.5 -> 1.9 ms at 1M particles, 24.6 -> 6.3 ms at 4M.

Grid layout: physics grids are (H, W) row-major, indexed [j, i]; flat index = j * W + i.
"""
import math

import torch

from particle_mesh.kernels.interface import (
    BODIES,
    CARRY,
    GOLDEN,
    HELD,
    LATTICE_MARGIN,
    LEAST,
    LET_GO,
    NO_FORCE,
    PACK,
    ROW_HEIGHT,
    TAKE,
    ToolForce,
    apply_tool,
    held,
)
from particle_mesh.runtime.device import const_tensor as _const

# Particles per chunk of mark_occupied (bounds the temporaries, int64 indices among them)
_MARK_CHUNK = 1 << 22


class Buffers:
    """Persistent scratch buffers (zero-initialised once), reused every step. Each backend has its own, so they go when
    its engine does."""

    def __init__(self):
        self._tensors = {}

    def get(self, name: str, shape: tuple[int, ...], device: torch.device) -> torch.Tensor:
        key = (name, tuple(shape), str(device))
        if key not in self._tensors:
            self._tensors[key] = torch.zeros(shape, device=device)
        return self._tensors[key]

    def force_grids(self, grid_h: int, grid_w: int, device: torch.device,
                    name: str = "forces") -> tuple[torch.Tensor, torch.Tensor]:
        """(x, y) grids to write the accelerations of the field ("forces") or of the gas pressure ("accel") into:
        interiors of one (2, H+2, W+2) padded buffer, so the gather only has to refresh its thin halo, without a copy."""
        buf = self.get(name, (1, 2, grid_h + 2, grid_w + 2), device)
        return buf[0, 0, 1:-1, 1:-1], buf[0, 1, 1:-1, 1:-1]

    def padded_pair(self, name: str, gx: torch.Tensor, gy: torch.Tensor) -> torch.Tensor:
        """(1, 2, H+2, W+2) padded buffer holding gx/gy with a refreshed halo. Zero-copy when gx/gy already are the
        interiors returned by force_grids()."""
        h, w = gx.shape
        buf = self.get(name, (1, 2, h + 2, w + 2), gx.device)
        if gx.data_ptr() != buf[0, 0, 1:-1, 1:-1].data_ptr():
            buf[0, 0, 1:-1, 1:-1] = gx
            buf[0, 1, 1:-1, 1:-1] = gy
        _fill_halo(buf)
        return buf


class CICStencil:
    """grid_sample coordinates (1, 1, N, 2) of the particles on the padded physics grid. Built once per step and
    shared by the deposit and the force gather of that step."""
    __slots__ = ("grid", "grid_w", "grid_h")

    def __init__(self, grid: torch.Tensor, grid_w: int, grid_h: int):
        self.grid = grid
        self.grid_w = grid_w
        self.grid_h = grid_h


def cic_stencil(pos: torch.Tensor, num_active: int, cell_size: float, grid_w: int, grid_h: int) -> CICStencil:
    """Normalised sampler coordinates on the (H+2, W+2) padded grid: padded cell index xp = x / cell_size + 0.5,
    and grid_sample's align_corners=False convention u = (2 * xp + 1) / (W + 2) - 1. One fused multiply-add."""
    wp, hp = grid_w + 2, grid_h + 2
    a = _const((2.0 / (cell_size * wp), 2.0 / (cell_size * hp)), pos.device, pos.dtype)
    b = _const((2.0 / wp - 1.0, 2.0 / hp - 1.0), pos.device, pos.dtype)
    grid = torch.addcmul(b, pos[:num_active], a).view(1, 1, num_active, 2)
    return CICStencil(grid, grid_w, grid_h)


def _fold_halo(padded):
    """Fold the one-cell halo of a deposited (H+2, W+2) grid back onto the edge cells (clamped CIC). Rows first
    (full width), then columns, so corners land correctly. Returns the (H, W) interior view."""
    h, w = padded.shape[0] - 2, padded.shape[1] - 2
    padded[1, :] += padded[0, :]
    padded[h, :] += padded[h + 1, :]
    padded[:, 1] += padded[:, 0]
    padded[:, w] += padded[:, w + 1]
    return padded[1:h + 1, 1:w + 1]


def deposit(buffers: Buffers, stencil: CICStencil, mass: torch.Tensor, num_active: int, density: torch.Tensor) -> None:
    """CIC-scatter particle masses onto `density[:, :W]`, overwriting it. density is (H, W) or a wider (H, >= W)
    buffer; columns >= W are left untouched."""
    h, w = stencil.grid_h, stencil.grid_w
    weights = mass[:num_active].to(torch.float32).view(1, 1, 1, num_active)
    zeros = buffers.get("deposit_input", (1, 1, h + 2, w + 2), density.device)   # shape carrier; never written
    padded, _ = torch.ops.aten.grid_sampler_2d_backward(
        weights, zeros, stencil.grid, 0, 1, False, [True, False])          # bilinear, border, align_corners=False
    density[:, :w].copy_(_fold_halo(padded[0, 0]))


def _fill_halo(buf):
    """Refresh the halo of a (1, C, H+2, W+2) buffer from its interior, replicating the edge."""
    h, w = buf.shape[2] - 2, buf.shape[3] - 2
    buf[:, :, 0, 1:-1] = buf[:, :, 1, 1:-1]
    buf[:, :, h + 1, 1:-1] = buf[:, :, h, 1:-1]
    buf[:, :, :, 0] = buf[:, :, :, 1]
    buf[:, :, :, w + 1] = buf[:, :, :, w]


def _gather(buf, stencil):
    """Bilinear (CIC) interpolation of a (1, 2, H+2, W+2) buffer at the particles -> (2, N)."""
    return torch.nn.functional.grid_sample(buf, stencil.grid, mode='bilinear', padding_mode='border',
                                           align_corners=False)[0, :, 0, :]


def gather_integrate(buffers: Buffers, stencil: CICStencil, pos: torch.Tensor, vel: torch.Tensor, mass: torch.Tensor,
                     num_active: int, force_x: torch.Tensor, force_y: torch.Tensor, dt: float, damping: float,
                     use_charge: bool, strength: float,
                     pressure: tuple[torch.Tensor, torch.Tensor, CICStencil] | None = None,
                     uniform_accel: tuple[float, float] = (0.0, 0.0), tool: ToolForce = NO_FORCE) -> None:
    """Interpolate forces at the particles, kick and drift (semi-implicit Euler), in place.
    force_x/force_y are scaled by `strength` and, with use_charge, by each particle's +/-1 charge. pressure (the x and y
    accelerations of the gas on a grid of its own, and the particles' stencil there) and uniform_accel (uniform gravity)
    are added without those factors. tool: what is held under the cursor."""
    p = pos[:num_active]
    v = vel[:num_active]
    acc = _gather(buffers.padded_pair("forces", force_x, force_y), stencil)
    if use_charge:
        acc = acc * mass[:num_active].to(acc.dtype)
    v.add_(acc.t(), alpha=dt * strength)
    if pressure is not None:
        accel_x, accel_y, gas_stencil = pressure
        v.add_(_gather(buffers.padded_pair("accel", accel_x, accel_y), gas_stencil).t(), alpha=dt)
    if uniform_accel[0] != 0.0 or uniform_accel[1] != 0.0:
        for axis, accel in enumerate(uniform_accel):        # as numbers: a small tensor would have to be uploaded
            v[:, axis].add_(accel * dt)
    v.mul_(damping)
    if tool is not NO_FORCE:
        apply_tool(p, v, tool, dt)
    p.add_(v, alpha=dt)


def hold(pos: torch.Tensor, vel: torch.Tensor, what: int, x: float, y: float, radius: float) -> None:
    """interface.ParticleKernels.hold, for (n, 2) tensors in place."""
    if what == TAKE:
        dx, dy = pos[:, 0] - x, pos[:, 1] - y
        taken = (dx * dx + dy * dy <= radius * radius) & (vel.abs() < HELD).all(dim=1)
        vx = torch.where(vel[:, 0].abs() < LEAST, LEAST, vel[:, 0])
        vel.copy_(torch.where(taken[:, None], torch.stack((vx, vel[:, 1]), dim=1) * PACK, vel))
        return
    those = held(vel, HELD)
    if what == CARRY:
        for axis, way in enumerate((x, y)):         # as numbers: a small tensor would have to be uploaded
            pos[:, axis].add_(those, alpha=way)
    elif what == LET_GO:
        vel.copy_(torch.where(those[:, None], vel / PACK * x, vel))
    else:
        for axis, speed in enumerate((x, y)):
            vel[:, axis].masked_fill_(those, speed)


def splat_view(pos: torch.Tensor, num_active: int, cam_x: float, cam_y: float, scale: float, view_w: int,
               view_h: int) -> torch.Tensor:
    """
    Count particles per viewport render cell. Returns integer counts, shape (view_w, view_h): x-major, i.e. GGUI's
    [x, y] image layout, so the renderer needs no transpose.

    Cell indices are shifted by one and clamped into a one-cell border ring around the view; off-screen particles
    land on the ring, which is dropped. That needs no bool masks or torch.where, and spreads off-screen hits over
    the ring's ~2*(W+H) cells instead of one hot bin.
    """
    counts = torch.bincount(_ringed_cells(pos[:num_active], cam_x, cam_y, scale, view_w, view_h),
                            minlength=(view_w + 2) * (view_h + 2))
    return counts.view(view_w + 2, view_h + 2)[1:-1, 1:-1]


def _ringed_cells(p, cam_x, cam_y, scale, view_w, view_h):
    """The flat index of each particle's cell in a view with a ring of one cell around it."""
    gx = (p[:, 0] - cam_x).mul_(scale).floor_().add_(1.0).clamp_(0.0, view_w + 1.0)
    gy = (p[:, 1] - cam_y).mul_(scale).floor_().add_(1.0).clamp_(0.0, view_h + 1.0)
    return gx.mul_(view_h + 2).add_(gy).to(torch.int64)        # exact in float32 below 2^24 cells


def _directions_of_bodies(ties):
    """[x, y] for the sums "body": see interface.BODIES."""
    body = ties[:, 0] >> 1
    angle = ((body & BODIES) * GOLDEN & 0xFFFF).float() * (2.0 * math.pi / 65536.0)
    return [angle.cos() * (body != 0), angle.sin() * (body != 0)]


def splat_sums(pos: torch.Tensor, vel: torch.Tensor, own: torch.Tensor | None, num_active: int, cam_x: float, cam_y: float,
               scale: float, view_w: int, view_h: int, what: str, stride: int = 1) -> torch.Tensor:
    """interface.ParticleKernels.splat_sums, in the layout of splat_view. own: the masses, or the ties for "body", if any."""
    some = slice(0, num_active, stride)
    v = vel[some]
    cells = _ringed_cells(pos[some], cam_x, cam_y, scale, view_w, view_h)
    terms = {"speed": lambda: [v.norm(dim=1)], "velocity": lambda: [v[:, 0], v[:, 1]],
             "spread": lambda: [v[:, 0], v[:, 1], (v * v).sum(dim=1)], "charge": lambda: [own[some].float()],
             "body": lambda: [torch.zeros_like(v[:, 0])] * 2 if own is None else _directions_of_bodies(own[some])}[what]()
    sums = torch.zeros((len(terms) + 1, (view_w + 2) * (view_h + 2)), device=pos.device)
    for channel, term in zip(sums, [*terms, torch.ones_like(cells, dtype=torch.float32)], strict=True):
        channel.scatter_add_(0, cells, term)
    return sums.view(-1, view_w + 2, view_h + 2)[:, 1:-1, 1:-1]


def mark_occupied(pos: torch.Tensor, num_active: int, spacing: float, reach: float, occupied: torch.Tensor) -> None:
    """interface.ParticleKernels.mark_occupied: counts the particles that are that close to each site."""
    rows, cols = occupied.shape
    height = spacing * ROW_HEIGHT
    for p in pos[:num_active].split(_MARK_CHUNK):
        v = p[:, 1] / height - 0.5
        for row in (0, 1):
            j = v.floor() + row
            u = p[:, 0] / spacing - LATTICE_MARGIN - 0.5 * j.remainder(2.0)
            for column in (0, 1):
                i = u.floor() + column
                near = ((u - i) * spacing) ** 2 + ((v - j) * height) ** 2 < reach * reach
                near &= (i >= 0) & (i < cols) & (j >= 0) & (j < rows)
                site = j.clamp(0, rows - 1).long() * cols + i.clamp(0, cols - 1).long()
                occupied.view(-1).index_add_(0, site, near.to(occupied.dtype))


def sort_keys(pos: torch.Tensor, num_active: int, tile_size: float, tiles_x: int, tiles_y: int) -> torch.Tensor:
    """Row-major tile index of each particle minus 32768, int16 (at most 65536 tiles). This backend never parks
    particles, so no key is reserved for them."""
    tiles = (pos[:num_active] * (1.0 / tile_size)).to(torch.int32).clamp_(min=0)
    tiles = torch.minimum(tiles, _const((tiles_x - 1, tiles_y - 1), pos.device, torch.int32))
    return (tiles[:, 1] * tiles_x + tiles[:, 0] - 32768).to(torch.int16)
