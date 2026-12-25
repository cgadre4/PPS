"""
Particle hot paths as Taichi kernels operating directly on PyTorch tensors.

Only used when Taichi can share memory with the torch device (torch CUDA + Taichi CUDA, or torch CPU + Taichi CPU).
On any other pairing (e.g. torch XPU + Taichi Vulkan) Taichi copies every tensor argument to the host and back
on every call, so kernels.py selects kernels_torch instead.

Grid layout: physics grids are (H, W) row-major, indexed [j, i].
"""
import taichi as ti


@ti.func
def _cic_corners(px, py, cell_size, grid_w, grid_h):
    # Clamped CIC (open boundary, isolated solve on the unpadded mesh): identical to the torch backend's
    # edge-replicated halo
    x = ti.max(0.0, ti.min(px / cell_size - 0.5, grid_w - 1.0))
    y = ti.max(0.0, ti.min(py / cell_size - 0.5, grid_h - 1.0))
    fx = ti.floor(x)
    fy = ti.floor(y)
    wx = x - fx
    wy = y - fy
    i0 = ti.cast(fx, ti.i32)
    j0 = ti.cast(fy, ti.i32)
    i1 = ti.min(i0 + 1, grid_w - 1)
    j1 = ti.min(j0 + 1, grid_h - 1)
    return i0, j0, i1, j1, wx, wy


@ti.kernel
def deposit_kernel(
    pos: ti.types.ndarray(), mass: ti.types.ndarray(), density: ti.types.ndarray(),
    num_active: ti.i32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32
):
    for p in range(num_active):
        i0, j0, i1, j1, wx, wy = _cic_corners(pos[p, 0], pos[p, 1], cell_size, grid_w, grid_h)
        m = ti.cast(mass[p], ti.f32)
        ti.atomic_add(density[j0, i0], m * (1.0 - wx) * (1.0 - wy))
        ti.atomic_add(density[j0, i1], m * wx * (1.0 - wy))
        ti.atomic_add(density[j1, i0], m * (1.0 - wx) * wy)
        ti.atomic_add(density[j1, i1], m * wx * wy)


@ti.kernel
def gather_integrate_kernel(
    pos: ti.types.ndarray(), vel: ti.types.ndarray(), mass: ti.types.ndarray(),
    force_x: ti.types.ndarray(), force_y: ti.types.ndarray(),
    accel_x: ti.types.ndarray(), accel_y: ti.types.ndarray(),
    num_active: ti.i32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32, dt: ti.f32, damping: ti.f32,
    use_charge: ti.i32, strength: ti.f32, has_accel: ti.i32,
    uniform_x: ti.f32, uniform_y: ti.f32
):
    for p in range(num_active):
        i0, j0, i1, j1, wx, wy = _cic_corners(pos[p, 0], pos[p, 1], cell_size, grid_w, grid_h)
        w00 = (1.0 - wx) * (1.0 - wy)
        w10 = wx * (1.0 - wy)
        w01 = (1.0 - wx) * wy
        w11 = wx * wy
        fx = force_x[j0, i0] * w00 + force_x[j0, i1] * w10 + force_x[j1, i0] * w01 + force_x[j1, i1] * w11
        fy = force_y[j0, i0] * w00 + force_y[j0, i1] * w10 + force_y[j1, i0] * w01 + force_y[j1, i1] * w11

        # The grids hold the field per unit strength. Coulomb: it is a charge potential, so the force also scales
        # with the particle's own charge (+/-1)
        q = strength
        if use_charge != 0:
            q *= ti.cast(mass[p], ti.f32)
        fx *= q
        fy *= q
        # Extra acceleration that depends on neither (gas pressure)
        if has_accel != 0:
            fx += accel_x[j0, i0] * w00 + accel_x[j0, i1] * w10 + accel_x[j1, i0] * w01 + accel_x[j1, i1] * w11
            fy += accel_y[j0, i0] * w00 + accel_y[j0, i1] * w10 + accel_y[j1, i0] * w01 + accel_y[j1, i1] * w11
        # Uniform gravity, folded into the kick
        fx += uniform_x
        fy += uniform_y

        vel[p, 0] = (vel[p, 0] + fx * dt) * damping
        vel[p, 1] = (vel[p, 1] + fy * dt) * damping
        pos[p, 0] += vel[p, 0] * dt
        pos[p, 1] += vel[p, 1] * dt


@ti.kernel
def nbody_accel_kernel(
    pos: ti.types.ndarray(), mass: ti.types.ndarray(), acc: ti.types.ndarray(), num_active: ti.i32,
    kind: ti.template(), strength: ti.f32, spring_k_over_n: ti.f32, epsilon: ti.f32, sigma: ti.f32,
    soft2: ti.f32, inv_range: ti.f32, screened: ti.template()
):
    """
    Exact pairwise accelerations, one thread per target particle, same force laws as nbody_solver's torch path
    (kind: 0 gravity, 1 Coulomb, 2 harmonic, 3 Lennard-Jones). Fused: no N x N temporaries at all.
    The self term needs no special case: its displacement is exactly 0 and every force is softened/clamped.
    kind and screened (inv_range > 0) are compile-time constants: one specialised kernel per
    combination, with no per-pair branches, no exp when unscreened (the default), one rsqrt and no divisions.
    """
    for i in range(num_active):
        xi = pos[i, 0]
        yi = pos[i, 1]
        ax = 0.0
        ay = 0.0
        for j in range(num_active):
            dx = pos[j, 0] - xi
            dy = pos[j, 1] - yi
            r2 = dx * dx + dy * dy + soft2
            inv_r = ti.rsqrt(r2)
            screen = 1.0
            if ti.static(screened):
                screen = ti.exp(-(r2 * inv_r) * inv_range)
            mj = ti.cast(mass[j], ti.f32)
            f = 0.0
            if ti.static(kind == 0):
                f = strength * mj * screen * inv_r * inv_r
            elif ti.static(kind == 1):
                f = -strength * mj * screen * inv_r * inv_r
            elif ti.static(kind == 2):
                f = spring_k_over_n * mj * screen
            else:
                s = sigma * inv_r
                s6 = s * s * s * s * s * s
                # Repulsive -dV/dr (clamped): pushes the target away from the source, along -(dx, dy)
                force_mag = ti.min(ti.max(24.0 * epsilon * inv_r * (2.0 * s6 * s6 - s6), -500000.0), 500000.0)
                f = -force_mag * inv_r * mj * screen
            ax += f * dx
            ay += f * dy
        if ti.static(kind == 1):
            q = ti.cast(mass[i], ti.f32)
            ax *= q
            ay *= q
        acc[i, 0] = ax
        acc[i, 1] = ay


@ti.kernel
def splat_view_kernel(
    pos: ti.types.ndarray(), out: ti.types.ndarray(), num_active: ti.i32,
    cam_x: ti.f32, cam_y: ti.f32, scale: ti.f32, view_w: ti.i32, view_h: ti.i32
):
    for p in range(num_active):
        gx = ti.floor((pos[p, 0] - cam_x) * scale)
        gy = ti.floor((pos[p, 1] - cam_y) * scale)
        if 0 <= gx < view_w and 0 <= gy < view_h:
            # out is (view_w, view_h) int32, x-major (GGUI [x, y] layout), like kernels_torch.splat_view
            ti.atomic_add(out[ti.cast(gx, ti.i32), ti.cast(gy, ti.i32)], 1)
