"""
Particle hot paths as Taichi kernels operating directly on PyTorch tensors.

Only used when Taichi can share memory with the torch device (torch CUDA + Taichi CUDA, or torch CPU + Taichi CPU).
On any other pairing (e.g. torch XPU + Taichi Vulkan) Taichi copies every tensor argument to the host and back
on every call, so kernels.make_backend selects torch_impl instead.

Grid layout: physics grids are (H, W) row-major, indexed [j, i]. Particles whose x is below ALIVE_MIN are parked (see
kernels.interface) and skipped everywhere.

The PM step is one pass over the particles (advance_kernel / advance_local_kernel): gather from the potential, kick,
drift, park escapes, deposit for the next field solve, splat for the frame.
"""
import taichi as ti

from particle_mesh.kernels.interface import ALIVE_MIN, LATTICE_MARGIN, LJ_CORE, PARKED, PARKED_KEY, ROW_HEIGHT, SUMS

ndarray = ti.types.ndarray
GRAVITY, COULOMB, HARMONIC, LENNARD_JONES = range(4)        # `kind` of nbody_accel_kernel: Potential.taichi_kind
SPEED, VELOCITY, SPREAD, CHARGE = range(len(SUMS))         # `what` of splat_sums_kernel: the places in SUMS

# Block-local deposit, for CUDA and particles sorted by tiles of at most MAX_LOCAL_TILE cells: BLOCK consecutive
# particles sum their deposit into a patch of SIDE x SIDE cells in shared memory, in fixed point, and add every touched
# cell to the grid once. The patch is the sort tile of the block's middle particle plus a margin of 8 cells or more, moved
# by as many cells as that particle moves in the step (the others have about its velocity). Particles outside it use
# global atomics, so a stale sort costs time, never accuracy.
BLOCK = 512
SIDE = 48
MAX_LOCAL_TILE = 32
# Unit of the patch's fixed-point sums. Even a whole block in one cell cannot overflow while |mass| <= 3
# (512 * 3 * 2^20 < 2^31); masses and charges are +/-1.
FIXED_ONE = float(1 << 20)


@ti.func
def _cic_corners(px, py, inv_cell, grid_w, grid_h):
    # Clamped CIC (open boundary, isolated solve on the unpadded mesh): identical to the torch backend's
    # edge-replicated halo
    x = ti.max(0.0, ti.min(px * inv_cell - 0.5, grid_w - 1.0))
    y = ti.max(0.0, ti.min(py * inv_cell - 0.5, grid_h - 1.0))
    fx = ti.floor(x)
    fy = ti.floor(y)
    wx = x - fx
    wy = y - fy
    i0 = ti.cast(fx, ti.i32)
    j0 = ti.cast(fy, ti.i32)
    i1 = ti.min(i0 + 1, grid_w - 1)
    j1 = ti.min(j0 + 1, grid_h - 1)
    return i0, j0, i1, j1, wx, wy


@ti.func
def _edge_factor(i, size):
    # The difference at the first and the last cell is one-sided, over one cell instead of two, so it counts twice
    return ti.select(i == 0 or i == size - 1, 2.0, 1.0)


@ti.func
def _corner_weights(wx, wy):
    return (1.0 - wx) * (1.0 - wy), wx * (1.0 - wy), (1.0 - wx) * wy, wx * wy


@ti.func
def _weighted_gradient(f: ti.template(), i0, j0, i1, j1, w00, w10, w01, w11, grid_w, grid_h):
    # The sum over the four corner cells of weight * -grad(f), prescaled by 1 / (2 dx)
    west = ti.max(i0 - 1, 0)
    east = ti.min(i1 + 1, grid_w - 1)
    south = ti.max(j0 - 1, 0)
    north = ti.min(j1 + 1, grid_h - 1)
    f00 = f[j0, i0]
    f10 = f[j0, i1]
    f01 = f[j1, i0]
    f11 = f[j1, i1]
    gx = (_edge_factor(i0, grid_w) * ((f[j0, west] - f10) * w00 + (f[j1, west] - f11) * w01)
          + _edge_factor(i1, grid_w) * ((f00 - f[j0, east]) * w10 + (f01 - f[j1, east]) * w11))
    gy = (_edge_factor(j0, grid_h) * ((f[south, i0] - f01) * w00 + (f[south, i1] - f11) * w10)
          + _edge_factor(j1, grid_h) * ((f00 - f[north, i0]) * w01 + (f10 - f[north, i1]) * w11))
    return gx, gy


@ti.func
def _gradient_at(phi: ti.template(), i0, j0, i1, j1, wx, wy, grid_w, grid_h):
    # CIC gather of -grad(phi) for a prescaled phi: neg_gradient and a bilinear gather in one, without gradient grids
    w00, w10, w01, w11 = _corner_weights(wx, wy)
    return _weighted_gradient(phi, i0, j0, i1, j1, w00, w10, w01, w11, grid_w, grid_h)


@ti.func
def _pressure_at(rho: ti.template(), pressure: ti.template(), x, y, gas_w, gas_h, inv_cell, scale, floor):
    # CIC gather of -grad(P) / rho at (x, y), where the gas has its own grid of gas_w x gas_h cells, pressure is
    # P / strength and scale is strength / (2 dx) (interface.Gas): grid_ops.pressure_acceleration and a bilinear gather in
    # one. Each corner cell divides by its own rho, so that goes into the corner's weight.
    i0, j0, i1, j1, wx, wy = _cic_corners(x, y, inv_cell, gas_w, gas_h)
    w00, w10, w01, w11 = _corner_weights(wx, wy)
    w00 *= scale / ti.max(rho[j0, i0], floor)
    w10 *= scale / ti.max(rho[j0, i1], floor)
    w01 *= scale / ti.max(rho[j1, i0], floor)
    w11 *= scale / ti.max(rho[j1, i1], floor)
    return _weighted_gradient(pressure, i0, j0, i1, j1, w00, w10, w01, w11, gas_w, gas_h)


@ti.func
def _add_to_grid(density: ti.template(), m, i0, j0, i1, j1, wx, wy):
    ti.atomic_add(density[j0, i0], m * (1.0 - wx) * (1.0 - wy))
    ti.atomic_add(density[j0, i1], m * wx * (1.0 - wy))
    ti.atomic_add(density[j1, i0], m * (1.0 - wx) * wy)
    ti.atomic_add(density[j1, i1], m * wx * wy)


@ti.func
def _to_fixed(v):
    # floor, not a plain cast, which would round negative charges towards zero
    return ti.cast(ti.floor(v * FIXED_ONE + 0.5), ti.i32)


@ti.func
def _middle(p, n):
    # The particle in the middle of thread p's block
    return ti.min(p - (p & (BLOCK - 1)) + BLOCK // 2, n - 1)


@ti.func
def _patch_origin(pos: ti.template(), p, n, inv_cell, tile):
    # Cell (0, 0) of the patch of thread p's block. Call it before any thread of the block moves its particle.
    middle = _middle(p, n)
    margin = (SIDE - tile) // 2
    ox = ti.cast(ti.max(pos[middle, 0] * inv_cell, 0.0), ti.i32) // tile * tile - margin
    oy = ti.cast(ti.max(pos[middle, 1] * inv_cell, 0.0), ti.i32) // tile * tile - margin
    return ox, oy


@ti.func
def _patch_share(thread):
    # How many of the patch's cells this thread clears and flushes: thread, thread + BLOCK, ...
    return (SIDE * SIDE + BLOCK - 1 - thread) // BLOCK


@ti.func
def _clear_patch(patch: ti.template(), p):
    thread = p & (BLOCK - 1)
    for k in range(_patch_share(thread)):
        patch[k * BLOCK + thread] = 0


@ti.func
def _add_to_patch(patch: ti.template(), density: ti.template(), ox, oy, m, i0, j0, i1, j1, wx, wy):
    u = i0 - ox
    v = j0 - oy
    if 0 <= u < SIDE - 1 and 0 <= v < SIDE - 1:
        cell = v * SIDE + u
        du = i1 - i0                                # 0 at the clamped far edge
        dv = (j1 - j0) * SIDE
        ti.atomic_add(patch[cell], _to_fixed(m * (1.0 - wx) * (1.0 - wy)))
        ti.atomic_add(patch[cell + du], _to_fixed(m * wx * (1.0 - wy)))
        ti.atomic_add(patch[cell + dv], _to_fixed(m * (1.0 - wx) * wy))
        ti.atomic_add(patch[cell + du + dv], _to_fixed(m * wx * wy))
    else:
        _add_to_grid(density, m, i0, j0, i1, j1, wx, wy)


@ti.func
def _flush_patch(patch: ti.template(), density: ti.template(), ox, oy, p):
    thread = p & (BLOCK - 1)
    for k in range(_patch_share(thread)):
        cell = k * BLOCK + thread
        total = patch[cell]
        if total != 0:                              # only cells of the mesh were ever touched
            ti.atomic_add(density[oy + cell // SIDE, ox + cell % SIDE], total * (1.0 / FIXED_ONE))


@ti.func
def _splat(counts: ti.template(), x, y, cam_x, cam_y, scale, view_w, view_h):
    # counts is (view_w, view_h) int32, x-major (GGUI [x, y] layout), like the torch backend's
    gx = ti.floor((x - cam_x) * scale)
    gy = ti.floor((y - cam_y) * scale)
    if 0 <= gx < view_w and 0 <= gy < view_h:
        ti.atomic_add(counts[ti.cast(gx, ti.i32), ti.cast(gy, ti.i32)], 1)


@ti.func
def _push_particle(p, pos: ti.template(), vel: ti.template(), mass: ti.template(), phi: ti.template(),
                   rho: ti.template(), pressure: ti.template(), escaped: ti.template(), grid_w, grid_h, inv_cell,
                   size_x, size_y, dt, damping, strength, use_charge, uniform_x, uniform_y, gas_w, gas_h, gas_inv_cell,
                   gas_scale, gas_floor, with_gas: ti.template()):
    """Gather, kick and drift particle p. Returns its new (x, y), its mass and whether it is still on the mesh; one that
    leaves (or whose state is not finite) is parked and counted."""
    x = pos[p, 0]
    y = pos[p, 1]
    q = ti.cast(mass[p], ti.f32)
    alive = 0
    if x >= ALIVE_MIN:
        i0, j0, i1, j1, wx, wy = _cic_corners(x, y, inv_cell, grid_w, grid_h)
        ax, ay = _gradient_at(phi, i0, j0, i1, j1, wx, wy, grid_w, grid_h)
        # phi is per unit strength. In Coulomb mode it is a charge potential: the force scales with the own charge too
        f = strength
        if use_charge != 0:
            f *= q
        ax = ax * f + uniform_x
        ay = ay * f + uniform_y
        if ti.static(with_gas):                 # its pressure depends on neither
            px, py = _pressure_at(rho, pressure, x, y, gas_w, gas_h, gas_inv_cell, gas_scale, gas_floor)
            ax += px
            ay += py
        vx = (vel[p, 0] + ax * dt) * damping
        vy = (vel[p, 1] + ay * dt) * damping
        x += vx * dt
        y += vy * dt
        if x >= 0.0 and x < size_x and y >= 0.0 and y < size_y:     # false for NaN
            alive = 1
        else:
            ti.atomic_add(escaped[0], 1)
            x = PARKED
            y = PARKED
            vx = 0.0
            vy = 0.0
        pos[p, 0] = x
        pos[p, 1] = y
        vel[p, 0] = vx
        vel[p, 1] = vy
    return x, y, q, alive


@ti.kernel
def advance_kernel(
    pos: ndarray(), vel: ndarray(), mass: ndarray(), phi: ndarray(), rho: ndarray(), pressure: ndarray(),
    density: ndarray(), escaped: ndarray(), counts: ndarray(),
    n: ti.i32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32, dt: ti.f32, damping: ti.f32, strength: ti.f32,
    use_charge: ti.i32, uniform_x: ti.f32, uniform_y: ti.f32,
    gas_w: ti.i32, gas_h: ti.i32, gas_inv_cell: ti.f32, gas_scale: ti.f32, gas_floor: ti.f32,
    cam_x: ti.f32, cam_y: ti.f32, scale: ti.f32, view_w: ti.i32, view_h: ti.i32,
    with_gas: ti.template(), with_splat: ti.template()
):
    """The fused particle pass on any Taichi arch and in any particle order: every deposit is a global atomic add."""
    inv_cell = 1.0 / cell_size
    for p in range(n):
        x, y, m, alive = _push_particle(
            p, pos, vel, mass, phi, rho, pressure, escaped, grid_w, grid_h, inv_cell, grid_w * cell_size, grid_h * cell_size, dt,
            damping, strength, use_charge, uniform_x, uniform_y, gas_w, gas_h, gas_inv_cell, gas_scale, gas_floor,
            with_gas)
        if alive != 0:
            i0, j0, i1, j1, wx, wy = _cic_corners(x, y, inv_cell, grid_w, grid_h)
            _add_to_grid(density, m, i0, j0, i1, j1, wx, wy)
            if ti.static(with_splat):
                _splat(counts, x, y, cam_x, cam_y, scale, view_w, view_h)


@ti.kernel
def advance_local_kernel(
    pos: ndarray(), vel: ndarray(), mass: ndarray(), phi: ndarray(), rho: ndarray(), pressure: ndarray(),
    density: ndarray(), escaped: ndarray(), counts: ndarray(),
    n: ti.i32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32, dt: ti.f32, damping: ti.f32, strength: ti.f32,
    use_charge: ti.i32, uniform_x: ti.f32, uniform_y: ti.f32,
    gas_w: ti.i32, gas_h: ti.i32, gas_inv_cell: ti.f32, gas_scale: ti.f32, gas_floor: ti.f32,
    cam_x: ti.f32, cam_y: ti.f32, scale: ti.f32, view_w: ti.i32, view_h: ti.i32, tile: ti.i32,
    with_gas: ti.template(), with_splat: ti.template()
):
    """advance_kernel with the block-local deposit (see BLOCK)."""
    inv_cell = 1.0 / cell_size
    ti.loop_config(block_dim=BLOCK)
    for p in range((n + BLOCK - 1) // BLOCK * BLOCK):           # whole blocks: every thread reaches every barrier
        patch = ti.simt.block.SharedArray((SIDE * SIDE,), ti.i32)
        shift = ti.simt.block.SharedArray((2,), ti.i32)         # cells that the middle particle moves
        _clear_patch(patch, p)
        ox, oy = _patch_origin(pos, p, n, inv_cell, tile)
        ti.simt.block.sync()
        x = 0.0
        y = 0.0
        m = 0.0
        alive = 0
        x_before = 0.0
        y_before = 0.0
        if p == _middle(p, n):
            x_before = pos[p, 0]
            y_before = pos[p, 1]
        if p < n:
            x, y, m, alive = _push_particle(
                p, pos, vel, mass, phi, rho, pressure, escaped, grid_w, grid_h, inv_cell, grid_w * cell_size, grid_h * cell_size,
                dt, damping, strength, use_charge, uniform_x, uniform_y, gas_w, gas_h, gas_inv_cell, gas_scale,
                gas_floor, with_gas)
        if p == _middle(p, n):
            shift[0] = 0
            shift[1] = 0
            if alive != 0:
                shift[0] = ti.cast(ti.floor((x - x_before) * inv_cell + 0.5), ti.i32)
                shift[1] = ti.cast(ti.floor((y - y_before) * inv_cell + 0.5), ti.i32)
        ti.simt.block.sync()
        ox += shift[0]
        oy += shift[1]
        if p < n:
            if alive != 0:
                i0, j0, i1, j1, wx, wy = _cic_corners(x, y, inv_cell, grid_w, grid_h)
                _add_to_patch(patch, density, ox, oy, m, i0, j0, i1, j1, wx, wy)
                if ti.static(with_splat):
                    _splat(counts, x, y, cam_x, cam_y, scale, view_w, view_h)
        ti.simt.block.sync()
        _flush_patch(patch, density, ox, oy, p)
        ti.simt.block.sync()


@ti.kernel
def deposit_kernel(
    pos: ndarray(), mass: ndarray(), density: ndarray(), n: ti.i32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32
):
    inv_cell = 1.0 / cell_size
    for p in range(n):
        if pos[p, 0] >= ALIVE_MIN:
            i0, j0, i1, j1, wx, wy = _cic_corners(pos[p, 0], pos[p, 1], inv_cell, grid_w, grid_h)
            _add_to_grid(density, ti.cast(mass[p], ti.f32), i0, j0, i1, j1, wx, wy)


@ti.kernel
def deposit_local_kernel(
    pos: ndarray(), mass: ndarray(), density: ndarray(), n: ti.i32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32,
    tile: ti.i32
):
    """deposit_kernel with the block-local deposit (see BLOCK)."""
    inv_cell = 1.0 / cell_size
    ti.loop_config(block_dim=BLOCK)
    for p in range((n + BLOCK - 1) // BLOCK * BLOCK):           # whole blocks: every thread reaches every barrier
        patch = ti.simt.block.SharedArray((SIDE * SIDE,), ti.i32)
        _clear_patch(patch, p)
        ox, oy = _patch_origin(pos, p, n, inv_cell, tile)
        ti.simt.block.sync()
        if p < n:
            if pos[p, 0] >= ALIVE_MIN:
                i0, j0, i1, j1, wx, wy = _cic_corners(pos[p, 0], pos[p, 1], inv_cell, grid_w, grid_h)
                _add_to_patch(patch, density, ox, oy, ti.cast(mass[p], ti.f32), i0, j0, i1, j1, wx, wy)
        ti.simt.block.sync()
        _flush_patch(patch, density, ox, oy, p)
        ti.simt.block.sync()


@ti.kernel
def park_disk_kernel(
    pos: ndarray(), vel: ndarray(), mass: ndarray(), escaped: ndarray(), density: ndarray(), n: ti.i32, x: ti.f32,
    y: ti.f32, radius: ti.f32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32, subtract: ti.template()
):
    """interface.ParticleKernels.park_disk. subtract: whether there is a density to take the particles out of."""
    inv_cell = 1.0 / cell_size
    for p in range(n):
        dx = pos[p, 0] - x
        dy = pos[p, 1] - y
        if pos[p, 0] >= ALIVE_MIN and dx * dx + dy * dy <= radius * radius:
            ti.atomic_add(escaped[0], 1)
            if ti.static(subtract):
                i0, j0, i1, j1, wx, wy = _cic_corners(pos[p, 0], pos[p, 1], inv_cell, grid_w, grid_h)
                _add_to_grid(density, -ti.cast(mass[p], ti.f32), i0, j0, i1, j1, wx, wy)
            for k in range(2):
                pos[p, k] = PARKED
                vel[p, k] = 0.0


@ti.kernel
def tidy_disk_kernel(
    density: ndarray(), rows: ti.i32, columns: ti.i32, first_row: ti.i32, first_column: ti.i32, x: ti.f32, y: ti.f32,
    inside: ti.f32, lowest: ti.f32
):
    """What is left of a density where park_disk_kernel has subtracted, in a rectangle of cells: exactly 0 within `inside` of
    the point (x, y), and at least `lowest` elsewhere. All in cells, whose centres are at whole numbers."""
    for v, u in ti.ndrange(rows, columns):
        j = first_row + v
        i = first_column + u
        dx = i - x
        dy = j - y
        if inside > 0.0 and dx * dx + dy * dy <= inside * inside:
            density[j, i] = 0.0
        else:
            density[j, i] = ti.max(density[j, i], lowest)


@ti.kernel
def orbit_kernel(
    pos: ndarray(), vel: ndarray(), phi: ndarray(), slots: ndarray(), centres: ndarray(), n: ti.i32, first: ti.i32,
    grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32, strength: ti.f32, centre_x: ti.f32, centre_y: ti.f32,
    vel_mult: ti.f32, drift_x: ti.f32, drift_y: ti.f32, kick: ti.f32, indexed: ti.template()
):
    """interface.ParticleKernels.set_orbits for the particles first, first + 1, ... around one centre, or, if indexed, for
    those in `slots` around one of `centres` each."""
    inv_cell = 1.0 / cell_size
    for k in range(n):
        p = first + k
        cx = centre_x
        cy = centre_y
        if ti.static(indexed):
            p = ti.cast(slots[k, 0], ti.i32)
            cx = centres[k, 0]
            cy = centres[k, 1]
        if p >= 0:
            x = pos[p, 0]
            y = pos[p, 1]
            if x >= ALIVE_MIN:
                i0, j0, i1, j1, wx, wy = _cic_corners(x, y, inv_cell, grid_w, grid_h)
                ax, ay = _gradient_at(phi, i0, j0, i1, j1, wx, wy, grid_w, grid_h)
                ax *= strength
                ay *= strength
                # As physics.spawner.orbital_velocities: a speed of sqrt(r * inward acceleration), along (dy, -dx) / r
                dx = x - cx
                dy = y - cy
                r = ti.max(ti.sqrt(dx * dx + dy * dy), 1e-6)
                turn = ti.sqrt(ti.max(-(ax * dx + ay * dy), 0.0)) * vel_mult / r
                vel[p, 0] = dy * turn + drift_x - kick * ax
                vel[p, 1] = -dx * turn + drift_y - kick * ay


@ti.kernel
def mark_occupied_kernel(pos: ndarray(), occupied: ndarray(), n: ti.i32, rows: ti.i32, cols: ti.i32, spacing: ti.f32,
                         reach: ti.f32):
    """interface.ParticleKernels.mark_occupied. Only the two sites on either side of the particle, in the two rows below and
    above it, can be that close. 0.2 ms for 1M particles on an RTX 5090, 2.7 ms for 100M (torch_impl: 0.9 and 40)."""
    height = spacing * ROW_HEIGHT
    for p in range(n):
        if pos[p, 0] >= ALIVE_MIN:
            v = pos[p, 1] / height - 0.5
            j0 = ti.cast(ti.floor(v), ti.i32)
            for j in range(ti.max(j0, 0), ti.min(j0 + 2, rows)):
                u = pos[p, 0] / spacing - LATTICE_MARGIN - 0.5 * (j & 1)
                i0 = ti.cast(ti.floor(u), ti.i32)
                for i in range(ti.max(i0, 0), ti.min(i0 + 2, cols)):
                    dx = (u - i) * spacing
                    dy = (v - j) * height
                    if dx * dx + dy * dy < reach * reach:
                        occupied[j, i] = 1


@ti.kernel
def smooth_kernel(src: ndarray(), dst: ndarray(), weights: ndarray(), rows: ti.i32, cols: ti.i32, size: ti.i32,
                  taps: ti.i32, stride: ti.i32, along_x: ti.template()):
    """
    One axis of a separable smoothing with `taps` weights, zeros around the grid, onto the centres of every `stride` cells.
    dst is (rows, cols); src has `size` cells along the axis and may be wider than that.
    Both axes together take 1.3 / 2.4 / 4.8 ms at 8192^2 for sigma 1.5 / 4 / 9.5 cells on an RTX 5090, 1.2 / 1.5 ms with
    stride 2 for sigma 5 / 7.5, and 1.0 / 1.1 ms with stride 4 for sigma 9.5 / 12. Block sums before a smoothing of the
    coarse grid cost as much and were 2 to 5 times less accurate.
    """
    for j, i in ti.ndrange(rows, cols):
        total = 0.0
        if ti.static(along_x):
            first = i * stride - (taps - stride) // 2
            for k in range(ti.max(0, -first), ti.min(taps, size - first)):
                total += src[j, first + k] * weights[k]
        else:
            first = j * stride - (taps - stride) // 2
            for k in range(ti.max(0, -first), ti.min(taps, size - first)):
                total += src[first + k, i] * weights[k]
        dst[j, i] = total


@ti.kernel
def sort_keys_kernel(pos: ndarray(), keys: ndarray(), n: ti.i32, inv_tile: ti.f32, tiles_x: ti.i32, tiles_y: ti.i32):
    for p in range(n):
        key = PARKED_KEY
        if pos[p, 0] >= ALIVE_MIN:
            i = ti.min(ti.max(ti.cast(pos[p, 0] * inv_tile, ti.i32), 0), tiles_x - 1)
            j = ti.min(ti.max(ti.cast(pos[p, 1] * inv_tile, ti.i32), 0), tiles_y - 1)
            # The 65536th tile would share PARKED_KEY, and its particles could be cut off with the parked ones (the sort
            # is not stable), so it shares its neighbour's key instead
            key = ti.min(j * tiles_x + i - 32768, PARKED_KEY - 1)
        keys[p] = ti.cast(key, ti.i16)


@ti.kernel
def nbody_accel_kernel(
    pos: ti.types.ndarray(), mass: ti.types.ndarray(), acc: ti.types.ndarray(), num_active: ti.i32,
    strength: ti.f32, sigma: ti.f32, soft2: ti.f32, inv_range: ti.f32,
    kind: ti.template(), charged: ti.template(), screened: ti.template()
):
    """
    Exact pairwise accelerations, one thread per target particle, same force laws as physics.registry.POTENTIALS
    (kind: Potential.taichi_kind; charged: Potential.uses_charge; strength: Potential.strength). Fused: no N x N temporaries
    at all.
    The self term needs no special case: its displacement is exactly 0 and every force is finite there.
    kind, charged and screened (inv_range > 0) are compile-time constants: one specialised kernel per
    combination, with no per-pair branches, no exp when unscreened (the default), one rsqrt and no divisions.
    """
    for i in range(num_active):
        xi = pos[i, 0]
        yi = pos[i, 1]
        max_inv_rf = 1.0 / (LJ_CORE * sigma)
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
            if ti.static(kind == GRAVITY):
                f = strength * mj * screen * inv_r * inv_r
            elif ti.static(kind == COULOMB):
                f = -strength * mj * screen * inv_r * inv_r
            elif ti.static(kind == HARMONIC):
                f = strength * mj * screen
            else:
                ti.static_assert(kind == LENNARD_JONES, "no such force law: see Potential.taichi_kind")
                inv_rf = ti.min(inv_r, max_inv_rf)          # the force stays constant inside the core
                s = sigma * inv_rf
                s6 = s * s * s * s * s * s
                # Repulsive -dV/dr: pushes the target away from the source, along -(dx, dy)
                force_mag = 24.0 * strength * inv_rf * (2.0 * s6 * s6 - s6)
                f = -force_mag * inv_r * mj * screen
            ax += f * dx
            ay += f * dy
        if ti.static(charged):
            q = ti.cast(mass[i], ti.f32)
            ax *= q
            ay *= q
        acc[i, 0] = ax
        acc[i, 1] = ay


@ti.kernel
def splat_view_kernel(
    pos: ndarray(), counts: ndarray(), n: ti.i32, cam_x: ti.f32, cam_y: ti.f32, scale: ti.f32, view_w: ti.i32,
    view_h: ti.i32
):
    for p in range(n):
        if pos[p, 0] >= ALIVE_MIN:
            _splat(counts, pos[p, 0], pos[p, 1], cam_x, cam_y, scale, view_w, view_h)


@ti.kernel
def splat_sums_kernel(
    pos: ndarray(), vel: ndarray(), mass: ndarray(), sums: ndarray(), n: ti.i32, stride: ti.i32, cam_x: ti.f32,
    cam_y: ti.f32, scale: ti.f32, view_w: ti.i32, view_h: ti.i32, what: ti.template()
):
    """
    interface.ParticleKernels.splat_sums; n: how many particles are looked at. At 4K 0.23 ms for 1M particles on an
    RTX 5090, whatever is added up; 2.5 (speed) to 4.7 ms (spread) for 100M, 1.2 to 1.8 with a stride of 4. Not part of the
    fused particle pass, which every frame would pay for.
    """
    for k in range(n):
        p = k * stride
        x = ti.floor((pos[p, 0] - cam_x) * scale)
        y = ti.floor((pos[p, 1] - cam_y) * scale)
        if pos[p, 0] >= ALIVE_MIN and 0 <= x < view_w and 0 <= y < view_h:
            i = ti.cast(x, ti.i32)
            j = ti.cast(y, ti.i32)
            vx = vel[p, 0]
            vy = vel[p, 1]
            if ti.static(what == SPEED):
                ti.atomic_add(sums[0, i, j], ti.sqrt(vx * vx + vy * vy))
                ti.atomic_add(sums[1, i, j], 1.0)
            elif ti.static(what == CHARGE):
                ti.atomic_add(sums[0, i, j], ti.cast(mass[p], ti.f32))
                ti.atomic_add(sums[1, i, j], 1.0)
            else:
                ti.atomic_add(sums[0, i, j], vx)
                ti.atomic_add(sums[1, i, j], vy)
                if ti.static(what == SPREAD):
                    ti.atomic_add(sums[2, i, j], vx * vx + vy * vy)
                    ti.atomic_add(sums[3, i, j], 1.0)
                else:
                    ti.static_assert(what == VELOCITY, "no such sums: see interface.SUMS")
                    ti.atomic_add(sums[2, i, j], 1.0)
