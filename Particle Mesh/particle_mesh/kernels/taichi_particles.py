"""
Taichi kernels that move particles, park them or set their speeds: see taichi_grid.

The PM step is one pass over the particles (advance_kernel / advance_local_kernel): gather from the potential, kick,
drift, walls, park escapes, deposit for the next field solve, splat for the frame.
"""
import taichi as ti

from particle_mesh.kernels.interface import (
    ALIVE_MIN,
    BELOW,
    CARRY,
    HELD,
    LATTICE_MARGIN,
    LEAST,
    LET_GO,
    PACK,
    PARKED,
    PEAK,
    ROW_HEIGHT,
    TAKE,
    TOO_FAST,
)
from particle_mesh.kernels.taichi_grid import (
    BLOCK,
    SIDE,
    add_to_grid,
    add_to_patch,
    cic_corners,
    clear_patch,
    flush_patch,
    gradient_at,
    is_held,
    middle_of_block,
    ndarray,
    patch_origin,
    pressure_at,
    splat,
    value_at,
)

RUN = 128            # particles that a thread of measure_kernel looks at


@ti.func
def thrown_back(x, v, low, high, bounce):
    """One coordinate of a particle outside the box, and its speed along it, after the walls: interface.reflect."""
    side = high - low
    beyond = high - bounce * (x - high)
    if x < low:
        beyond = low + bounce * (low - x)
    turns = (beyond - low) / side
    turns -= 2.0 * ti.floor(0.5 * turns)
    way = -bounce
    if turns > 1.0:
        way = bounce
    return ti.min(ti.max(low + side * (1.0 - ti.abs(1.0 - turns)), low), high * BELOW), v * way


@ti.func
def pushed_by_tool(x, y, vx, vy, dt, tool_x, tool_y, tool_radius, tool_pull, tool_turn, tool_drag, tool_vx, tool_vy):
    """The velocity of a particle after what a tool does to it in dt: interface.apply_tool. It costs nothing while no tool is
    held."""
    if tool_radius > 0.0:
        dx = tool_x - x
        dy = tool_y - y
        s = 1.0 - (dx * dx + dy * dy) / (tool_radius * tool_radius)
        if s > 0.0:
            w = s * s
            g = PEAK / tool_radius * w * dt
            vx += g * (tool_pull * dx + tool_turn * dy)
            vy += g * (tool_pull * dy - tool_turn * dx)
            part = ti.exp(-tool_drag * w * dt) - 1.0
            vx += part * (vx - tool_vx)
            vy += part * (vy - tool_vy)
    return vx, vy


@ti.func
def _push_particle(p, pos: ti.template(), vel: ti.template(), mass: ti.template(), phi: ti.template(),
                   rho: ti.template(), pressure: ti.template(), escaped: ti.template(), grid_w, grid_h, inv_cell,
                   size_x, size_y, dt, damping, strength, use_charge, uniform_x, uniform_y, gas_w, gas_h, gas_inv_cell,
                   gas_scale, gas_floor, tool_x, tool_y, tool_radius, tool_pull, tool_turn, tool_drag, tool_vx, tool_vy,
                   left, bottom, right, top, bounce, held_from, with_gas: ti.template()):
    """Gather, kick and drift particle p, and throw it back at the walls (bounce below 0: there are none), unless it is held.
    Returns its new (x, y), its mass and whether it is still on the mesh; one that leaves (or whose state is not finite) is parked
    and counted."""
    x = pos[p, 0]
    y = pos[p, 1]
    q = ti.cast(mass[p], ti.f32)
    alive = 0
    if is_held(vel[p, 0], held_from):
        alive = 1
    elif x >= ALIVE_MIN:
        i0, j0, i1, j1, wx, wy = cic_corners(x, y, inv_cell, grid_w, grid_h)
        ax, ay = gradient_at(phi, i0, j0, i1, j1, wx, wy, grid_w, grid_h)
        # phi is per unit strength. In Coulomb mode it is a charge potential: the force scales with the own charge too
        f = strength
        if use_charge != 0:
            f *= q
        ax = ax * f + uniform_x
        ay = ay * f + uniform_y
        if ti.static(with_gas):                 # its pressure depends on neither
            px, py = pressure_at(rho, pressure, x, y, gas_w, gas_h, gas_inv_cell, gas_scale, gas_floor)
            ax += px
            ay += py
        vx = (vel[p, 0] + ax * dt) * damping
        vy = (vel[p, 1] + ay * dt) * damping
        vx, vy = pushed_by_tool(x, y, vx, vy, dt, tool_x, tool_y, tool_radius, tool_pull, tool_turn, tool_drag, tool_vx, tool_vy)
        x += vx * dt
        y += vy * dt
        if bounce >= 0.0 and not (x >= left and x < right and y >= bottom and y < top):
            if ti.abs(vx) < TOO_FAST and ti.abs(vy) < TOO_FAST:         # false for NaN. The others are parked
                if x < left or x >= right:
                    x, vx = thrown_back(x, vx, left, right, bounce)
                if y < bottom or y >= top:
                    y, vy = thrown_back(y, vy, bottom, top, bounce)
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
    tool_x: ti.f32, tool_y: ti.f32, tool_radius: ti.f32, tool_pull: ti.f32, tool_turn: ti.f32, tool_drag: ti.f32,
    tool_vx: ti.f32, tool_vy: ti.f32,
    left: ti.f32, bottom: ti.f32, right: ti.f32, top: ti.f32, bounce: ti.f32, held_from: ti.f32,
    cam_x: ti.f32, cam_y: ti.f32, scale: ti.f32, view_w: ti.i32, view_h: ti.i32,
    with_gas: ti.template(), with_splat: ti.template()
):
    """The fused particle pass on any Taichi arch and in any particle order: every deposit is a global atomic add."""
    inv_cell = 1.0 / cell_size
    for p in range(n):
        x, y, m, alive = _push_particle(
            p, pos, vel, mass, phi, rho, pressure, escaped, grid_w, grid_h, inv_cell, grid_w * cell_size, grid_h * cell_size, dt,
            damping, strength, use_charge, uniform_x, uniform_y, gas_w, gas_h, gas_inv_cell, gas_scale, gas_floor,
            tool_x, tool_y, tool_radius, tool_pull, tool_turn, tool_drag, tool_vx, tool_vy, left, bottom, right, top, bounce,
            held_from, with_gas)
        if alive != 0:
            i0, j0, i1, j1, wx, wy = cic_corners(x, y, inv_cell, grid_w, grid_h)
            add_to_grid(density, m, i0, j0, i1, j1, wx, wy)
            if ti.static(with_splat):
                splat(counts, x, y, cam_x, cam_y, scale, view_w, view_h)


@ti.kernel
def advance_local_kernel(
    pos: ndarray(), vel: ndarray(), mass: ndarray(), phi: ndarray(), rho: ndarray(), pressure: ndarray(),
    density: ndarray(), escaped: ndarray(), counts: ndarray(),
    n: ti.i32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32, dt: ti.f32, damping: ti.f32, strength: ti.f32,
    use_charge: ti.i32, uniform_x: ti.f32, uniform_y: ti.f32,
    gas_w: ti.i32, gas_h: ti.i32, gas_inv_cell: ti.f32, gas_scale: ti.f32, gas_floor: ti.f32,
    tool_x: ti.f32, tool_y: ti.f32, tool_radius: ti.f32, tool_pull: ti.f32, tool_turn: ti.f32, tool_drag: ti.f32,
    tool_vx: ti.f32, tool_vy: ti.f32,
    left: ti.f32, bottom: ti.f32, right: ti.f32, top: ti.f32, bounce: ti.f32, held_from: ti.f32,
    cam_x: ti.f32, cam_y: ti.f32, scale: ti.f32, view_w: ti.i32, view_h: ti.i32, tile: ti.i32,
    with_gas: ti.template(), with_splat: ti.template()
):
    """advance_kernel with the block-local deposit (see BLOCK)."""
    inv_cell = 1.0 / cell_size
    ti.loop_config(block_dim=BLOCK)
    for p in range((n + BLOCK - 1) // BLOCK * BLOCK):           # whole blocks: every thread reaches every barrier
        patch = ti.simt.block.SharedArray((SIDE * SIDE,), ti.i32)
        shift = ti.simt.block.SharedArray((2,), ti.i32)         # cells that the middle particle moves
        clear_patch(patch, p)
        ox, oy = patch_origin(pos, p, n, inv_cell, tile)
        ti.simt.block.sync()
        x = 0.0
        y = 0.0
        m = 0.0
        alive = 0
        x_before = 0.0
        y_before = 0.0
        if p == middle_of_block(p, n):
            x_before = pos[p, 0]
            y_before = pos[p, 1]
        if p < n:
            x, y, m, alive = _push_particle(
                p, pos, vel, mass, phi, rho, pressure, escaped, grid_w, grid_h, inv_cell, grid_w * cell_size, grid_h * cell_size,
                dt, damping, strength, use_charge, uniform_x, uniform_y, gas_w, gas_h, gas_inv_cell, gas_scale,
                gas_floor, tool_x, tool_y, tool_radius, tool_pull, tool_turn, tool_drag, tool_vx, tool_vy,
                left, bottom, right, top, bounce, held_from, with_gas)
        if p == middle_of_block(p, n):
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
                i0, j0, i1, j1, wx, wy = cic_corners(x, y, inv_cell, grid_w, grid_h)
                add_to_patch(patch, density, ox, oy, m, i0, j0, i1, j1, wx, wy)
                if ti.static(with_splat):
                    splat(counts, x, y, cam_x, cam_y, scale, view_w, view_h)
        ti.simt.block.sync()
        flush_patch(patch, density, ox, oy, p)
        ti.simt.block.sync()


@ti.kernel
def hold_kernel(pos: ndarray(), vel: ndarray(), n: ti.i32, what: ti.i32, x: ti.f32, y: ti.f32, radius: ti.f32):
    """interface.ParticleKernels.hold."""
    for p in range(n):
        vx = vel[p, 0]
        vy = vel[p, 1]
        if what == TAKE:
            dx = pos[p, 0] - x
            dy = pos[p, 1] - y
            near = pos[p, 0] >= ALIVE_MIN and dx * dx + dy * dy <= radius * radius
            if near and ti.abs(vx) < HELD and ti.abs(vy) < HELD:
                if ti.abs(vx) < LEAST:
                    vx = LEAST
                vel[p, 0] = vx * PACK
                vel[p, 1] = vy * PACK
        elif is_held(vx, HELD):
            if what == CARRY:
                pos[p, 0] += x
                pos[p, 1] += y
            elif what == LET_GO:
                vel[p, 0] = vx / PACK * x
                vel[p, 1] = vy / PACK * x
            else:
                vel[p, 0] = x
                vel[p, 1] = y


@ti.kernel
def park_disk_kernel(
    pos: ndarray(), vel: ndarray(), mass: ndarray(), escaped: ndarray(), density: ndarray(), n: ti.i32, x: ti.f32,
    y: ti.f32, radius: ti.f32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32, subtract: ti.template()
):
    """interface.FusedKernels.park_disk. subtract: whether there is a density to take the particles out of."""
    inv_cell = 1.0 / cell_size
    for p in range(n):
        dx = pos[p, 0] - x
        dy = pos[p, 1] - y
        if pos[p, 0] >= ALIVE_MIN and dx * dx + dy * dy <= radius * radius:
            ti.atomic_add(escaped[0], 1)
            if ti.static(subtract):
                i0, j0, i1, j1, wx, wy = cic_corners(pos[p, 0], pos[p, 1], inv_cell, grid_w, grid_h)
                add_to_grid(density, -ti.cast(mass[p], ti.f32), i0, j0, i1, j1, wx, wy)
            for k in range(2):
                pos[p, k] = PARKED
                vel[p, k] = 0.0


@ti.kernel
def orbit_kernel(
    pos: ndarray(), vel: ndarray(), phi: ndarray(), slots: ndarray(), centres: ndarray(), rho: ndarray(),
    pressure: ndarray(), n: ti.i32, first: ti.i32, grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32, strength: ti.f32,
    centre_x: ti.f32, centre_y: ti.f32, vel_mult: ti.f32, drift_x: ti.f32, drift_y: ti.f32, kick: ti.f32, held_from: ti.f32,
    gas_w: ti.i32, gas_h: ti.i32, gas_inv_cell: ti.f32, gas_scale: ti.f32, gas_floor: ti.f32,
    indexed: ti.template(), with_gas: ti.template()
):
    """interface.FusedKernels.set_orbits for the particles first, first + 1, ... around one centre, or, if indexed, for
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
            if x >= ALIVE_MIN and not is_held(vel[p, 0], held_from):
                i0, j0, i1, j1, wx, wy = cic_corners(x, y, inv_cell, grid_w, grid_h)
                ax, ay = gradient_at(phi, i0, j0, i1, j1, wx, wy, grid_w, grid_h)
                ax *= strength
                ay *= strength
                if ti.static(with_gas):
                    px, py = pressure_at(rho, pressure, x, y, gas_w, gas_h, gas_inv_cell, gas_scale, gas_floor)
                    ax += px
                    ay += py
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
def measure_kernel(
    pos: ndarray(), vel: ndarray(), mass: ndarray(), phi: ndarray(), sums: ndarray(), n: ti.i32, stride: ti.i32,
    grid_w: ti.i32, grid_h: ti.i32, cell_size: ti.f32, dt: ti.f32, damping: ti.f32, strength: ti.f32, use_charge: ti.i32,
    uniform_x: ti.f32, uniform_y: ti.f32, middle_x: ti.f32, middle_y: ti.f32, own: ti.f32, held_from: ti.f32
):
    """interface.FusedKernels.measure. A thread adds up RUN particles before it adds to the sums, or a million of them would wait
    for each other there: 7 ms instead of 0.2."""
    inv_cell = 1.0 / cell_size
    for run in range((n + RUN - 1) // RUN):
        total = ti.Vector.zero(ti.f64, 7)
        for k in range(run * RUN, ti.min(run * RUN + RUN, n)):
            p = k * stride
            if pos[p, 0] >= ALIVE_MIN:
                x = pos[p, 0]
                y = pos[p, 1]
                stays = is_held(vel[p, 0], held_from)           # nothing is done to it: no way, and no kick
                if not stays:
                    x -= vel[p, 0] * dt
                    y -= vel[p, 1] * dt
                q = ti.cast(mass[p], ti.f32)
                i0, j0, i1, j1, wx, wy = cic_corners(x, y, inv_cell, grid_w, grid_h)
                ax, ay = gradient_at(phi, i0, j0, i1, j1, wx, wy, grid_w, grid_h)
                f = strength
                if use_charge != 0:
                    f *= q
                vx = vel[p, 0] / damping - 0.5 * dt * (ax * f + uniform_x)
                vy = vel[p, 1] / damping - 0.5 * dt * (ay * f + uniform_y)
                if stays:
                    vx = 0.0
                    vy = 0.0
                moving = 0.5 * (vx * vx + vy * vy)
                # Half of m phi, for which phi is multiplied by 2 cell_size again
                held = value_at(phi, i0, j0, i1, j1, wx, wy) * cell_size * strength * q - own * q * q
                energy = ti.cast(moving, ti.f64) + ti.cast(held, ti.f64)
                total += ti.Vector([vx, vy, (x - middle_x) * vy - (y - middle_y) * vx, ti.sqrt(2.0 * moving), moving, held,
                                    energy * energy], ti.f64)
        for i in range(7):
            ti.atomic_add(sums[i], total[i])
