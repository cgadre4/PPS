"""
Taichi kernels for forces that only act between neighbours: springs (interface.SpringLaw). kernels.near launches them.

A step is cut into substeps, and those into groups of up to GROUP. For each group the particles are sorted into square cells,
which are so large that whoever can touch a particle before the next sort is in its own cell or one of the eight around it. All
of it works on arrays of its own, so that it is the same on every device: load_kernel copies the particles into them, and
store_kernel back. Only pair() knows the law of the force.
"""
import taichi as ti

from particle_mesh.kernels.interface import ALIVE_MIN, PARKED, TOO_FAST
from particle_mesh.kernels.taichi_grid import is_held, ndarray
from particle_mesh.kernels.taichi_particles import pushed_by_tool, thrown_back

GROUP = 4               # substeps from one sort to the next, at most
WAY = 0.15              # spacings: the farthest that a particle goes in a substep
SKIN = 2 * GROUP * WAY  # spacings: two particles get no closer than this in a group
FULL = 128              # particles in a cell: of more than that only a part is looked at, which bounds the work in a heap
CORE = 5.0              # times k (1 - r)^2, with r in spacings: what those repel each other with besides that are closer than one
STICK_WIDTH = 0.4       # spacings: so far beyond the spacing those of two bodies cling to each other
SQRT2 = 2.0 ** 0.5
SAME_PLACE = 1e-12      # world units squared: closer than this there is no direction from one to the other
RUN = 128               # particles that a thread of store_kernel looks at

# The particles while they are in here: (x, y, vx, vy), and (body, column, row, slot) from ParticleStore.ties. The slot of one
# that is held has the bit HAND
Motion = ti.types.ndarray(dtype=ti.types.vector(4, ti.f32), ndim=1)
Tie = ti.types.ndarray(dtype=ti.types.vector(4, ti.i32), ndim=1)
Ints = ti.types.ndarray(dtype=ti.i32, ndim=1)
HAND = 1 << 30


@ti.func
def pair(me, other, tie, tie_other, size, join_inv, stick_inv, k, stickiness, rub, far2):
    """The acceleration of one particle by another. join_inv, stick_inv: 1 / the width of the pull beyond the resting distance,
    of neighbours in a body and of others. rub: the damping, per second. far2: the square of the farthest distance at which
    anything acts."""
    dx = other[0] - me[0]
    dy = other[1] - me[1]
    r2 = dx * dx + dy * dy
    g = 0.0
    if r2 < far2:
        inv_r = 0.0
        if r2 > SAME_PLACE:
            inv_r = ti.rsqrt(r2)
        else:                           # or nothing would ever part them
            dx = 1.0
            if (tie[3] & (HAND - 1)) > (tie_other[3] & (HAND - 1)):
                dx = -1.0
            dy = 0.0
            inv_r = 1.0
            r2 = 0.0
        r = r2 * inv_r
        rest = size
        strength = stickiness
        width_inv = stick_inv
        if tie[0] == tie_other[0] and tie[0] != 0:
            columns = tie_other[1] - tie[1]
            rows = tie_other[2] - tie[2]
            square = tie[0] & 1
            # Hexagonal: the columns are slanted, so two of the four diagonals are no neighbours
            if ti.abs(columns) <= 1 and ti.abs(rows) <= 1 and (square == 1 or columns * rows <= 0):
                strength = 1.0
                width_inv = join_inv
                if square == 1 and columns * rows != 0:
                    rest = size * SQRT2
        x = r - rest
        f = 0.0
        acts = 0.0
        if x < 0.0:
            f = x
            acts = 1.0
        else:
            s = x * width_inv
            if s < 1.0 and strength > 0.0:
                f = strength * x * (1.0 - s * s)
                acts = 1.0
        deep = ti.max(1.0 - r / size, 0.0)
        f -= CORE * size * deep * deep
        along = ((other[2] - me[2]) * dx + (other[3] - me[3]) * dy) * inv_r
        g = (k * f + acts * rub * along) * inv_r
    return g * dx, g * dy


@ti.func
def _cell_of(at, inv_cell, w, h):
    """Who is parked, or is nowhere, has a cell for himself behind the last one."""
    cell = w * h
    if at[0] >= ALIVE_MIN:              # false for NaN
        cx = ti.max(0, ti.min(ti.cast(at[0] * inv_cell, ti.i32), w - 1))
        cy = ti.max(0, ti.min(ti.cast(at[1] * inv_cell, ti.i32), h - 1))
        cell = cy * w + cx
    return cell


@ti.func
def _some_of(other, start: ti.template(), p, mine):
    """(first, step) in the run of a cell of which a particle looks only at some, because that cell or its own, with `mine`
    particles, is too full. Every step-th, so that none of them is on one side; and which those are is the same seen from either
    of the two: or the momentum would change."""
    first = start[other]
    step = (ti.max(mine, start[other + 1] - first) + FULL - 1) // FULL
    return first + (step - (p + first) % step) % step, step


@ti.func
def _substep(a: ti.template(), b: ti.template(), ties: ti.template(), start: ti.template(), cells: ti.template(), p, w, h,
             size, join_inv, stick_inv, k, stickiness, rub, far2, dt, damping, fastest, uniform_x, uniform_y, tool_x, tool_y,
             tool_radius, tool_pull, tool_turn, tool_drag, tool_vx, tool_vy, left, bottom, right, top, bounce, hand_x, hand_y):
    me = a[p]
    tie = ties[p]
    cell = cells[p]
    if cell == w * h:
        pass
    elif (tie[3] & HAND) != 0:
        me = ti.Vector([me[0] + hand_x * dt, me[1] + hand_y * dt, hand_x, hand_y])
    else:
        ax = uniform_x
        ay = uniform_y
        cy = cell // w
        cx = cell - cy * w
        low = ti.max(cx - 1, 0)
        high = ti.min(cx + 1, w - 1)
        mine = start[cell + 1] - start[cell]
        for row in range(ti.max(cy - 1, 0), ti.min(cy + 1, h - 1) + 1):
            # All three cells are one run, unless one of them or the own is too full: then one after the other
            other, end = row * w + low, row * w + high + 1
            q, last, step = start[other], start[end], 1
            if ti.max(last - q, mine) > FULL:
                last = start[other + 1]
                q, step = _some_of(other, start, p, mine)
            else:
                other = end - 1
            while other < end:
                while q < last:
                    if q != p:
                        fx, fy = pair(me, a[q], tie, ties[q], size, join_inv, stick_inv, k, stickiness, rub, far2)
                        ax += fx
                        ay += fy
                    q += step
                other += 1
                if other < end:
                    last = start[other + 1]
                    q, step = _some_of(other, start, p, mine)
        vx = (me[2] + ax * dt) * damping
        vy = (me[3] + ay * dt) * damping
        vx, vy = pushed_by_tool(me[0], me[1], vx, vy, dt, tool_x, tool_y, tool_radius, tool_pull, tool_turn, tool_drag,
                                tool_vx, tool_vy)
        v2 = vx * vx + vy * vy
        if v2 > fastest * fastest:
            f = fastest * ti.rsqrt(v2)
            vx *= f
            vy *= f
        x = me[0] + vx * dt
        y = me[1] + vy * dt
        if bounce >= 0.0 and ti.abs(vx) < TOO_FAST and ti.abs(vy) < TOO_FAST:
            if x < left or x >= right:
                x, vx = thrown_back(x, vx, left, right, bounce)
            if y < bottom or y >= top:
                y, vy = thrown_back(y, vy, bottom, top, bounce)
        me = ti.Vector([x, y, vx, vy])
    b[p] = me


@ti.kernel
def load_kernel(pos: ndarray(), vel: ndarray(), ties: ndarray(), n: ti.i32, a: Motion, t: Tie, held_from: ti.f32, hand_x: ti.f32,
                hand_y: ti.f32, still: ti.i32):
    """Who is held has the speed of the hand, and his own waits in vel. So does the body with this number, `still`; 0: none."""
    for p in range(n):
        place = ties[p, 1]
        slot = p
        v = ti.Vector([vel[p, 0], vel[p, 1]])
        if is_held(vel[p, 0], held_from) or (still != 0 and ties[p, 0] >> 1 == still):
            slot |= HAND
            v = ti.Vector([hand_x, hand_y])
        a[p] = ti.Vector([pos[p, 0], pos[p, 1], v[0], v[1]])
        t[p] = ti.Vector([ties[p, 0], place & 0xffff, (place >> 16) & 0xffff, slot])


@ti.kernel
def group_kernel(
    a: Motion, t: Tie, b: Motion, u: Tie, start: Ints, fill: Ints, rows: Ints, cells: Ints, n: ti.i32, w: ti.i32, h: ti.i32,
    inv_cell: ti.f32, size: ti.f32, join_inv: ti.f32, stick_inv: ti.f32, k: ti.f32, stickiness: ti.f32, rub: ti.f32, far2: ti.f32,
    dt: ti.f32, damping: ti.f32, fastest: ti.f32, uniform_x: ti.f32, uniform_y: ti.f32,
    tool_x: ti.f32, tool_y: ti.f32, tool_radius: ti.f32, tool_pull: ti.f32, tool_turn: ti.f32, tool_drag: ti.f32,
    tool_vx: ti.f32, tool_vy: ti.f32, left: ti.f32, bottom: ti.f32, right: ti.f32, top: ti.f32, bounce: ti.f32,
    hand_x: ti.f32, hand_y: ti.f32, count: ti.template()
):
    """Sort a and t by cells into b and u, and then do `count` substeps, from b to a to b ...: the particles are in b afterwards
    if count is even, else in a, and their ties in u."""
    for i in range(w * h + 2):
        fill[i] = 0
    for p in range(n):
        ti.atomic_add(fill[_cell_of(a[p], inv_cell, w, h)], 1)
    # Where each cell begins: the sum of each row, then of all rows before it, then along it
    for j in range(h):
        total = 0
        for i in range(w):
            total += fill[j * w + i]
        rows[j + 1] = total
    ti.loop_config(serialize=True)
    for j in range(h + 1):
        if j == 0:
            rows[0] = 0
        else:
            rows[j] += rows[j - 1]
    for j in range(h + 1):
        if j == h:
            start[w * h] = rows[h]
            fill[w * h] = 0
        else:
            at = rows[j]
            for i in range(w):
                start[j * w + i] = at
                at += fill[j * w + i]
                fill[j * w + i] = 0
    for p in range(n):
        cell = _cell_of(a[p], inv_cell, w, h)
        place = start[cell] + ti.atomic_add(fill[cell], 1)
        b[place] = a[p]
        u[place] = t[p]
        cells[place] = cell
    for s in ti.static(range(count)):
        for p in range(n):
            if ti.static(s % 2 == 0):
                _substep(b, a, u, start, cells, p, w, h, size, join_inv, stick_inv, k, stickiness, rub, far2, dt,
                         damping, fastest, uniform_x, uniform_y, tool_x, tool_y, tool_radius, tool_pull, tool_turn, tool_drag,
                         tool_vx, tool_vy, left, bottom, right, top, bounce, hand_x, hand_y)
            else:
                _substep(a, b, u, start, cells, p, w, h, size, join_inv, stick_inv, k, stickiness, rub, far2, dt,
                         damping, fastest, uniform_x, uniform_y, tool_x, tool_y, tool_radius, tool_pull, tool_turn, tool_drag,
                         tool_vx, tool_vy, left, bottom, right, top, bounce, hand_x, hand_y)


@ti.kernel
def store_kernel(pos: ndarray(), vel: ndarray(), escaped: ndarray(), fastest: ndarray(), n: ti.i32, a: Motion, t: Tie,
                 size_x: ti.f32, size_y: ti.f32, parks: ti.i32):
    """Back into the arrays of the program, at the slots that they came from. escaped: how many are parked, if the program parks
    those who leave the world. fastest: the top speed of those that are free. A thread looks at RUN of them before it writes
    there, or all would wait for each other."""
    for run in range((n + RUN - 1) // RUN):
        top = 0.0
        left = 0
        for s in range(run * RUN, ti.min(run * RUN + RUN, n)):
            v = a[s]
            p = t[s][3] & (HAND - 1)
            held = (t[s][3] & HAND) != 0
            if parks != 0 and not (v[0] >= 0.0 and v[0] < size_x and v[1] >= 0.0 and v[1] < size_y):         # true for NaN
                if not (v[0] == PARKED):        # != is false for NaN here
                    left += 1
                v = ti.Vector([PARKED, PARKED, 0.0, 0.0])
                held = False
            pos[p, 0] = v[0]
            pos[p, 1] = v[1]
            # Of one that is held the old one, written again: on Vulkan, Taichi does not hand over an array that is only
            # written, and brings back what was in its memory where nothing is
            old_x = vel[p, 0]
            old_y = vel[p, 1]
            vel[p, 0] = ti.select(held, old_x, v[2])
            vel[p, 1] = ti.select(held, old_y, v[3])
            if not held:
                top = ti.max(top, ti.sqrt(v[2] * v[2] + v[3] * v[3]))
        ti.atomic_max(fastest[0], top)
        if left > 0:
            ti.atomic_add(escaped[0], left)
