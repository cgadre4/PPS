"""
Launching the kernels of taichi_near: a step of particles that are joined by springs. The same kernels on every device. Where
Taichi cannot see torch's memory, the particles go through the host: 24 bytes of each on the way in, 16 on the way out.
"""
import math
from collections.abc import Iterator

import taichi as ti
import torch

from particle_mesh.kernels import taichi_near
from particle_mesh.kernels.interface import Particles, Push, SpringLaw
from particle_mesh.kernels.taichi_launch import compile_kernel, is_compiled, launch, mark_compiled
from particle_mesh.kernels.taichi_near import GROUP, SKIN, SQRT2, STICK_WIDTH, WAY
from particle_mesh.runtime.device import taichi_shares_memory

# Of a substep dt with the frequency w = sqrt(k) of a spring and its damping ratio d: w dt and w d dt are at most this. With more,
# a body that is pressed together gains energy
STEP = 0.21
RUBBING = 0.06
STICKY = 1.5            # what clings more than this is stiffer than the springs, and needs shorter substeps in proportion
SUBSTEPS = 32           # in a step, at most. Even, as GROUP is


def longest_step(law: SpringLaw) -> float:
    """Seconds. In a longer step there would have to be more than SUBSTEPS."""
    return SUBSTEPS / _rate(law)


def substeps_for(law: SpringLaw, dt: float, speed: float) -> int:
    """Into how many parts a step of dt has to be cut, if nobody gets faster than `speed` in it. An even number: so the kernels
    for groups of 1 and 3 need not be compiled."""
    needed = max(1, math.ceil(dt * max(_rate(law), speed / (WAY * law.spacing)) - 1e-6))
    return min(SUBSTEPS, needed + needed % 2)


def fastest(law: SpringLaw, dt: float) -> float:
    """The speed that no particle gets beyond in a step of dt, because it could jump over others."""
    return WAY * law.spacing * SUBSTEPS / dt


def _rate(law):
    return math.sqrt(law.stiffness) * max(1.0 / STEP, law.stickiness / (STICKY * STEP), law.damping / RUBBING)


def _cell(law):
    """(the farthest distance at which anything acts, the side of a cell), in world units."""
    far = max(SQRT2 + law.reach - 1.0, 1.0 + STICK_WIDTH)
    return far * law.spacing, (far + SKIN) * law.spacing


class _Arrays:
    """What the kernels work in. Taichi gives the memory of an array back to nobody, so there is one set for the whole process,
    made when it is first needed and as large as it can ever have to be: 75 MB for a million particles. Nothing in them lasts
    longer than a step, so any number of engines can share them."""

    def __init__(self, count, cells, rows):
        self.room = count, cells, rows
        motion, tie = ti.types.vector(4, ti.f32), ti.types.vector(4, ti.i32)
        self.a, self.b = (ti.ndarray(motion, count) for _ in range(2))
        self.t, self.u = (ti.ndarray(tie, count) for _ in range(2))
        self.start, self.fill = (ti.ndarray(ti.i32, cells + 2) for _ in range(2))
        self.rows, self.cells = ti.ndarray(ti.i32, rows + 1), ti.ndarray(ti.i32, count)


_shared: list[_Arrays] = []             # one, or none as long as nobody needs it


class NearKernels:
    """Moves particles under a SpringLaw."""

    def __init__(self, most: int, world: tuple[float, float], smallest: SpringLaw, device: torch.device):
        """most: particles. smallest: the law with the smallest cells that there can be: the least spacing and reach."""
        self._world, self._device = world, device
        across, up = self._grid(_cell(smallest)[1])
        self._room = most, across * up, up
        self._on_host = not taichi_shares_memory(device)
        self._top = torch.zeros(1, device="cpu" if self._on_host else device)
        self._escaped = torch.zeros(1, dtype=torch.int32)           # instead of the store's, where that is out of reach

    def _grid(self, cell):
        return tuple(max(1, math.ceil(size / cell)) for size in self._world)

    def _arrays(self) -> _Arrays:
        have = _shared[0].room if _shared else (0, 0, 0)
        if any(need > there for need, there in zip(self._room, have, strict=True)):
            _shared[:] = [_Arrays(*map(max, self._room, have))]
        return _shared[0]

    @property
    def compiled(self) -> bool:
        """Whether warm_up has nothing left to do. Its last part is that of store_kernel."""
        return is_compiled(taichi_near.store_kernel)

    def warm_up(self) -> Iterator[str]:
        """Compile everything, a part for each item."""
        law = SpringLaw(1.0, 0.0, 1.5, 0.0, 1.0)
        for count in range(GROUP, 0, -2):
            self._compile_group(count, self._group_scalars(law, Push(1.0), 1.0, (0.0, 0.0)))
            yield f"springs, {count} at a time"
        arrays, device = self._arrays(), self._top.device
        pair, one = torch.zeros((1, 2), device=device), torch.zeros(1, dtype=torch.int32, device=device)
        compile_kernel(taichi_near.load_kernel, (pair, pair, one[:, None]), (arrays.a, arrays.t, 0.0, 0.0, 0.0, 0))
        compile_kernel(taichi_near.store_kernel, (pair, pair, one, self._top), (arrays.a, arrays.t, 1.0, 1.0, 0))
        yield "springs"

    def _compile_group(self, count, scalars):
        """The kernel clears its cells also for no particle at all, so taichi_launch.compile_kernel, which has arrays of one
        element, cannot start it."""
        if not is_compiled(taichi_near.group_kernel, (count,)):
            x = self._arrays()
            taichi_near.group_kernel(x.a, x.t, x.b, x.u, x.start, x.fill, x.rows, x.cells, 0, 1, 1, *scalars, count)
            mark_compiled(taichi_near.group_kernel, (count,))

    @staticmethod
    def _group_scalars(law, push, dt, hand):
        """Those behind the number of cells. dt: of a substep."""
        far, cell = _cell(law)
        a, parts = law.spacing, push.dt / dt
        walls = push.walls or (0.0, 0.0, 1.0, 1.0, -1.0)
        return tuple(map(float, (
            1.0 / cell, a, 1.0 / ((law.reach - 1.0) * a), 1.0 / (min(STICK_WIDTH, law.reach - 1.0) * a), law.stiffness,
            law.stickiness, 2.0 * law.damping * math.sqrt(law.stiffness), far * far, dt, push.damping ** (1.0 / parts),
            fastest(law, push.dt), *push.uniform, *push.tool, *walls, *hand)))

    def advance(self, particles: Particles, law: SpringLaw, push: Push, substeps: int, parks: bool,
                hand: tuple[float, float] = (0.0, 0.0), still: int = 0) -> torch.Tensor:
        """
        Move the particles by push.dt in so many substeps, an even number: substeps_for(). Those that are held go with the speed
        `hand` instead, and act on the others. still: the number of a body that is held as well; 0: none. parks: who leaves the
        world is parked, and counted in particles.escaped; else he stays outside.
        Returns the top speed, (1,) on the device of the kernels, which the next step overwrites. The caller says that the
        particles have moved.
        """
        n, x = particles.num_active, self._arrays()
        pos, vel, ties, escaped = particles.pos, particles.vel, particles.ties, particles.escaped
        if self._on_host:
            pos, vel, ties = (t[:n].cpu().contiguous() for t in (pos, vel, ties))
            escaped = self._escaped.zero_()
        self._top.zero_()
        hand = tuple(map(float, hand))
        launch(taichi_near.load_kernel, (pos, vel, ties), n, (x.a, x.t, particles.held_from, *hand, int(still)))
        scalars = self._group_scalars(law, push, push.dt / substeps, hand)
        across, up = self._grid(_cell(law)[1])
        a, t, b, u = x.a, x.t, x.b, x.u
        for done in range(0, substeps, GROUP):
            count = min(GROUP, substeps - done)
            self._compile_group(count, scalars)
            taichi_near.group_kernel(a, t, b, u, x.start, x.fill, x.rows, x.cells, n, across, up, *scalars, count)
            a, t, b, u = b, u, a, t
        launch(taichi_near.store_kernel, (pos, vel, escaped, self._top), n, (a, t, *map(float, self._world), int(parks)))
        if self._on_host:
            particles.pos[:n], particles.vel[:n] = pos.to(self._device), vel.to(self._device)
            if parks:
                particles.escaped += escaped.to(self._device)
        return self._top
