"""
The walls around the particles: a square box in the middle of the world, which throws them back (kernels.interface.Walls). An
option: without it what leaves the world is gone. It is engine.box; the switch and the size are engine.walls and engine.box_size.
"""
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

from particle_mesh.kernels.interface import ROW_HEIGHT, Walls

if TYPE_CHECKING:
    from particle_mesh.physics.engine import SimulationEngine

# Walls that come in sweep up what is outside, this fast: world units per simulated second, each of them. All at once would put
# particles on top of each other. Those that keep their distance have to have the time to make room: a crystal that is cut at once
# gets 5 to 15 epsilon for every atom (AUDIT §24)
GLIDE = 4000.0
GLIDE_LATTICE = 300.0
# They press bodies of springs together to this part of their area, and no further. At a sixth there would be more particles in
# one place than the kernel looks at (taichi_near.FULL), and at a third they tremble
PRESSED = 0.5


class Box:
    """
    Where the walls are now. They go out at once. They come in from around the matter, whose extent takes some frames to arrive
    from the GPU: with an empty world, or if all of it is further in than they have to go, they are there at once, too.
    """

    def __init__(self):
        self.side = 0.0                 # of the box now, in world units, or of the world where that is smaller. 0: no walls
        self._rests = True              # they are where they have to be
        self._extent = None             # where the matter is, on its way from the GPU

    def goal(self, engine: "SimulationEngine") -> float:
        """The side that it is to have. 0: none."""
        size, whole = max(engine.box_size, self.least(engine)), max(engine.particles.size)
        return 0.0 if not engine.walls else whole if size >= engine.settings.param("box_size").high else min(size, whole)

    @staticmethod
    def least(engine: "SimulationEngine") -> float:
        """The smallest side that there can be now, for springs: those that are there need some room."""
        return math.sqrt(PRESSED * engine.live_count * ROW_HEIGHT) * engine.spacing if engine.potential.near else 0.0

    def follow(self, engine: "SimulationEngine", dt: float) -> Walls | None:
        """Where the walls are for a step of dt, which they move in. 0: the time stands still, and so do they, but they may be put
        where they begin. None: there are none."""
        goal = self.goal(engine)
        if goal == 0.0:
            self.place(engine, 0.0)
            return None
        side = self.side or max(engine.particles.size)
        if goal >= side or engine.num_active == 0:
            side, self._extent = goal, None
        elif self._extent is not None:
            found = self._extent.poll()
            if found is not None:
                side, self._extent = min(side, max(goal, _reach(engine, found))), None
        elif self._rests:
            self._extent = engine.particles.extent()
        else:
            side = max(goal, side - 2.0 * dt * (GLIDE_LATTICE if engine.potential.lattice else GLIDE))
        self._rests = side <= goal
        self.side = side
        engine.particles.box = self.edges(engine, side)
        return Walls(*engine.particles.box, engine.wall_bounce)

    @staticmethod
    def edges(engine: "SimulationEngine", side: float) -> tuple[float, float, float, float] | None:
        """Left, bottom, right and top of a box of this side. None: of no box."""
        if side <= 0.0:
            return None
        w, h = engine.particles.size
        x, y = min(side, w) / 2.0, min(side, h) / 2.0
        return w / 2.0 - x, h / 2.0 - y, w / 2.0 + x, h / 2.0 + y

    def place(self, engine: "SimulationEngine", side: float) -> None:
        """Put the walls there at once, for a saved state. 0: there are none. If that is not where they have to be, they go on."""
        self.side, self._extent, self._rests = min(side, max(engine.particles.size)), None, side <= 0.0
        engine.particles.box = self.edges(engine, self.side)

    def enclose(self, engine: "SimulationEngine") -> None:
        """Put them where they belong around another scene, or around all of it if that is further out. It waits for the GPU."""
        goal, self._extent = self.goal(engine), None
        if goal and engine.num_active:
            self.place(engine, max(goal, _reach(engine, engine.particles.extent(0.0).wait())))
        else:
            self.place(engine, goal)


def _reach(engine: "SimulationEngine", extent: Sequence[float]) -> float:
    """The side of the smallest box around ParticleStore.extent(). 0: nothing is there."""
    left, right, bottom, top = extent
    if not math.isfinite(left):
        return 0.0
    w, h = (size / 2.0 for size in engine.particles.size)
    return 2.0 * max(abs(w - left), abs(right - w), abs(h - bottom), abs(top - h))
