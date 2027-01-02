"""
A hand that holds particles: it takes those in a circle, carries them along and lets go. It is engine.hand; ui.tool_uses.HoldUse
moves it. Meanwhile nothing acts on them, but they act on the others as ever. Who is held is known by its velocity
(kernels.interface.HELD), so there is no list to keep, and nothing waits for the GPU.
"""
import math
from typing import TYPE_CHECKING

from torch.autograd.graph import increment_version

from particle_mesh.kernels.interface import CARRY, FLY, HELD, LET_GO, TAKE

if TYPE_CHECKING:
    from particle_mesh.physics.engine import SimulationEngine

# Each way is a whole number of these, in world units: adding it to a place is exact then, and however long it takes, what is held
# keeps its shape
GRAIN = 2.0 ** -10
# Atoms go no further than this part of their size in a step, or they would jump into others. The rest comes with the next ones
OF_AN_ATOM = 0.5


class Hand:
    def __init__(self):
        self.at = 0.0, 0.0              # the middle of what it holds: where it took that, and where it has carried it since
        self.radius = 0.0
        self._began = 0.0, 0.0
        self._speed = 0.0               # of the fastest particle at that time, if a near force had to know it

    @staticmethod
    def holds(engine: "SimulationEngine") -> bool:
        """Whether it has taken something, if only an empty place. Also false as soon as other particles are there."""
        return engine.particles.held_from < math.inf

    def take(self, engine: "SimulationEngine", x: float, y: float, radius: float) -> None:
        """Hold the particles within radius of (x, y), and nobody who comes there later."""
        self.let_go(engine)
        engine.flush_orbits()                   # who has just been added keeps the speed that it was to have
        engine.kernels.hold(engine.particles, TAKE, x, y, radius)
        engine.particles.held_from = HELD
        self.at = self._began = x, y
        self._speed = engine.near.speed
        self.radius = radius

    def carry(self, engine: "SimulationEngine", x: float, y: float, steps: bool = True) -> None:
        """Bring what it holds towards (x, y), as far as that goes within one step. steps: one follows now, whose pass adds up the
        density anew. Until then the others feel what was there before. With springs it waits for a step: what is joined to it has
        to follow, or it would end up in the middle of others."""
        near = engine.potential.near
        if near and not steps:
            return
        most = OF_AN_ATOM * engine.sigma if engine.potential.crowded else math.inf
        if near:
            most = engine.near.furthest(engine.force_params.springs)
        (x, y), (left, bottom, right, top) = (x - self.at[0], y - self.at[1]), self._room(engine)
        part = min(1.0, most / max(math.hypot(x, y), GRAIN))
        x, y = (round((min(max(at + part * way, low), high) - at) / GRAIN) * GRAIN for at, way, low, high in
                ((self.at[0], x, left, right), (self.at[1], y, bottom, top)))
        if x == y == 0.0:
            return
        self.at = self.at[0] + x, self.at[1] + y
        if near:
            engine.near.carry(x, y)
            return
        engine.kernels.hold(engine.particles, CARRY, x, y)
        if not steps:
            increment_version(engine.pos)       # ParticleStore.key() cannot see what a Taichi kernel writes
            engine.solver.changed()

    def _room(self, engine):
        """Where its middle may be so that nobody is carried out of the world or through a wall. A circle that reached over an
        edge when it was taken goes no further that way."""
        margin, (left, bottom, right, top) = self.radius + engine.grid.cell_size, engine.particles.bounds
        x, y = self._began
        return min(x, left + margin), min(y, bottom + margin), max(x, right - margin), max(y, top - margin)

    def let_go(self, engine: "SimulationEngine", at_rest: bool = False, velocity: tuple[float, float] | None = None) -> None:
        """They go on with the speed that they had, or from rest, or all of them with this velocity."""
        if self.holds(engine):
            if velocity is None:
                engine.kernels.hold(engine.particles, LET_GO, 0.0 if at_rest else 1.0, 0.0)
            else:
                engine.kernels.hold(engine.particles, FLY, *velocity)
            engine.particles.held_from = math.inf
            if self._speed is None:
                engine.near.changed()
            elif velocity is not None:
                engine.near.hurry(math.hypot(*velocity))
            elif not at_rest:
                engine.near.hurry(self._speed)
