"""
The forces that only act between neighbours (Potential.near): bodies of springs. It is engine.near, and moves the particles in
the place of the solver while such a force is chosen. The same with either solver, whose mesh is not asked then.

A step is cut into as many substeps as the springs and the fastest particle need (kernels.near). How fast that one is comes from
the steps before, one to three frames late; whoever brings in fast ones says so with hurry(), or with changed() if he
does not know. So the last one is never as fast as it can be in a step (kernels.near.fastest): if need be the step is shorter.
"""
import math
from collections.abc import Iterator

import torch
from torch.autograd.graph import increment_version

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.interface import NO_FORCE, Push, SpringLaw, ToolForce, moving
from particle_mesh.kernels.near import NearKernels, fastest, longest_step, substeps_for
from particle_mesh.physics.orbits import Orbits
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.registry import ForceParams, Potential
from particle_mesh.physics.solver import Law, Solver
from particle_mesh.physics.sorting import SortSchedule
from particle_mesh.runtime.device import Readback
from particle_mesh.settings import Settings
from particle_mesh.view_state import ViewWindow

# What a tool and the uniform field can add to a speed in so many steps is added to the one that is known: it is that old
LATE = 3
# A step is so short that somebody who is this many times as fast could be followed: some get faster in a collision
MARGIN = 1.15
# World units per second: who is faster than this does not hold up the time for all others, but is slowed down in the end
FOLLOWED = 10_000.0


class NearForces:
    """What the engine asks of a solver.Solver while particles move, as far as it makes sense without a field."""

    def __init__(self, settings: Settings, grid: GridSpec, device: torch.device, solver: Solver):
        """solver: the one in use. It says whether those who leave the world are parked, and whether the order matters."""
        smallest = SpringLaw(1.0, 0.0, settings.param("spring_reach").low, 0.0, settings.param("spacing").low)
        most = min(settings.max_particles, settings.springs_max_particles)          # with either solver
        self._kernels = NearKernels(most, (grid.world_w, grid.world_h), smallest, device)
        self._solver = solver
        self._parts = self._kernels.warm_up()       # what is not compiled yet
        self._arriving: Readback | None = None
        self.speed: float | None = None             # of the fastest one. None: nobody knows, so the next step has to look
        self._own = 0.0                             # the same, without what only a tool or a hand is about to do
        self.way = 0.0, 0.0                         # of what a hand holds, in the next step (carry)
        self.still = 0                              # the body that is being painted: it stays where it is. 0: none

    # ------------------------------------------------------------------ getting ready

    @property
    def compiled(self) -> bool:
        """Whether a step has nothing to wait for. With a warm cache it is a second in all, so no start does it, but it is done
        when springs are chosen."""
        return self._kernels.compiled

    def warm_up(self) -> Iterator[str]:
        """Compile the kernels, a part for each item, unless that is done."""
        yield from self._parts

    def prepare_potential(self, potential: Potential, params: ForceParams) -> bool:
        """The same, a part per call. Returns whether all is there."""
        return self.compiled or next(self._parts, None) is None

    def rebuild(self, law: Law) -> None:
        """There is no kernel of a field, but other particles."""
        self.changed()

    def is_ready(self, law: Law) -> bool:
        return True

    def follow(self, law: Law) -> None:
        pass

    # ------------------------------------------------------------------ how fast they are

    def changed(self) -> None:
        """The particles are other ones, or have other speeds."""
        self.speed, self._own, self._arriving = None, 0.0, None

    def hurry(self, speed: float) -> None:
        """Some are this fast now."""
        self._own = max(self._own, speed)
        self._expect(speed)

    def _expect(self, speed):
        if self.speed is not None and speed > self.speed:
            self.speed, self._arriving = speed, None        # what is on its way does not know them

    def look(self, particles: ParticleStore) -> None:
        """Before step_length() and step(). Waits for the device, but only once for other particles."""
        if self.speed is None and particles.num_active > 0:
            vel = moving(particles.vel[:particles.num_active], particles.held_from)
            self.speed = self._own = float(torch.nan_to_num(vel.norm(dim=1), nan=0.0, posinf=0.0).max())
        elif self._arriving is not None and (found := self._arriving.poll()) is not None:
            self.speed, self._arriving = found[0], None
            self._own = self.speed

    def step_length(self, springs: SpringLaw, dt: float, uniform: tuple[float, float], tool: ToolForce) -> float:
        """How much time a step of dt takes: less, if it cannot be done in one. The time goes slower then."""
        way, speed = fastest(springs, 1.0), MARGIN * min(self._own, FOLLOWED)
        pull = LATE * _pull(uniform, tool)                  # that is the longest time in which nobody goes further than `way`
        most = 2.0 * way / (speed + math.sqrt(speed ** 2 + 4.0 * pull * way)) if speed + pull > 0.0 else math.inf
        return min(dt, longest_step(springs), most)

    def _expected(self, push, hand):
        """A speed that nobody exceeds in this step, but for what the springs do to them."""
        tool: ToolForce = push.tool
        self._expect(max(math.hypot(tool.vx, tool.vy) if tool.drag > 0.0 else 0.0, math.hypot(*hand)))  # soon others are, too
        return self.speed + LATE * _pull(push.uniform, tool) * push.dt

    # ------------------------------------------------------------------ steps

    def step(self, particles: ParticleStore, law: Law, push: Push, orbits: Orbits, window: ViewWindow | None, step: int,
             sorting: SortSchedule) -> None:
        """solver.Solver.step, after look(). push.dt: at most step_length(). The renderer counts the particles."""
        if self._solver.has_field:
            sorting.tidy(particles, step, False, self._solver)
        springs, (x, y), self.way = law.params.springs, self.way, (0.0, 0.0)
        if particles.num_active > 0:
            hand = x / push.dt, y / push.dt
            substeps = substeps_for(springs, push.dt, self._expected(push, hand))
            top = self._kernels.advance(particles, springs, push, substeps, self._solver.parks, hand, self.still)
            increment_version(particles.pos)            # ParticleStore.key() cannot see what a Taichi kernel writes
            if self._arriving is None:
                self._arriving = Readback(top)
        self._see_to_the_lost(particles)

    def refresh(self, particles: ParticleStore, law: Law, dt: float, orbits: Orbits, need_field: bool) -> None:
        """While the time stands still."""
        if self._solver.parks:
            particles.tick()

    def _see_to_the_lost(self, particles):
        if self._solver.parks:
            particles.tick()
        else:
            particles.drop_outside_soon()

    def apply_orbits(self, particles: ParticleStore, law: Law, orbits: Orbits) -> None:
        """Nothing turns around anything here."""
        orbits.forget()

    def carry(self, x: float, y: float) -> None:
        """What is held goes this way in the next step, in every part of it: what is joined to it has to follow."""
        self.way = x, y

    @staticmethod
    def furthest(springs: SpringLaw) -> float:
        """How far that can be."""
        return fastest(springs, 1.0)


def _pull(uniform, tool):
    """The most that anybody is accelerated by these two."""
    return math.hypot(*uniform) + (abs(tool.pull) + abs(tool.turn) if tool is not NO_FORCE else 0.0)
