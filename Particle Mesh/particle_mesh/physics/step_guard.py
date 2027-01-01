"""
Whether the time step suits the speeds and forces of the scene. A step moves a particle in a straight line, so it is too long
if the force turns or changes a velocity a lot within it, or if it carries atoms into each other before they feel it. Now and
then this looks at how fast the particles are and at what pulls on them, without a wait for the GPU, and at next to no cost.
"""
from collections.abc import Iterator

import torch

from particle_mesh.kernels.interface import moving
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.runtime.device import Readback

# Steps between two looks, and how many particles are looked at
EVERY = 60
SAMPLE = 200_000
# "Fast" and "strong" is what only one in a thousand exceeds: a few that have come close to each other always do
SHARE = 0.999
# With more of either in one step the energy of all grows by 10 % and more within 480 steps (AUDIT section 18)
MOST_TURN = 0.12            # change of a velocity, compared with the fast ones: an angle, if it turns them
MOST_OF_AN_ATOM = 0.15      # way, compared with the size of an atom
# The warning stays until both are below this part of that, or it would come and go, and the settings below it would jump
CALM = 0.8

TOO_LARGE = "Long time step: lower time scale or strength"


def _look(engine):
    """(2,): the speed of the fast ones, and the acceleration of those who are pulled the most."""
    n = engine.num_active
    some = slice(0, n, -(-n // SAMPLE))
    speed = moving(engine.vel[some], engine.particles.held_from).norm(dim=1)
    pull = torch.hypot(*engine.solver.pull_on(engine.particles, some))
    pull = torch.where(speed > 0.0, pull, 0.0)              # those that have left the mesh, where no field is, or are held
    last = int(SHARE * (len(speed) - 1))
    return torch.stack((speed.sort().values[last], pull.sort().values[last]))


def warm_up(engine: SimulationEngine) -> Iterator[str]:
    """torch loads the code of an operation when it is first needed."""
    if engine.num_active > 0 and engine.step_count > 0 and not engine.potential.near:
        _look(engine)
        yield "the length of a step"


class StepGuard:
    def __init__(self):
        self.fast = 0.0             # world units per second
        self.pull = 0.0             # acceleration
        self.turn = self.way = 0.0  # what a step does now: see MOST_TURN and MOST_OF_AN_ATOM
        self.too_large = ""         # a sentence for the user if the time step is too long
        self._scene = None          # engine.scene_version, whose particles these numbers are of
        self._steps, self._time = 0, 0.0
        self._next = 0              # the step after which it looks again
        self._arriving: Readback | None = None

    def update(self, engine: SimulationEngine) -> None:
        """Call it in every frame, after the step."""
        steps, seconds = engine.step_count - self._steps, engine.sim_time - self._time
        self._steps, self._time = engine.step_count, engine.sim_time
        if engine.potential.near:           # whose steps are cut as short as they have to be
            self._scene, self._arriving, self.too_large = None, None, ""
            return
        atoms = engine.potential.crowded
        if engine.scene_version != self._scene:
            self._scene, self._arriving, self.too_large = engine.scene_version, None, ""
            self.fast = self.pull = self.turn = self.way = 0.0
            # Who starts at rest is turned by any pull: let them fall first. Atoms that are too fast fly apart long before that
            self._next = self._steps + (1 if atoms else EVERY)
        found = self._arriving.poll() if self._arriving is not None else None
        if found is not None:
            self._arriving, (self.fast, self.pull) = None, found
        if steps == 1:              # with the step of now: a longer one is told about at once
            smooth = self.fast > 0.0 and not atoms and not engine.pins          # a pin is as wide as the step asks for
            self.turn = self.pull * seconds / self.fast if smooth else 0.0
            self.way = self.fast * seconds / engine.sigma if atoms else 0.0
        if steps > 0 and self._steps >= self._next and self._arriving is None and engine.num_active > 0:
            self._next = self._steps + EVERY
            self._arriving = Readback(_look(engine))
        most = CALM if self.too_large else 1.0
        self.too_large = TOO_LARGE if self.turn > most * MOST_TURN or self.way > most * MOST_OF_AN_ATOM else ""
