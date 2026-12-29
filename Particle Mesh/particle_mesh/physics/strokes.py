"""
Painting. What a brush adds depends on how long it is held and how far it moves, never on the number of frames that takes.
"""
import math

from particle_mesh.physics import spawner
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.orbits import StrokeOrbits
from particle_mesh.physics.outcome import OUTSIDE, Outcome, full

# A click adds one disk. Only when the button has been held for this many seconds, or the brush has moved by this part of
# its radius, does it begin to spray
SPRAY_DELAY = 0.25
SPRAY_MOVE = 0.5
# An N-body disk has at most this part of the capacity
NBODY_SHARE = 20


def disk_limit(engine: SimulationEngine) -> int | None:
    """The most particles in one disk of the brush. None: as many as one asks for."""
    return None if engine.solver.has_field else max(1, engine.capacity() // NBODY_SHARE)


class Stroke:
    """
    One press of the paint button: begin(), then spray() in every frame, then end(). Coordinates and radius are in world
    units; the radius may change on the way.
    With a crowded potential (Lennard-Jones) there is nothing to spray: the brush adds the places of a crystal that it
    covers for the first time, however many particles were asked for.
    """

    def __init__(self, engine: SimulationEngine, radius: float, count_per_disk: int, vel_mult: float = 0.0,
                 charge: str = "+", rate: float = 2.0):
        """vel_mult, charge: as for ParticleEditor.spawn. rate: disks sprayed per real second."""
        self.engine = engine
        self.radius = radius
        limit = disk_limit(engine)
        self.count_per_disk = int(count_per_disk) if limit is None else min(int(count_per_disk), limit)
        self.vel_mult = vel_mult
        self.charge = charge
        self.rate = rate
        self._orbits = StrokeOrbits(engine.particles, vel_mult)
        self._lattice = None            # for a crowded potential: which places have been offered
        self._at = (0.0, 0.0)           # where the brush was last
        self._held = 0.0                # seconds since begin()
        self._moved = 0.0               # way since then
        self._carry = 0.0               # part of a particle left over from the last frame

    def begin(self, x: float, y: float) -> Outcome:
        """Add one disk."""
        self._at = x, y
        return self._add(self.count_per_disk, x, y)

    def spray(self, x: float, y: float, seconds: float) -> Outcome:
        """The brush is at (x, y) now, `seconds` after the last call: add what it sprays on its way there."""
        self._moved += math.hypot(x - self._at[0], y - self._at[1])
        before, self._held = self._held, self._held + seconds
        if self._moved < SPRAY_MOVE * self.radius:
            seconds = max(0.0, self._held - max(before, SPRAY_DELAY))       # the part after the delay
        self._carry += self.rate * self.count_per_disk * seconds
        count = int(self._carry)
        self._carry -= count
        outcome = self._add(count, x, y)
        self._at = x, y
        return outcome

    def lift(self, x: float, y: float) -> None:
        """The brush goes to (x, y) without painting anything on its way."""
        self._at = x, y

    def end(self) -> None:
        """The button is up. The particles go their own way from now on."""
        self.engine.orbits.end_stroke(self._orbits)

    def _add(self, count, x, y):
        """`count` particles, or the crystal's places, along the way to (x, y)."""
        engine, reaches = self.engine, self.engine.particles.reaches_mesh
        if not (reaches(x, y, self.radius) or reaches(*self._at, self.radius)):
            return Outcome(count, 0, OUTSIDE if count else "")
        if engine.potential.crowded:
            return self._add_places(x, y)
        if count == 0:
            return Outcome(0, 0)
        room = engine.editor.free_slots(count)
        if room == 0:
            return Outcome(count, 0, full(engine.num_active, engine.capacity()))
        centres = spawner.along(self._at, (x, y), room, engine.device)
        pos = centres + spawner.disk(room, 0.0, 0.0, self.radius, engine.uniform_spawn, engine.device,
                                     soft=engine.potential.orbits)
        # What would lie outside the mesh is not wanted. Only looked for if the brush reaches over an edge
        contains = engine.particles.contains_disk
        wanted = None
        if not (contains(x, y, self.radius) and contains(*self._at, self.radius)):
            wanted = engine.particles.inside(pos)
        start, end = engine.editor.spawn(pos, self.vel_mult, self.charge, wanted)
        if engine.potential.orbits and self.vel_mult != 0.0 and start < end:
            if end - start < room:
                centres = centres[wanted]       # the others have been left out instead of being parked
            engine.orbits.add_to_stroke(self._orbits, start, end, centres)
        return Outcome(count, end - start, "" if room == count else full(engine.num_active, engine.capacity()))

    def _add_places(self, x, y):
        engine = self.engine
        if self._lattice is None or self._lattice.spacing != engine.editor.crystal_spacing:
            self._lattice = spawner.Lattice(engine.universe_w, engine.universe_h, engine.editor.crystal_spacing)
        sites = self._lattice.take(x, y, self.radius, self._at)
        return engine.editor.add_places(self._lattice, sites, self.vel_mult, self.charge)
