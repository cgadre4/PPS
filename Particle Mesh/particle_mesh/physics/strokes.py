"""
Painting. What a brush adds depends on how long it is held and how far it moves, never on the number of frames that takes.
"""
import math

from particle_mesh.physics import spawner
from particle_mesh.physics.emitters import SHAPES, Shape, Stream
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.orbits import StrokeOrbits
from particle_mesh.physics.outcome import Outcome, full, outside

# A click adds one disk. Only when the button has been held for this many seconds, or the brush has moved by this part of
# its radius, does it begin to spray
SPRAY_DELAY = 0.25
SPRAY_MOVE = 0.5
# An N-body disk has at most this part of the capacity
NBODY_SHARE = 20


def disk_limit(engine: SimulationEngine) -> int | None:
    """The most particles in one disk of the brush. None: as many as one asks for."""
    return None if engine.solver.has_field else max(1, engine.capacity() // NBODY_SHARE)


def pour(engine: SimulationEngine, stream: Stream, mouth: tuple[float, float], seconds: float, charge: str = "+") -> Outcome:
    """What a nozzle at this place adds in so many seconds of the simulation. Call it before the step that simulates them."""
    pos, vel = stream.emit(*mouth, seconds, None, engine.device)
    if len(pos) == 0:
        return Outcome(0, 0)
    reach = stream.radius + 1.5 * stream.speed * seconds
    if not engine.particles.reaches_inside(*mouth, reach):
        return Outcome(len(pos), 0, outside(engine.particles.box))
    asked = len(pos)
    room = engine.editor.free_slots(asked)
    if room == 0:
        return Outcome(asked, 0, full(engine.num_active, engine.capacity()))
    pos, vel = pos[:room], vel[:room]
    wanted = None if engine.particles.contains_disk(*mouth, reach) else engine.particles.inside(pos)
    start, end = engine.editor.add(pos, vel, engine.editor.new_masses(room, charge), wanted)
    return Outcome(asked, end - start, "" if room == asked else full(engine.num_active, engine.capacity()))


class Stroke:
    """
    One press of the paint button: begin(), then spray() in every frame, then end(). Coordinates and radius are in world
    units; the radius may change on the way.
    With a potential on a lattice there is nothing to spray: the brush adds the places of a crystal (Lennard-Jones) or of one new
    body (springs) that it covers for the first time, however many particles were asked for. That body stands still until the end.
    """

    def __init__(self, engine: SimulationEngine, radius: float, count_per_disk: int, vel_mult: float = 0.0,
                 charge: str = "+", rate: float = 2.0, shape: Shape = SHAPES["disk"], angle: float = 0.0,
                 drift: tuple[float, float] = (0.0, 0.0)):
        """vel_mult, charge, drift: as for ParticleEditor.spawn. rate: stamps sprayed per real second. shape, angle: of the
        stamp, see physics.emitters. Only those that are round get orbit speeds."""
        self.engine = engine
        self.radius = radius
        limit = disk_limit(engine)
        self.count_per_disk = int(count_per_disk) if limit is None else min(int(count_per_disk), limit)
        self.vel_mult = vel_mult
        self.charge = charge
        self.rate = rate
        self.shape, self.angle, self.drift = shape, angle, drift
        self._orbits = StrokeOrbits(engine.particles, vel_mult, drift)
        self._lattice = None            # for a potential on a lattice: which places have been offered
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
        self.engine.near.still = 0
        self.engine.orbits.end_stroke(self._orbits)

    def _add(self, count, x, y):
        """`count` particles, or the crystal's places, along the way to (x, y)."""
        engine, reaches = self.engine, self.engine.particles.reaches_inside
        if not (reaches(x, y, self.radius) or reaches(*self._at, self.radius)):
            return Outcome(count, 0, outside(engine.particles.box) if count else "")
        if engine.potential.lattice:
            return self._add_places(x, y)
        if count == 0:
            return Outcome(0, 0)
        room = engine.editor.free_slots(count)
        if room == 0:
            return Outcome(count, 0, full(engine.num_active, engine.capacity()))
        centres = spawner.along(self._at, (x, y), room, engine.device)
        pos = centres + self._stamp(room)
        # What would lie outside the mesh or the walls is not wanted. Only looked for if the brush reaches over an edge
        contains = engine.particles.contains_disk
        wanted = None
        if not (contains(x, y, self.radius) and contains(*self._at, self.radius)):
            wanted = engine.particles.inside(pos)
        start, end = engine.editor.spawn(pos, self.vel_mult, self.charge, wanted, self.drift)
        if engine.potential.orbits and self.shape.turns and self.vel_mult != 0.0 and start < end:
            if end - start < room:
                centres = centres[wanted]       # the others have been left out instead of being parked
            engine.orbits.add_to_stroke(self._orbits, start, end, centres)
        return Outcome(count, end - start, "" if room == count else full(engine.num_active, engine.capacity()))

    def _stamp(self, count):
        """Places around the middle of the brush. The disk has the profile that is chosen for it."""
        engine = self.engine
        if self.shape.key == "disk":
            return spawner.disk(count, 0.0, 0.0, self.radius, engine.uniform_spawn, engine.device, soft=engine.potential.orbits)
        return self.shape.place(count, (0.0, 0.0), self.radius, self.angle, None, engine.device)

    def _add_places(self, x, y):
        engine = self.engine
        if self._lattice is None or self._lattice.spacing != engine.editor.crystal_spacing:
            self._lattice = engine.editor.new_lattice((x, y), self.shape, self.angle)
            if engine.potential.near:
                engine.near.still = self._lattice.body
        sites = self._lattice.take(x, y, self.radius, self._at)
        return engine.editor.add_places(self._lattice, sites, self.vel_mult, self.charge, self.drift)
