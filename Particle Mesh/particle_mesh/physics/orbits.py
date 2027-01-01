"""
The orbit speeds of new disks. A disk is to turn at the speed that balances the field it feels, its own mass included, so
the speeds can only be set once a step has solved for that field, which then costs no solve of its own (AUDIT §8 F04).

A disk that is added on its own gets them once, in the next step. While a brush stroke lasts, its disks keep growing, so all
of its particles get theirs again in every step, each around the centre of the disk that it was painted in.
"""
from collections.abc import Callable
from typing import NamedTuple, Protocol

import torch

from particle_mesh.kernels.interface import ALIVE_MIN, held
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.spawner import orbital_velocities
from particle_mesh.runtime.device import const_tensor

# Particles per piece of the work, which bounds the memory it takes
CHUNK = 1 << 22
# Of a longer stroke only this many particles, the last ones, follow the field
STROKE_LIMIT = 2_000_000

# The acceleration (ax, ay) at some of the particles, given as a slice or as a tensor of slots
Field = Callable[[slice | torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


class Turn(Protocol):
    """Gives particles their orbit speeds. Either turn_with(), or the fused kernels (ParticleMeshSolver.set_orbits), which
    take 3 ms for 100 million particles instead of 126."""

    def __call__(self, where: slice | torch.Tensor, centre: tuple[float, float] | torch.Tensor, vel_mult: float,
                 drift: tuple[float, float], kick: float) -> None:
        """The arguments are those of kernels.interface.FusedKernels.set_orbits."""


def turn_with(particles: ParticleStore, field: Field) -> Turn:
    """A Turn made of torch operations, for a field that is known at the particles only, or without fused kernels."""
    def speeds(where, pos, centre, vel_mult, drift, kick):
        ax, ay = field(where)
        new = orbital_velocities(pos, ax, ay, centre, vel_mult)
        if drift != (0.0, 0.0):
            new += const_tensor(drift, new.device, new.dtype)
        if kick != 0.0:
            new -= kick * torch.stack((ax, ay), dim=1)
        return new

    def turn(where, centre, vel_mult, drift, kick):
        if isinstance(where, slice):
            for start in range(where.start, where.stop, CHUNK):     # a start scene can be as large as the arrays
                part = slice(start, min(start + CHUNK, where.stop))
                pos = particles.pos[part]
                there = pos[:, :1] >= ALIVE_MIN                     # parked ones stay at rest
                new, old = speeds(part, pos, centre, vel_mult, drift, kick) * there, particles.vel[part]
                particles.vel[part] = torch.where(held(old, particles.held_from)[:, None], old, new)
            return
        slots = where.clamp(min=0)
        pos, old = particles.pos[slots], particles.vel[slots]
        there = (where >= 0) & (pos[:, 0] >= ALIVE_MIN) & ~held(old, particles.held_from)
        new = speeds(slots, pos, centre, vel_mult, drift, kick)
        # Added, not assigned: all that are gone share slot 0, which belongs to somebody else
        particles.vel.index_add_(0, slots, torch.where(there[:, None], new - old, 0.0))
    return turn


class Disk(NamedTuple):
    """Particles start:end, which turn around a point."""
    start: int
    end: int
    centre: tuple[float, float]
    vel_mult: float                             # times the speed of a circular orbit
    drift: tuple[float, float] = (0.0, 0.0)     # the velocity of the whole disk


class StrokeOrbits:
    """The particles of one brush stroke. The arrays are reordered while it lasts, by sorts and wherever escapes are deleted
    at once, so it knows them by their slots, which the ParticleStore keeps up to date."""

    def __init__(self, particles: ParticleStore, vel_mult: float, drift: tuple[float, float] = (0.0, 0.0)):
        """drift: the velocity of its disks."""
        self.vel_mult, self.drift = vel_mult, drift
        self.fresh = False          # some of them have no speed yet
        self.ended = False          # drop it as soon as they have
        self._slots = particles.track(torch.empty(0, dtype=torch.int64, device=particles.device))
        self._centres = torch.empty((0, 2), device=particles.device)

    def add(self, start: int, end: int, centres: torch.Tensor) -> None:
        """Particles start:end, with the (end - start, 2) centres of their disks."""
        added = torch.arange(start, end, device=centres.device)
        self._slots.index = torch.cat((self._slots.index, added))[-STROKE_LIMIT:]
        self._centres = torch.cat((self._centres, centres))[-STROKE_LIMIT:]
        self.fresh = True

    def apply(self, turn: Turn, dt: float) -> None:
        """Set their speeds. Those that are gone or parked get none, without asking the GPU which ones that are. dt: of the
        step whose kick comes next."""
        # A step changes the velocity first and the position with the new one, so its velocities belong to half a step
        # earlier. Once that does not matter, but in every step anew it would let the disk shrink by 2 % per second
        turn(self._slots.index, self._centres, self.vel_mult, self.drift, 0.5 * dt)
        self.fresh = False


class Orbits:
    """Everything that waits for the next field. Give it one with apply()."""

    def __init__(self):
        self.disks: list[Disk] = []             # as long as there are any, nothing may reorder the particles
        self.strokes: list[StrokeOrbits] = []

    @property
    def due(self) -> bool:
        """Whether any particles have no speed yet."""
        return bool(self.disks) or any(stroke.fresh for stroke in self.strokes)

    def __bool__(self) -> bool:
        """Whether apply() has anything to do."""
        return bool(self.disks or self.strokes)

    def add_to_stroke(self, stroke: StrokeOrbits, start: int, end: int, centres: torch.Tensor) -> None:
        if stroke not in self.strokes:
            self.strokes.append(stroke)
        stroke.add(start, end, centres)

    def end_stroke(self, stroke: StrokeOrbits) -> None:
        """Its particles are on their own from now on, or once the last ones have their speeds."""
        stroke.ended = True
        if not stroke.fresh:
            self._drop_ended()

    def forget(self) -> None:
        """The particles they are about are gone, or feel another force."""
        self.disks.clear()
        self.strokes.clear()

    def apply(self, turn: Turn, dt: float = 0.0) -> None:
        """Set the speeds of everybody who waits for them, with a Turn that knows the field. dt: of the step that is going
        on."""
        for disk in self.disks:
            turn(slice(disk.start, disk.end), disk.centre, disk.vel_mult, disk.drift, 0.0)
        self.disks.clear()
        for stroke in self.strokes:
            stroke.apply(turn, dt)
        self._drop_ended()

    def _drop_ended(self):
        self.strokes = [stroke for stroke in self.strokes if stroke.fresh or not stroke.ended]
