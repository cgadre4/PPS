"""
The orbit speeds of new disks. A disk is to turn at the speed that balances the field it feels, its own mass included, so
the speeds can only be set once a step has solved for that field, which then costs no solve of its own (AUDIT §8 F04).

A disk that is added on its own gets them once, in the next step. While a brush stroke lasts, its disks keep growing, so all
of its particles get theirs again in every step, each around the centre of the disk that it was painted in.
"""
from collections.abc import Callable
from typing import NamedTuple

import torch

from particle_mesh.kernels.interface import ALIVE_MIN
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.spawner import orbital_velocities
from particle_mesh.runtime.device import const_tensor

# Particles per piece of the work, which bounds the memory it takes
CHUNK = 1 << 22
# Of a longer stroke only this many particles, the last ones, follow the field
STROKE_LIMIT = 2_000_000

# The acceleration (ax, ay) at some of the particles, given as a slice or as a tensor of slots
Field = Callable[[slice | torch.Tensor], tuple[torch.Tensor, torch.Tensor]]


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

    def __init__(self, particles: ParticleStore, vel_mult: float):
        self.vel_mult = vel_mult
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

    def apply(self, particles: ParticleStore, field: Field, dt: float) -> None:
        """Set their speeds. Those that are gone or parked get none, without asking the GPU which ones that are. dt: of the
        step whose kick comes next."""
        slots = self._slots.index.clamp(min=0)
        pos, old = particles.pos[slots], particles.vel[slots]
        ax, ay = field(slots)
        new = orbital_velocities(pos, ax, ay, self._centres, self.vel_mult)
        # A step changes the velocity first and the position with the new one, so its velocities belong to half a step
        # earlier. Once that does not matter, but in every step anew it would let the disk shrink by 2 % per second
        new -= 0.5 * dt * torch.stack((ax, ay), dim=1)
        there = (self._slots.index >= 0) & (pos[:, 0] >= ALIVE_MIN)
        # Added, not assigned: all that are gone share slot 0, which belongs to somebody else
        particles.vel.index_add_(0, slots, torch.where(there[:, None], new - old, 0.0))
        self.fresh = False


class Orbits:
    """Everything that waits for the next field. Give it one with apply()."""

    def __init__(self, particles: ParticleStore):
        self._particles = particles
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

    def apply(self, field: Field, dt: float = 0.0) -> None:
        """Set the speeds of everybody who waits for them in this field. dt: of the step that is going on."""
        for disk in self.disks:
            self._turn(disk, field)
        self.disks.clear()
        for stroke in self.strokes:
            stroke.apply(self._particles, field, dt)
        self._drop_ended()

    def _drop_ended(self):
        self.strokes = [stroke for stroke in self.strokes if stroke.fresh or not stroke.ended]

    def _turn(self, disk, field):
        """In pieces: a start scene (physics.scenes) can be as large as the arrays."""
        for start in range(disk.start, disk.end, CHUNK):
            part = slice(start, min(start + CHUNK, disk.end))
            pos = self._particles.pos[part]
            speeds = orbital_velocities(pos, *field(part), disk.centre, disk.vel_mult)
            if disk.drift != (0.0, 0.0):
                speeds += const_tensor(disk.drift, speeds.device, speeds.dtype)
            self._particles.vel[part] = speeds * (pos[:, :1] >= ALIVE_MIN)     # parked ones stay at rest
