"""
Everything that adds or removes some of the particles, for the brush, the eraser, pictures and scripts. It is engine.editor.
"""
import math
import weakref
from typing import TYPE_CHECKING

import numpy as np
import torch

from particle_mesh.physics import spawner
from particle_mesh.physics.emitters import SHAPES, Shape
from particle_mesh.physics.lattice import BodyLattice, Lattice
from particle_mesh.physics.outcome import NOTHING_THERE, OUTSIDE, Outcome, full
from particle_mesh.physics.registry import CHARGES
from particle_mesh.runtime.device import Readback, const_tensor, host_buffer, record_event

if TYPE_CHECKING:
    from particle_mesh.physics.engine import SimulationEngine

# add_points() takes so many at once: 8 MB, which the CPU copies in less than a millisecond
PIECE = 1_000_000
MOST_BODIES = 1 << 30           # their number shares an int32 with the kind of their lattice: ParticleStore.ties


class ParticleEditor:
    def __init__(self, engine: "SimulationEngine"):
        # Weak, because the engine has the editor: with a circle, the gigabytes of an engine that nobody needs any more would stay
        # until Python looks for circles
        self.engine: SimulationEngine = weakref.proxy(engine)
        self._points = self._points_sent = None     # for add_points: pinned memory, and the event of the copy out of it
        self._bodies = 0                            # the largest number of a body of springs so far

    @property
    def is_full(self) -> bool:
        """Whether there is no room for another particle, as far as it is known."""
        return self.engine.live_count >= self.engine.capacity()

    def _full(self):
        return full(self.engine.num_active, self.engine.capacity())

    def free_slots(self, wanted: int) -> int:
        """How many of `wanted` particles may be added. If not all, this first drops the ones that have left the mesh."""
        if self.engine.num_active + wanted > self.engine.capacity():
            self.engine.flush_orbits()      # dropping particles would invalidate their index ranges
        return self.engine.particles.free_slots(self.engine.capacity(), wanted)

    def add_places(self, lattice: Lattice | BodyLattice, sites: np.ndarray, vel_mult: float = 0.0, charge: str = "+",
                   drift: tuple[float, float] = (0.0, 0.0)) -> Outcome:
        """Add the particles of a crystal or of a body at the sites that lattice.take returned, where there is room for them.
        How many that are only the GPU knows: the outcome has them `arriving`."""
        wanted = sites.shape[1]
        room = self.free_slots(wanted) if wanted else 0
        if room == 0:
            return Outcome(wanted, 0, self._full() if wanted else "")
        pos, free, ties = lattice.places(sites[:, :room], self.engine.particles, self.engine.kernels)
        self.spawn(pos, vel_mult, charge, free, drift, ties)
        return Outcome(wanted, -1, "" if room == wanted else self._full(), Readback(free.sum()))

    def spawn(self, pos: torch.Tensor, vel_mult: float = 0.0, charge: str = "+",
              wanted: torch.Tensor | None = None, drift: tuple[float, float] = (0.0, 0.0),
              ties: torch.Tensor | None = None) -> tuple[int, int]:
        """
        Add particles at (n, 2) positions, no more than free_slots() allows, with vel_mult times the potential's thermal
        speed. drift: a velocity that all of them have besides. wanted: a bool mask of those to add, for example the ones on the
        mesh. ties: as for ParticleStore.append. Returns their (start, end) range; unwanted ones are in it, but parked, where the
        steps park particles.
        """
        count, engine = len(pos), self.engine
        speed = engine.potential.thermal_speed(engine.force_params, engine.live_count + count) * vel_mult
        vel = spawner.thermal_velocities(count, speed, engine.device)
        if drift != (0.0, 0.0):
            vel += const_tensor(drift, vel.device, vel.dtype)
        engine.near.hurry(math.hypot(*drift))
        return self.add(pos, vel, self.new_masses(count, charge), wanted, ties)

    def add(self, pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, wanted: torch.Tensor | None = None,
            ties: torch.Tensor | None = None) -> tuple[int, int]:
        """Append new particles, or, if `wanted` (a bool mask) is given, those of them. Returns their (start, end)."""
        particles, solver = self.engine.particles, self.engine.solver
        current = solver.is_current(particles)
        if wanted is None:
            start, end = particles.append(pos, vel, masses, ties)
        else:
            start, end = particles.append_some(pos, vel, masses, wanted, park=solver.parks, ties=ties)
        if start < end:
            solver.added(particles, start, end, current)
        return start, end

    @property
    def crystal_spacing(self) -> float:
        """Distance between neighbours in the crystals that potentials on a lattice are painted as."""
        return self.engine.spacing if self.engine.potential.near else spawner.LJ_DISTANCE * self.engine.sigma

    @property
    def lays_squares(self) -> bool:
        """Whether the next lattice is a square one. That of atoms never is."""
        return self.engine.potential.near and self.engine.lattice == "square"

    def new_body(self, known: int = 0) -> int:
        """A number for a body of springs that no other has had. It is never used again, also not after an undo: what comes back
        then may have it. known: there may be bodies with numbers up to this."""
        self._bodies = max(self._bodies, known) % (MOST_BODIES - 1) + 1
        return self._bodies

    def new_lattice(self, origin: tuple[float, float], shape: Shape = SHAPES["disk"],
                    angle: float = 0.0) -> Lattice | BodyLattice:
        """Places for a stroke that begins at origin, none of them taken: those of the one crystal of the world, or those of a new
        body of springs, whose lattice is turned by the angle, in radians, like the shape that will take them."""
        engine = self.engine
        if not engine.potential.near:
            return Lattice(engine.universe_w, engine.universe_h, self.crystal_spacing)
        return BodyLattice((engine.universe_w, engine.universe_h), engine.spacing, origin, self.new_body(),
                           self.lays_squares, shape, angle if shape.half_width else 0.0)

    def end_erasing(self) -> None:
        """Call when an erase stroke has ended. The scene may be less crowded now, so that is measured again."""
        self.engine.crowding.reset()

    def remove_particles(self, world_x: float, world_y: float, world_radius: float) -> Outcome:
        """Erase the particles in a disk. With fused PM steps they are parked, which never waits for the GPU; num_active
        then still counts them until the next sort (live_count does not), and `done` is -1."""
        engine = self.engine
        if engine.num_active == 0:
            return Outcome(0, 0, NOTHING_THERE)
        if not engine.particles.reaches_mesh(world_x, world_y, world_radius):
            return Outcome(0, 0, OUTSIDE)
        engine.flush_orbits()       # a compaction would invalidate their index ranges, and parked ones have no speed
        removed = engine.solver.remove_disk(engine.particles, world_x, world_y, world_radius, engine.potential.uses_charge)
        return Outcome(removed, removed)

    def expect_points(self) -> None:
        """Prepare for add_points(), whose first call would take longer otherwise."""
        if self._points is None:
            self._points = host_buffer((PIECE, 2), torch.float32)

    def add_points(self, points: np.ndarray, wait: bool = False) -> Outcome:
        """
        Add particles at rest at the first PIECE of these (n, 2) float32 world positions, which all have to be on the mesh.
        For many of them call it once per frame with the rest, `done` further on each time: it does not wait for the device,
        and does nothing while that still reads the piece before. wait: rather wait for it.
        """
        self.expect_points()
        if self._points_sent is not None and not self._points_sent.query():
            if not wait:
                return Outcome(len(points), 0)
            self._points_sent.synchronize()
        wanted = min(len(points), PIECE)
        room = self.free_slots(wanted)
        if room > 0:
            host = self._points[:room]
            np.copyto(host.numpy(), points[:room])
            pos = host.to(self.engine.device, non_blocking=True, copy=True)
            self._points_sent = record_event(self.engine.device)
            self.add(pos, torch.zeros_like(pos), self.new_masses(room))
        return Outcome(len(points), room, "" if room == wanted else self._full())

    def new_masses(self, count: int, charge: str = "mixed", generator: torch.Generator | None = None) -> torch.Tensor:
        """Masses for new particles: 1, or, if the potential uses charges, those of `charge`: one of registry.CHARGES."""
        if charge not in CHARGES:
            raise ValueError(f"Unknown charge {charge!r}: use one of {CHARGES}")
        if self.engine.potential.uses_charge and charge == "mixed":
            return self.new_charges(count, generator)
        sign = -1 if self.engine.potential.uses_charge and charge == "-" else 1
        return torch.full((count,), sign, device=self.engine.device, dtype=torch.int8)

    def new_charges(self, count: int, generator: torch.Generator | None = None) -> torch.Tensor:
        """As many of each sign, by chance."""
        return torch.randint(0, 2, (count,), device=self.engine.device, dtype=torch.int8, generator=generator) * 2 - 1
