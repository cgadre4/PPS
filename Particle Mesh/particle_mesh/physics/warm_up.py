"""
What an engine does once before its first step, so that no step has to wait for it: Taichi compiles a kernel, and torch loads the
code of an operation, when it is first used.
"""
import itertools
import weakref
from collections.abc import Generator, Iterator
from typing import TYPE_CHECKING

import numpy as np
import torch

from particle_mesh.kernels.interface import CARRY, HELD, LET_GO, SUMS, TAKE, holding
from particle_mesh.physics import spawner
from particle_mesh.physics.lattice import Lattice, lattice_places
from particle_mesh.physics.orbits import StrokeOrbits, turn_with
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.potentials import Crowding
from particle_mesh.view_state import ViewWindow

if TYPE_CHECKING:
    from particle_mesh.physics.engine import SimulationEngine


def steps(engine: "SimulationEngine") -> Iterator[str]:
    """
    Use everything that a step, a stroke of the brush or a change of the force can use, on two particles of its own: a part for
    each item, whose name it is. After the first one the engine can run. The rest is in the order in which it is likely to be
    needed, and what is needed earlier is compiled there and then, and not again here. It ends early with the solver that it is
    for: that could not go as long as anybody holds this.
    """
    parts = _steps(engine)
    engine.warming = weakref.ref(parts)
    return parts


def _steps(engine: "SimulationEngine") -> Generator[str, None, None]:
    solver = engine.solver.warm_up(engine.particles, engine.law)
    yield from itertools.islice(solver, 2)
    scratch = ParticleStore(2, engine.grid, engine.device, engine.kernels)
    # The first stroke of the brush, and the first charges
    lattice = Lattice(engine.grid.world_w, engine.grid.world_h, engine.grid.world_w)
    places, free = lattice_places(lattice, np.zeros((2, 1), dtype=np.int64), scratch, engine.kernels)
    scratch.append_some(places, spawner.thermal_velocities(1, 1.0, engine.device), engine.editor.new_masses(1), free,
                        engine.solver.parks)
    yield "a stroke of the brush"
    for uniform in (True, False):
        spawner.disk(2, 0.0, 0.0, 1.0, uniform, engine.device, soft=not uniform)
    engine.editor.new_charges(1)
    yield "disks"
    turn, stroke = turn_with(scratch, lambda where: scratch.vel[where].unbind(1)), StrokeOrbits(scratch, 1.0)
    turn(slice(0, 1), (0.0, 0.0), 1.0, (1.0, 0.0), 0.0)
    stroke.add(0, 1, spawner.along((0.0, 0.0), (1.0, 1.0), 1, engine.device))
    stroke.apply(turn, 1.0)
    yield "the orbits of a stroke"
    for what in (TAKE, CARRY, LET_GO):
        engine.kernels.hold(scratch, what, 1.0, 1.0, 1.0)
    with holding(scratch.pos, scratch.vel, HELD):       # the exact solver needs it
        pass
    yield "a hand that holds"
    yield from solver
    pixel = ViewWindow(0.0, 0.0, 1.0, 1, 1)
    engine.kernels.splat_view(scratch.pos, 1, pixel)          # N-body frames launch it, too
    for what in SUMS:
        engine.kernels.splat_sums(scratch, pixel, what)
        yield f"colours: {what}"
    # What only crowded potentials and their brush need. The brush's pass over the particles belongs to it, also in N-body mode
    crowding = Crowding(engine.device)
    crowding.update(torch.zeros((), device=engine.device), 1.0)
    crowding.reset()
    yield "crowds"
    if engine.potential.near:
        yield from engine.near.warm_up()
    # Here, because both import the engine
    from particle_mesh.physics import measurement, step_guard
    yield from step_guard.warm_up(engine)
    yield from measurement.warm_up(engine)
