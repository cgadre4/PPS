"""
What an engine does once before its first step, so that no step has to wait for it: Taichi compiles a kernel, and torch loads the
code of an operation, when it is first used.
"""
from typing import TYPE_CHECKING

import numpy as np
import torch

from particle_mesh.kernels.interface import SUMS
from particle_mesh.physics import spawner
from particle_mesh.physics.orbits import StrokeOrbits, turn_with
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.potentials import Crowding
from particle_mesh.view_state import ViewWindow

if TYPE_CHECKING:
    from particle_mesh.physics.engine import SimulationEngine


def warm_up(engine: "SimulationEngine") -> None:
    """Use everything that a step, a stroke of the brush or a change of the force can use, on two particles of its own."""
    engine.solver.warm_up(engine.particles)
    # torch loads the code of an operation when it is first used: here what only crowded potentials and their brush
    # need (30 ms and more). The brush's pass over the particles belongs to it, also in N-body mode
    crowding = Crowding(engine.device)
    crowding.update(torch.zeros((), device=engine.device), 1.0)
    crowding.reset()
    scratch = ParticleStore(2, engine.grid, engine.device, engine.kernels)
    lattice = spawner.Lattice(engine.grid.world_w, engine.grid.world_h, engine.grid.world_w)
    places, free = spawner.lattice_places(lattice, np.zeros((2, 1), dtype=np.int64), scratch, engine.kernels)
    scratch.append_some(places, spawner.thermal_velocities(1, 1.0, engine.device), engine.editor.new_masses(1), free,
                        engine.solver.parks)
    pixel = ViewWindow(0.0, 0.0, 1.0, 1, 1)
    engine.kernels.splat_view(scratch.pos, 1, pixel)          # N-body frames launch it, too
    for what in SUMS:
        engine.kernels.splat_sums(scratch, pixel, what)
    # The first stroke of the brush, and the first charges
    for uniform in (True, False):
        spawner.disk(2, 0.0, 0.0, 1.0, uniform, engine.device, soft=not uniform)
    engine.editor.new_charges(1)
    turn, stroke = turn_with(scratch, lambda where: scratch.vel[where].unbind(1)), StrokeOrbits(scratch, 1.0)
    turn(slice(0, 1), (0.0, 0.0), 1.0, (1.0, 0.0), 0.0)
    stroke.add(0, 1, spawner.along((0.0, 0.0), (1.0, 1.0), 1, engine.device))
    stroke.apply(turn, 1.0)
