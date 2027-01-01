"""
A copy of everything that an edit can change, on the device, and the way back to it. For undo (history.History).
"""
from typing import NamedTuple

from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.orbits import Disk
from particle_mesh.physics.particles import SavedParticles
from particle_mesh.physics.scene_table import SceneChoice


class Snapshot(NamedTuple):
    """What snapshot() has found. Not the parameters."""
    solver: str                 # a key of solver.LABELS
    particles: SavedParticles
    potential: str
    crowding: tuple
    disks: tuple[Disk, ...]     # those that still wait for their speeds
    sim_time: float
    scene: SceneChoice
    walls: float                # box.Box.side

    @property
    def nbytes(self) -> int:
        """Of the device's memory."""
        return self.particles.nbytes


def snapshot_bytes(engine: SimulationEngine) -> int:
    """How much of the device's memory a snapshot() takes now."""
    return engine.particles.nbytes


def snapshot(engine: SimulationEngine) -> Snapshot:
    """A copy of everything that an edit can change. It does not wait for the device, and changes nothing."""
    return Snapshot(engine.settings.solver, engine.particles.save(), engine.potential_type, engine.crowding.save(),
                    tuple(engine.orbits.disks), engine.sim_time, engine.scene, engine.box.side)


def restore(engine: SimulationEngine, saved: Snapshot) -> None:
    """Go back to a snapshot, exactly. The parameters and the mesh stay as they are. It has to be one of the solver in use: call
    engine.use_solver() before."""
    if saved.solver != engine.settings.solver:
        raise ValueError(f"this snapshot is one of {saved.solver!r}: call use_solver() first")
    engine.particles.restore(saved.particles)
    engine.orbits.forget()
    engine.orbits.disks.extend(saved.disks)
    engine.crowding.restore(saved.crowding)
    engine.scene_version += 1
    engine.sim_time, engine.scene = saved.sim_time, saved.scene
    engine.box.place(engine, saved.walls)
    engine.solver.changed()
    engine.near.changed()
    engine.potential_type = saved.potential
    if not engine.mover.is_ready(engine.law):      # not within the next steps: atoms of another size would fly apart
        engine.precompute_kernel()
    engine.sorting.soon(engine.step_count)
