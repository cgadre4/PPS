"""
Another solver for the scene that goes on: which particles come along, and how strong the force has to be for them to move as
before. The engine only exchanges the machinery (SimulationEngine.use_solver).
"""
import math

import torch

from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.outcome import Outcome
from particle_mesh.physics.scene_table import scene_for
from particle_mesh.physics.solver import LABELS, settings_for


def some(count: int, wanted: int, device: torch.device) -> torch.Tensor:
    """Different rows of `count`, by chance: one from each of `wanted` equal parts. Sorted particles are thinned evenly that
    way, and there is no list of all of them, which would take a gigabyte."""
    first = torch.arange(wanted + 1, device=device) * count // wanted
    width = first.diff()
    return first[:-1] + torch.minimum((torch.rand(wanted, device=device, dtype=torch.float64) * width).long(), width - 1)


def no_room(engine: SimulationEngine, kind: str) -> str:
    """Why this scene cannot go on with that solver. "": it can. A part of a crystal is none, so all atoms have to fit."""
    if not engine.potential.lattice:
        return ""
    target = settings_for(engine.settings, kind)
    most, what = (target.springs_capacity, "particles with springs") if engine.potential.near else (target.capacity, "atoms")
    if engine.live_count <= most:
        return ""
    return (f"{LABELS[kind]}: at most {most:,} {what}. The scene \"{scene_for(engine.potential.key, engine.solver).label}\" "
            "has fewer")


def switch(engine: SimulationEngine, kind: str) -> Outcome:
    """
    Go on with another solver, a key of solver.LABELS. One with room for fewer particles gets as many as it starts with, and the
    strength of the force follows, so that everything moves as before. The caller records it for undo. The outcome's `done` is
    how many came along; 0 and a reason: nothing has changed, unless the old solver had to be made anew. The reason of one that
    worked says what is different.
    """
    engine.settle()
    count, target = engine.num_active, settings_for(engine.settings, kind)
    if reason := no_room(engine, kind):
        return Outcome(count, 0, reason)
    fewer = target.capacity < engine.capacity()
    most = (target.start_count or target.capacity) if fewer else target.capacity
    kept = min(count, target.capacity if engine.potential.lattice else most)
    rows = slice(count) if kept == count else some(count, kept, engine.device)
    old = tuple(tensor[rows].clone() for tensor in engine.particles.arrays)
    sim_time, crowding = engine.sim_time, engine.crowding.save()

    problem = engine.use_solver(kind)
    reasons = []
    if not problem and kept < count:
        reasons += hold_together(engine, count, kept, old[1])
        engine.pins.scale(kept / count)
    if not engine.has_gas and engine.pressure_model != "none":
        engine.set_pressure_model("none")
        reasons.append("Gas pressure is off: only the mesh has it")
    engine.particles.append(*old)
    engine.sim_time = sim_time
    if engine.potential.crowded:
        engine.crowding.restore(crowding)
    engine.precompute_kernel()
    if problem:
        return Outcome(count, 0, f"Not changed. {problem}" + ". Ctrl+Z brings the other particles back" * (kept < count))
    engine.scene = engine.scene._replace(count=kept) if kept else engine.scene
    return Outcome(count, kept, ". ".join(reasons))


def hold_together(engine: SimulationEngine, count: int, kept: int, vel: torch.Tensor) -> list[str]:
    """
    Set the strength with which `kept` of `count` particles pull as much together as all of them did. Where its range ends, they
    get slower instead: vel, their velocities, is written to, and what comes back says so.
    """
    potential, params = engine.potential, engine.force_params
    key = potential.params[0]           # what is in front of the law, which is linear in it
    more = potential.strength(params, count) * count / (potential.strength(params, kept) * kept)
    wanted = getattr(engine, engine.settings.param(key).attribute) * more
    share = engine.set_param(key, wanted) / wanted
    if share > 0.999999:
        return []
    vel.mul_(math.sqrt(share))
    return [f"It goes on {1.0 / math.sqrt(share):.2g} times slower: the force cannot be made any stronger"]
