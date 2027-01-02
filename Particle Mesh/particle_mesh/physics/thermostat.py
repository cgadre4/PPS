"""
A bath that keeps atoms at a temperature, whatever moves them: after each step they lose a part of their speed and get as much
back by chance as that temperature asks for (the exact step of a Langevin bath). The same after every solver and backend: a few
operations of torch. While it is off a step costs one comparison.
"""
import math
from typing import TYPE_CHECKING

import torch

from particle_mesh.kernels.interface import ALIVE_MIN, held

if TYPE_CHECKING:
    from particle_mesh.physics.engine import SimulationEngine

# How fast an atom forgets its speed, in units of sqrt(epsilon) / sigma: on the way of two atoms at the speed sqrt(epsilon)
COUPLING = 0.5


def acts(engine: "SimulationEngine") -> bool:
    """Whether the present force knows a temperature, and it is not off."""
    return "temperature" in engine.potential.params and engine.temperature > 0.0


def apply(engine: "SimulationEngine", dt: float) -> None:
    """Warm or cool the particles for a step of dt, after it: the mean of v^2 / 2 goes to temperature * epsilon. Those that are
    parked or held keep their speed. What a drag takes in the step is given back as well, or they would stay far too
    cold. Waits for nothing."""
    particles = engine.particles
    pos, vel = particles.pos[:particles.num_active], particles.vel[:particles.num_active]
    keep = math.exp(-COUPLING * math.sqrt(engine.epsilon) / engine.sigma * dt)
    left = keep * math.exp(-engine.friction * dt)       # of a speed, after the step and this
    chance = math.sqrt((1.0 - left * left) * engine.temperature * engine.epsilon)
    free = pos[:, 0] >= ALIVE_MIN
    if particles.held_from < math.inf:
        free &= ~held(vel, particles.held_from)
    vel.copy_(torch.where(free[:, None], torch.randn_like(vel).mul_(chance).add_(vel, alpha=keep), vel))
