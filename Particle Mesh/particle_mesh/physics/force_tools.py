"""
Tools that push matter around under the cursor. Each is a row of FORCE_TOOLS that turns the cursor and a strength into the
same few numbers, a ToolForce, so that a particle pass needs only one law for all of them. The law, for a particle at
distance d <= radius from (x, y), after the kick of the step and its friction:

    w  = (1 - d^2 / radius^2)^2                                     the weight: 1 in the middle, 0 and flat at the edge
    f  = PEAK * w / radius * dt
    v += f * (pull * (x - px, y - py) + turn * (y - py, px - x))    towards the middle, and counterclockwise around it
    v += (exp(-drag * w * dt) - 1) * (v - (vx, vy))                 towards the velocity of the cursor

Further away, and for parked particles, nothing happens. There is no division by the distance: in the middle the force goes
to zero like the distance itself, so nobody is thrown out from there. PEAK makes `pull` and `turn` the largest acceleration
anywhere, at radius / sqrt(5) from the middle. The pull has the potential -(PEAK / 6) * pull * radius * (1 - d^2 / radius^2)^3,
hence the speed that a particle gains on its way through (_pull_for).
apply() is the reference in torch, for tests and for backends without fused kernels.
"""
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

import torch

from particle_mesh.kernels.interface import ALIVE_MIN

# 1 / the largest value of s (1 - s^2)^2
PEAK = 25.0 * math.sqrt(5.0) / 16.0
# Particles per piece of apply(), which bounds its temporaries
CHUNK = 1 << 22
# At strength 1 the matter under the brush follows the cursor, or comes to rest, at this rate, in 1/s
GRIP = 12.0
# It is not dragged faster than so many times the typical speed of the scene, however fast the hand is
FASTEST_DRAG = 3.0
# A whirl also pulls inwards, this much of what it turns, or it would only fling everything away
WHIRL_PULL = 0.6


class ToolForce(NamedTuple):
    """What acts on the particles within `radius` of (x, y). The weight falls from 1 in the middle to 0 at the edge."""
    x: float
    y: float
    radius: float
    pull: float = 0.0           # acceleration towards the middle; negative: away
    turn: float = 0.0           # across it, counterclockwise
    drag: float = 0.0           # 1/s, towards the velocity (vx, vy)
    vx: float = 0.0
    vy: float = 0.0


SCALARS = len(ToolForce._fields)        # that a kernel takes for it
NO_FORCE = ToolForce(0.0, 0.0, 0.0)


def weight(distance_squared: torch.Tensor, radius: float) -> torch.Tensor:
    """(1 - d^2 / radius^2)^2, and 0 from the radius on."""
    if radius <= 0.0:
        return torch.zeros_like(distance_squared)
    return (1.0 - distance_squared / (radius * radius)).clamp_(min=0.0).square_()


def apply(pos: torch.Tensor, vel: torch.Tensor, force: ToolForce, dt: float) -> None:
    """Change the velocities of (n, 2) particles, in place, by what the tool does to them in dt."""
    if force.radius <= 0.0:
        return
    for p, v in zip(pos.split(CHUNK), vel.split(CHUNK), strict=True):
        dx, dy = force.x - p[:, 0], force.y - p[:, 1]
        w = weight(dx * dx + dy * dy, force.radius).mul_(p[:, 0] >= ALIVE_MIN)
        if force.pull != 0.0 or force.turn != 0.0:
            f = w * (PEAK / force.radius * dt)
            v[:, 0] += f * (force.pull * dx + force.turn * dy)
            v[:, 1] += f * (force.pull * dy - force.turn * dx)
        if force.drag != 0.0:
            part = torch.expm1(w.mul_(-force.drag * dt))        # exactly 0 where the weight is
            v[:, 0] += part * (v[:, 0] - force.vx)
            v[:, 1] += part * (v[:, 1] - force.vy)


# (centre, radius, velocity of the cursor in world units per second, strength 0 to 1, Potential.speed_scale) -> the numbers
MakeForce = Callable[[float, float, float, tuple[float, float], float, float], ToolForce]


@dataclass(frozen=True)
class ForceTool:
    key: str
    label: str
    help: str
    icon: str                   # of ui.kit.icons
    make: MakeForce             # x, y, radius, velocity of the cursor, strength, speed scale


def _pull_for(radius: float, speed: float) -> float:
    """The pull with which a particle at rest at the edge reaches this speed in the middle, or with a minus the push with
    which one that rests near the middle has it when it leaves: speed^2 / 2 = PEAK / 6 * pull * radius."""
    return 3.0 * speed * speed / (PEAK * radius) if radius > 0.0 else 0.0


def _attract(x, y, radius, velocity, strength, speed_scale):
    return ToolForce(x, y, radius, pull=strength * _pull_for(radius, speed_scale))


def _repel(x, y, radius, velocity, strength, speed_scale):
    return ToolForce(x, y, radius, pull=-strength * _pull_for(radius, speed_scale))


def _stir(x, y, radius, velocity, strength, speed_scale):
    turn = strength * _pull_for(radius, speed_scale)
    return ToolForce(x, y, radius, pull=WHIRL_PULL * turn, turn=turn)


def _drag(x, y, radius, velocity, strength, speed_scale):
    speed = math.hypot(*velocity)
    part = min(1.0, FASTEST_DRAG * speed_scale / speed) if speed > 0.0 else 1.0
    return ToolForce(x, y, radius, drag=strength * GRIP, vx=velocity[0] * part, vy=velocity[1] * part)


def _calm(x, y, radius, velocity, strength, speed_scale):
    return ToolForce(x, y, radius, drag=strength * GRIP)


# In the order in which they are shown
FORCE_TOOLS: Mapping[str, ForceTool] = MappingProxyType({tool.key: tool for tool in (
    ForceTool("attract", "Attract", "Pulls everything under the brush towards its middle", "attract", _attract),
    ForceTool("repel", "Repel", "Blows everything under the brush away", "repel", _repel),
    ForceTool("stir", "Stir", "Turns everything under the brush into a whirl", "swirl", _stir),
    ForceTool("drag", "Drag along", "What is under the brush moves with your hand", "drag", _drag),
    ForceTool("calm", "Calm down", "Brings everything under the brush to rest", "pause", _calm),
)})
