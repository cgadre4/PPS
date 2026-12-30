"""
Tools that push matter around under the cursor. Each is a row of FORCE_TOOLS that turns the cursor and a strength into the
same few numbers, a kernels.interface.ToolForce, so that a particle pass needs only one law for all of them. The law, for a
particle at distance d <= radius from (x, y), after the kick of the step and its friction:

    w  = (1 - d^2 / radius^2)^2                                     the weight: 1 in the middle, 0 and flat at the edge
    f  = PEAK * w / radius * dt
    v += f * (pull * (x - px, y - py) + turn * (y - py, px - x))    towards the middle, and counterclockwise around it
    v += (exp(-drag * w * dt) - 1) * (v - (vx, vy))                 towards the velocity of the cursor

Further away, and for parked particles, nothing happens. There is no division by the distance: in the middle the force goes
to zero like the distance itself, so nobody is thrown out from there. PEAK makes `pull` and `turn` the largest acceleration
anywhere, at radius / sqrt(5) from the middle. The pull has the potential -(PEAK / 6) * pull * radius * (1 - d^2 / radius^2)^3,
hence the speed that a particle gains on its way through (_pull_for).
Whoever holds a tool sets SimulationEngine.tool_force in every frame, and back to NO_FORCE at the end.
"""
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from particle_mesh.kernels.interface import PEAK, ToolForce

# At strength 1 the matter under the brush follows the cursor, or comes to rest, at this rate, in 1/s. Those are seconds of the
# clock: who holds the tool turns them into those of the simulation
GRIP = 12.0
# It is not dragged faster than so many times the typical speed of the scene, however fast the hand is
FASTEST_DRAG = 3.0
# A whirl also pulls inwards, this much of what it turns, or it would only fling everything away
WHIRL_PULL = 0.6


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
    ForceTool("stir", "Swirl", "Turns everything under the brush into a whirl", "swirl", _stir),
    ForceTool("drag", "Grab", "What is under the brush moves with your hand", "drag", _drag),
    ForceTool("calm", "Calm down", "Brings everything under the brush to rest", "pause", _calm),
)})
