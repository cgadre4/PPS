"""
What a simulation starts with. A start scene fills the particle arrays in place and in pieces, because it is the one thing
that can be as large as they are (1.6 GB at 100M).
"""
import math
from collections.abc import Callable, Mapping
from types import MappingProxyType
from typing import NamedTuple

import torch

from particle_mesh.physics.orbits import CHUNK, Disk

# Two disks: radius and offset of their centres from the middle of the scene, in units of its height and (width, height)
DISK_RADIUS = 0.324
DISK_OFFSET = 0.234, 0.153
# Their speed as a part of the one that would make them circle each other, and the direction of the lower left one's
DISK_SPEED = 0.6
DISK_HEADING = 0.34, 0.94


class StartArea(NamedTuple):
    """Where a scene is to be: what the window shows at the start, in world units."""
    centre_x: float
    centre_y: float
    width: float
    height: float
    # Of two equal bodies that circle each other at this distance and share all particles. None: this potential has no
    # orbits, so nothing in the scene turns
    circling_speed: Callable[[float], float] | None
    generator: torch.Generator | None = None        # default: the device's own


# Fills the (n, 2) positions and velocities. Returns the disks that get their orbit speeds from the first field; whatever
# velocity their particles have is replaced then
Scene = Callable[[torch.Tensor, torch.Tensor, StartArea], list[Disk]]


def rectangle(pos: torch.Tensor, vel: torch.Tensor, area: StartArea) -> list[Disk]:
    """Evenly over the whole area, almost at rest."""
    pos[:, 0].uniform_(generator=area.generator).mul_(area.width).add_(area.centre_x - area.width / 2.0)
    pos[:, 1].uniform_(generator=area.generator).mul_(area.height).add_(area.centre_y - area.height / 2.0)
    _almost_at_rest(vel, area)
    return []


def two_disks(pos: torch.Tensor, vel: torch.Tensor, area: StartArea) -> list[Disk]:
    """Two turning galaxies that fall past each other. Under a potential without orbits, two disks almost at rest."""
    _almost_at_rest(vel, area)
    offset_x, offset_y = DISK_OFFSET[0] * area.width, DISK_OFFSET[1] * area.height
    speed = 0.0
    if area.circling_speed is not None:
        speed = DISK_SPEED * area.circling_speed(2.0 * math.hypot(offset_x, offset_y))
    half, disks = len(pos) // 2, []
    for start, end, side in ((0, half, -1.0), (half, len(pos), 1.0)):       # the lower left one, the upper right one
        centre = area.centre_x + side * offset_x, area.centre_y + side * offset_y
        for piece in pos[start:end].split(CHUNK):
            _fill_disk(piece, centre, DISK_RADIUS * area.height, area.generator)
        disks.append(Disk(start, end, centre, 1.0, (-side * speed * DISK_HEADING[0], -side * speed * DISK_HEADING[1])))
    return disks if area.circling_speed is not None else []


class StartScene(NamedTuple):
    key: str            # in the config file (START_SCENE), whose choices settings.py repeats
    label: str
    help: str
    icon: str           # of ui.kit.icons
    fill: Scene
    # How much of the world it takes, (width, height), around the middle of an area of this width and height
    extent: Callable[[float, float], tuple[float, float]] = lambda width, height: (width, height)


START_SCENES: Mapping[str, StartScene] = MappingProxyType({scene.key: scene for scene in (
    StartScene("two_disks", "Two galaxies", "Two turning disks that fall past each other", "galaxies", two_disks,
               extent=lambda width, height: (2.0 * (DISK_OFFSET[0] * width + DISK_RADIUS * height),
                                             2.0 * (DISK_OFFSET[1] + DISK_RADIUS) * height)),
    StartScene("rectangle", "Even sheet", "Particles everywhere on the screen, almost at rest", "sheet", rectangle),
)})


def _almost_at_rest(vel, area):
    vel.uniform_(generator=area.generator).sub_(0.5).mul_(10.0)


def _fill_disk(pos, centre, radius, generator):
    """Denser towards the centre, like spawner.disk."""
    pos.uniform_(generator=generator)
    r, angle = pos[:, 0] * radius, pos[:, 1] * (2.0 * math.pi)
    pos[:, 0] = torch.cos(angle).mul_(r).add_(centre[0])
    pos[:, 1] = angle.sin_().mul_(r).add_(centre[1])
