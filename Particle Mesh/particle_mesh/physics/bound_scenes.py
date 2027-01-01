"""
How those scenes of scene_table are laid out whose particles hold on to each other: atoms and springs. The rules for a builder,
and what all of them have in common, are in scene_builders.
"""
import math

import torch

from particle_mesh.kernels.interface import ROW_HEIGHT
from particle_mesh.physics.orbits import Disk
from particle_mesh.physics.scene_builders import VIEW_MARGIN, SceneArea, dome, heat, new_masses, pieces
from particle_mesh.physics.spawner import LJ_DISTANCE

# ---------------------------------------------------------------------- atoms

def _crystal(count: int, centre: tuple[float, float], spacing: float, device: torch.device, tilt: float = 0.0,
             flat: float = 1.0, hexagon: bool = False) -> torch.Tensor:
    """(count, 2) places of a hexagonal lattice: those nearest to the centre. They fill a disk, an ellipse `flat` times as
    high as wide, or a hexagon. tilt: of the lattice, in radians. For small numbers: it sorts all candidates."""
    side = int(1.6 * math.sqrt(count / min(flat, 1.0 / flat))) + 6
    index = torch.arange(side * side, device=device)
    row, column = index // side - side // 2, index % side - side // 2
    x, y = (column + row % 2 / 2.0) * spacing, row * (ROW_HEIGHT * spacing)
    far = torch.maximum(y.abs(), x.abs() * ROW_HEIGHT + y.abs() / 2.0) if hexagon else torch.hypot(x, y / flat)
    nearest = far.sort(stable=True).indices[:count]
    x, y, c, s = x[nearest], y[nearest], math.cos(tilt), math.sin(tilt)
    return torch.stack((x * c - y * s + centre[0], x * s + y * c + centre[1]), dim=1)


def _resting_distance(count: int, area: SceneArea) -> float:
    """Of neighbours in a crystal. Less if the atoms are so large that the crystal would take more than a quarter of the
    world: they crowd each other then, but none is lost."""
    return min(LJ_DISTANCE * area.params.sigma, math.sqrt(0.25 * area.world_w * area.world_h / (max(count, 1) * ROW_HEIGHT)))


# The droplet: its part of the atoms, its speed in that of the scene, and the gap before the crystal in radii of the droplet
DROP, DROP_SPEED, DROP_GAP = 0.08, 6.0, 0.5
SLAB = 1.6                  # height of the crystal relative to its width
CHILL = 0.05                # random speeds of both: enough that every seed gives another scene


def crystal_extent(area: float) -> tuple[float, float]:
    """How much of the world the crystal and the droplet take, which cover this area together."""
    half_width, drop = math.sqrt((1.0 - DROP) * area / (math.pi * SLAB)), math.sqrt(DROP * area / math.pi)
    return VIEW_MARGIN * 2.0 * (half_width + (1.0 + DROP_GAP) * drop), VIEW_MARGIN * 2.0 * SLAB * half_width


def crystal(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    count, drop = len(pos), int(DROP * len(pos))
    spacing = _resting_distance(count, area)
    drop_radius, half_width = (math.sqrt(atoms * ROW_HEIGHT * spacing ** 2 / (math.pi * flat))
                               for atoms, flat in ((drop, 1.0), (count - drop, SLAB)))
    centre = area.centre_x + drop_radius, area.centre_y
    pos[drop:] = _crystal(count - drop, centre, spacing, pos.device, flat=SLAB)
    pos[:drop] = _crystal(drop, (centre[0] - half_width - (1.0 + DROP_GAP) * drop_radius, centre[1]), spacing, pos.device,
                          tilt=0.2)
    heat(vel, CHILL * area.speed, area)
    vel[:drop, 0] += DROP_SPEED * area.speed
    new_masses(masses, area)
    return []


# Random speeds at the cold end of the block and at the hot one, in that of the scene
COLD, HOT = 0.2, 4.0


def melt_extent(area: float) -> tuple[float, float]:
    """How much of the world the block takes, which covers this area."""
    side = math.sqrt(area / (1.5 * math.sqrt(3.0)))
    return VIEW_MARGIN * 2.0 * side, VIEW_MARGIN * math.sqrt(3.0) * side


def melt(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    spacing = _resting_distance(len(pos), area)
    pos[:] = _crystal(len(pos), area.centre, spacing, pos.device, hexagon=True)
    half_width = math.sqrt(len(pos) * ROW_HEIGHT * spacing ** 2 / (1.5 * math.sqrt(3.0)))
    along = ((pos[:, 0] - area.centre_x) / (2.0 * half_width) + 0.5).clamp(0.0, 1.0)
    heat(vel, (COLD + (HOT - COLD) * along ** 2) * area.speed, area)
    new_masses(masses, area)
    return []


# ---------------------------------------------------------------------- springs

# The two blobs: radius and places in heights of the area, how fast they turn, compared with what would hold the rim in place,
# and their speed past each other in that of two bodies which circle each other. They get no orbit speeds from the first field:
# that has the pull of the other blob in it, which wins on the near side, and the speeds would jump there
BLOB, BLOBS_AT, BLOB_TURN, BLOB_PASS = 0.22, (0.45, 0.12), 0.6, 0.5
# The side that looks at the other blob hardly turns, so that the blobs fold: where that begins, and over what length, in radii
BLOB_LAZY, BLOB_SOFT = 0.4, 0.1


def springs(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    half, radius = len(pos) // 2, BLOB * area.height
    speed = BLOB_PASS * area.circling_speed(2.0 * math.hypot(*BLOBS_AT) * area.height)
    turn = BLOB_TURN * math.sqrt(2.0) * area.circling_speed(radius) / radius
    for start, end, side in ((0, half, -1.0), (half, len(pos), 1.0)):
        centre = area.at(side * BLOBS_AT[0], side * BLOBS_AT[1])
        dome(pos[start:end], radius, centre, area)
        for p, v in pieces(pos[start:end], vel[start:end]):
            right, up = (p - p.new_tensor(centre)).unbind(1)
            # 1 where the rim is next to the other blob
            near = -side * (right * BLOBS_AT[0] + up * BLOBS_AT[1]) / (math.hypot(*BLOBS_AT) * radius)
            share = turn * torch.sigmoid((BLOB_LAZY - near) / BLOB_SOFT)
            v[:, 0], v[:, 1] = -share * up, share * right - side * speed
    new_masses(masses, area)
    return []
