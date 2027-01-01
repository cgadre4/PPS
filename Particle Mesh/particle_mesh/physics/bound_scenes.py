"""
How those scenes of scene_table are laid out whose particles hold on to each other: atoms and springs. The rules for a builder,
and what all of them have in common, are in scene_builders.
"""
import math

import torch

from particle_mesh.kernels.interface import ROW_HEIGHT
from particle_mesh.physics.lattice import ties
from particle_mesh.physics.orbits import Disk
from particle_mesh.physics.scene_builders import VIEW_MARGIN, SceneArea, heat, new_masses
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

# A round blob and a square one, which is turned, run into each other, and a small one falls on them: their parts of the particles
ROUND, BALL = 0.57, 0.03
TILT = 0.3                                      # of the square one
# Where their middles are, and how fast they go, (right, up): in sides of the square one, and in speeds of sound
BLOBS_AT = (-0.95, -0.14), (0.83, 0.19), (0.36, 1.55)
BLOBS_GO = (0.275, 0.0), (-0.275, 0.0), (-0.375, -0.9)


def _side(count, spacing):
    """Of the square blob, in world units."""
    return spacing * math.sqrt((1.0 - ROUND - BALL) * count)


def springs_extent(count: int, spacing: float) -> tuple[float, float]:
    """How much of the world the blobs take, all around its middle: some room for what flies off."""
    side = _side(count, spacing)
    return VIEW_MARGIN * 3.6 * side, VIEW_MARGIN * 3.2 * side


def most_springs(spacing: float, world_w: float, world_h: float) -> int:
    """How many particles of springs() fit into the world with this spacing."""
    return int(0.05 * world_w * world_h / spacing ** 2)


def springs(pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, area: SceneArea) -> list[Disk]:
    count, spacing = len(pos), area.params.springs.spacing
    if not area.potential.near:         # with springs there are no more than most_springs: closer together they would burst
        spacing = min(spacing, math.sqrt(0.05 * area.world_w * area.world_h / max(count, 1)))
    side, sound = _side(count, spacing), 2.0 * area.speed
    first, second = int(ROUND * count), count - int(BALL * count)
    for start, end, place, speed, square in zip((0, first, second), (first, second, count), BLOBS_AT, BLOBS_GO,
                                                (False, True, False), strict=True):
        if start == end:
            continue
        row, column, x, y = _blob(end - start, square, pos.device)
        c, s = (math.cos(TILT), math.sin(TILT)) if square else (1.0, 0.0)
        centre = (area.centre_x + place[0] * side, area.centre_y + place[1] * side)
        pos[start:end, 0] = (x * c - y * s) * spacing + centre[0]
        pos[start:end, 1] = (x * s + y * c) * spacing + centre[1]
        vel[start:end, 0], vel[start:end, 1] = speed[0] * sound, speed[1] * sound
        if area.ties is not None:
            area.ties[start:end] = ties(row, column, area.new_body(), square)
    shake = torch.rand(pos.shape, device=area.generator.device, generator=area.generator).sub_(0.5)
    pos.add_(shake.to(pos.device), alpha=SHAKE * spacing)
    new_masses(masses, area)
    return []


SHAKE = 0.02                # of a spacing: how far from its place somebody may start, so that every seed gives another scene


def _blob(count, square, device):
    """(rows, columns, x, y) of `count` places of a lattice: those nearest to the middle, as a disk or as a square. The columns
    are those of lattice.ties, x and y in spacings."""
    half = int(0.5 * math.sqrt(count) * (1.0 if square else 1.3)) + 2
    line = torch.arange(-half, half + 1, device=device)
    row, column = (t.reshape(-1) for t in torch.meshgrid(line, line, indexing="ij"))
    x, y = (column, row) if square else (column + row % 2 / 2.0, row * ROW_HEIGHT)
    far = torch.maximum(x.abs(), y.abs()) if square else torch.hypot(x, y)
    nearest = far.sort(stable=True).indices[:count]
    row, column, x, y = (t[nearest] for t in (row, column, x, y))
    return row, column if square else column - row // 2, x, y
