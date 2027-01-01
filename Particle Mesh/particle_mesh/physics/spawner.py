"""
Where new particles start and how fast. These functions only make or fill tensors; the engine adds the particles.
"""
import math

import numpy as np
import torch

from particle_mesh.kernels.interface import LATTICE_MARGIN, ROW_HEIGHT, ParticleKernels
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.runtime.device import host_buffer

# Where the force between two Lennard-Jones particles is zero, in sigma
LJ_DISTANCE = 2.0 ** (1.0 / 6.0)
SOFT_EDGE = 0.15
# Largest displacement of a painted particle from its place, along each axis, in lattice spacings
LATTICE_JITTER = 0.03
# A place with a particle closer than this is taken, in lattice spacings: 0.8 sigma
OCCUPIED_REACH = 0.8 / LJ_DISTANCE


def disk(count: int, world_x: float, world_y: float, world_radius: float, uniform: bool,
         device: torch.device, soft: bool = False) -> torch.Tensor:
    """Positions in a disk: evenly over its area, or (uniform False) denser towards the centre. soft: that one fades out
    towards its edge, over the outer SOFT_EDGE of its radius."""
    if uniform:
        r = torch.sqrt(torch.rand(count, device=device)) * world_radius
    elif soft:
        r = soft_radii(torch.rand(count, device=device)) * world_radius
    else:
        r = torch.rand(count, device=device) * world_radius
    theta = torch.rand(count, device=device) * 2 * math.pi
    pos = torch.empty((count, 2), device=device)
    pos[:, 0] = world_x + r * torch.cos(theta)
    pos[:, 1] = world_y + r * torch.sin(theta)
    return pos


def soft_radii(u: torch.Tensor) -> torch.Tensor:
    """Distances from the middle of a disk of radius 1, for random numbers from 0 to 1. As many at every one up to the edge zone,
    and evenly fewer from there to none: the inverse of how many are further in."""
    beyond = u * (1.0 - 0.5 * SOFT_EDGE)        # how many are further out
    return torch.where(beyond < 0.5 * SOFT_EDGE, 1.0 - torch.sqrt(2.0 * SOFT_EDGE * beyond), 1.0 - 0.5 * SOFT_EDGE - beyond)


def along(start: tuple[float, float], end: tuple[float, float], count: int, device: torch.device) -> torch.Tensor:
    """(count, 2) points, evenly spread over the way from start to end."""
    t = (torch.arange(count, device=device) + torch.rand(count, device=device)).div_(count)
    (x0, y0), (x, y) = start, end
    return torch.stack((t * (x - x0) + x0, t * (y - y0) + y0), dim=1)


def crystal_count(radius: float, spacing: float) -> int:
    """About how many places of a hexagonal lattice a disk covers."""
    return max(1, round(math.pi * radius ** 2 / (ROW_HEIGHT * spacing ** 2)))


class Lattice:
    """
    The places of one hexagonal lattice over the whole world, and which of them one brush stroke has already offered to
    new particles. It is anchored to the world and not to the brush, so that every stroke continues the same crystal.
    """

    def __init__(self, world_w: float, world_h: float, spacing: float):
        self.spacing = spacing
        # Every place is a quarter of a spacing or more away from the edges, which is more than the jitter
        self.rows = max(1, int(world_h / (ROW_HEIGHT * spacing)))
        self.columns = max(1, int(world_w / spacing))
        self._offered = np.zeros((self.rows, self.columns), dtype=bool)

    def take(self, x: float, y: float, radius: float, since: tuple[float, float] | None = None) -> np.ndarray:
        """The (2, n) rows and columns of the places that have not been taken before in a disk, or in all that it sweeps on
        its way from `since` to (x, y). All on the host, because their number has to be known without waiting for the GPU."""
        x0, y0 = since or (x, y)
        dx, dy = x - x0, y - y0
        height, a = ROW_HEIGHT * self.spacing, self.spacing
        first_row = max(0, int((min(y, y0) - radius) / height - 0.5))
        first_column = max(0, int((min(x, x0) - radius) / a - 1.0))
        row = np.arange(first_row, min(self.rows, int((max(y, y0) + radius) / height + 1.5)))[:, None]
        column = np.arange(first_column, min(self.columns, int((max(x, x0) + radius) / a + 1.0)))
        if not len(row) or not len(column):
            return np.empty((2, 0), dtype=np.int64)
        across, up = (column + LATTICE_MARGIN + row % 2 / 2) * a - x0, (row + 0.5) * height - y0
        t = np.clip((across * dx + up * dy) / max(dx * dx + dy * dy, 1e-12), 0.0, 1.0)      # the nearest point of the way
        inside = (across - t * dx) ** 2 + (up - t * dy) ** 2 <= radius ** 2
        offered = self._offered[row[0, 0]:row[-1, 0] + 1, column[0]:column[-1] + 1]
        new = np.stack(np.nonzero(inside & ~offered))
        offered |= inside
        return new + [[first_row], [first_column]]

    def within(self, left: float, bottom: float, right: float, top: float) -> np.ndarray:
        """The (2, n) rows and columns of all places in a rectangle, taken before or not."""
        height, a = ROW_HEIGHT * self.spacing, self.spacing
        row = np.arange(max(0, int(bottom / height - 0.5)), min(self.rows, int(max(top, 0.0) / height + 1.5)))
        column = np.arange(max(0, int(left / a - 1.0)), min(self.columns, int(max(right, 0.0) / a + 1.0)))
        sites = np.stack(np.meshgrid(row, column, indexing="ij")).reshape(2, -1)
        x, y = self.middles(sites)
        return sites[:, (x >= left) & (x < right) & (y >= bottom) & (y < top)]

    def middles(self, sites: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """(x, y) of these places."""
        row, column = sites
        return (column + LATTICE_MARGIN + row % 2 / 2) * self.spacing, (row + 0.5) * ROW_HEIGHT * self.spacing


def lattice_places(lattice: Lattice, sites: np.ndarray, particles: ParticleStore, kernels: ParticleKernels,
                   jitter: float = LATTICE_JITTER) -> tuple[torch.Tensor, torch.Tensor]:
    """The (n, 2) positions of the sites that Lattice.take returned, slightly displaced at random, and a bool mask of
    those where there is room, and which are within the walls. One pass over the particles, and no wait."""
    device = particles.device
    host = host_buffer(sites.shape, torch.int64)
    host.copy_(torch.from_numpy(sites))
    row, column = host.to(device, non_blocking=device.type == "cuda")
    pos = torch.stack((column + LATTICE_MARGIN + row % 2 / 2, (row + 0.5) * ROW_HEIGHT), dim=1)
    pos = (pos + (torch.rand((sites.shape[1], 2), device=device) * 2.0 - 1.0) * jitter) * lattice.spacing
    occupied = torch.zeros((lattice.rows, lattice.columns), dtype=torch.int32, device=device)
    kernels.mark_occupied(particles.pos, particles.num_active, lattice.spacing, OCCUPIED_REACH * lattice.spacing, occupied)
    free = occupied[row, column] == 0
    return pos, free if particles.box is None else free & particles.inside(pos)


def thermal_velocities(count: int, rms_speed: float, device: torch.device) -> torch.Tensor:
    """Random velocities as in a gas: normally distributed along each axis, with this root mean square speed."""
    return torch.randn((count, 2), device=device) * (rms_speed / math.sqrt(2.0))


def orbital_velocities(pos: torch.Tensor, ax: torch.Tensor, ay: torch.Tensor,
                       centre: tuple[float, float] | torch.Tensor, vel_mult: float) -> torch.Tensor:
    """
    The circular speeds of particles around the centre of their disk in the field they actually feel (AUDIT 2.12):
    v = sqrt(r * a_inward), clockwise, times vel_mult. centre: one for all, or an (n, 2) tensor. (ax, ay) is the field
    acceleration at those particles from a real field evaluation (the step's PM solve or direct N-body), including the new
    disk itself, existing particles, softening and force-range screening.
    """
    x, y = centre.unbind(1) if isinstance(centre, torch.Tensor) else map(float, centre)
    dx = pos[:, 0] - x                  # Python scalars: a tensor of them would wait for the GPU
    dy = pos[:, 1] - y
    r = torch.hypot(dx, dy).clamp_(min=1e-6)
    a_inward = -(ax * dx + ay * dy) / r
    speed = torch.sqrt((a_inward * r).clamp_(min=0.0)) * vel_mult
    # Clockwise tangent (sin(theta), -cos(theta)) = (dy, -dx) / r
    return torch.stack((dy / r * speed, -dx / r * speed), dim=1)
