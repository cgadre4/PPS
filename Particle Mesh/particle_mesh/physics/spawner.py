"""
Where new particles start and how fast. These functions only make or fill tensors; the engine adds the particles.
"""
import math

import torch

from particle_mesh.kernels.interface import ROW_HEIGHT

# Where the force between two Lennard-Jones particles is zero, in sigma
LJ_DISTANCE = 2.0 ** (1.0 / 6.0)
SOFT_EDGE = 0.15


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
