"""
Where new particles start and how fast. These functions only make tensors (on `device`); the engine adds the particles.
"""
import math

import torch

# Thermal spawn velocity spread for non-gravity potentials (at vel_mult = 1)
THERMAL_SPEED = 1250.0


def start_rectangle(count: int, centre_x: float, centre_y: float, width: float, height: float,
                    device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
    """(positions, velocities) of the start scene: evenly over a rectangle, almost at rest."""
    pos = torch.empty((count, 2), device=device)
    pos[:, 0] = torch.rand(count, device=device) * width + (centre_x - width / 2.0)
    pos[:, 1] = torch.rand(count, device=device) * height + (centre_y - height / 2.0)
    return pos, (torch.rand((count, 2), device=device) - 0.5) * 10.0


def disk(count: int, world_x: float, world_y: float, world_radius: float, uniform: bool,
         device: torch.device) -> torch.Tensor:
    """Positions in a disk: evenly over its area, or (uniform False) denser towards the centre."""
    if uniform:
        r = torch.sqrt(torch.rand(count, device=device)) * world_radius
    else:
        r = torch.rand(count, device=device) * world_radius
    theta = torch.rand(count, device=device) * 2 * math.pi
    pos = torch.empty((count, 2), device=device)
    pos[:, 0] = world_x + r * torch.cos(theta)
    pos[:, 1] = world_y + r * torch.sin(theta)
    return pos


def thermal_velocities(count: int, vel_mult: float, device: torch.device) -> torch.Tensor:
    """Random velocities, the same spread in every direction."""
    return (torch.rand((count, 2), device=device) - 0.5) * THERMAL_SPEED * vel_mult


def orbital_velocities(pos: torch.Tensor, ax: torch.Tensor, ay: torch.Tensor, world_x: float, world_y: float,
                       vel_mult: float) -> torch.Tensor:
    """
    The circular speeds of a disk of particles centred on (world_x, world_y) in the field they actually feel
    (AUDIT 2.12): v = sqrt(r * a_inward), clockwise, times vel_mult. (ax, ay) is the field acceleration at those particles
    from a real field evaluation (the step's PM solve or direct N-body), including the new disk itself, existing
    particles, softening and force-range screening.
    """
    dx = pos[:, 0] - float(world_x)     # Python scalars: a tensor of them would wait for the GPU
    dy = pos[:, 1] - float(world_y)
    r = torch.hypot(dx, dy).clamp_(min=1e-6)
    a_inward = -(ax * dx + ay * dy) / r
    speed = torch.sqrt((a_inward * r).clamp_(min=0.0)) * vel_mult
    # Clockwise tangent (sin(theta), -cos(theta)) = (dy, -dx) / r
    return torch.stack((dy / r * speed, -dx / r * speed), dim=1)
