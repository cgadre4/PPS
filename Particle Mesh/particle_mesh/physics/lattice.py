"""
Lattices: the places that crystals and bodies of springs are painted on, and how a scene without springs becomes one body of
them.
"""
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from particle_mesh.kernels.interface import LATTICE_MARGIN, ROW_HEIGHT, ParticleKernels
from particle_mesh.physics.orbits import CHUNK
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.spawner import LJ_DISTANCE
from particle_mesh.runtime.device import host_buffer

if TYPE_CHECKING:
    from particle_mesh.physics.engine import SimulationEngine

# Largest displacement of a painted particle from its place, along each axis, in lattice spacings
LATTICE_JITTER = 0.03
# A place with a particle closer than this is taken, in lattice spacings: 0.8 sigma
OCCUPIED_REACH = 0.8 / LJ_DISTANCE
# Rows and columns are numbered from here in a tie, so that none is negative
ORIGIN = 20_000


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


def ties(row: torch.Tensor, column: torch.Tensor, body: int, square: bool = False) -> torch.Tensor:
    """(n, 2) int32 for ParticleStore.ties: the particles at these places of a lattice are one body. Unless it is square, each row
    begins half a spacing further right than the one below it, all the way up."""
    return torch.stack((torch.full_like(row, 2 * body + square), (row + ORIGIN) << 16 | (column + ORIGIN)), dim=1).int()


def lay(engine: "SimulationEngine", pos: torch.Tensor) -> int:
    """
    Replace all particles by a single body of springs at rest, with a particle at every place of the lattice that has one of these
    (n, 2) positions near it. If that would be more than there is room for, the spacing grows. Waits for the device. Returns how
    many there are now.
    """
    particles, spec, room = engine.particles, engine.settings.param("spacing"), engine.capacity()
    while True:
        lattice = Lattice(engine.universe_w, engine.universe_h, engine.spacing)
        sites = _occupied(lattice, pos, particles)
        if len(sites) <= room or engine.spacing >= spec.high:
            break
        engine.set_param("spacing", engine.spacing * max(1.02, 1.01 * math.sqrt(len(sites) / room)))
    row, column = sites[:room].unbind(1)
    places = torch.stack((column + LATTICE_MARGIN + row % 2 / 2, (row + 0.5) * ROW_HEIGHT), dim=1).float() * lattice.spacing
    masses = torch.ones(len(places), dtype=torch.int8, device=places.device)
    particles.clear()
    particles.tie(True)
    particles.append(places, torch.zeros_like(places), masses, ties(row, column - row // 2, engine.editor.new_body()))
    return len(places)


def _occupied(lattice, pos, particles):
    """(m, 2) rows and columns of the places that are nearest to somebody in the world, and within the walls."""
    height, a, device = ROW_HEIGHT * lattice.spacing, lattice.spacing, particles.device
    nobody = lattice.rows * lattice.columns
    taken = torch.zeros(nobody + 1, dtype=torch.bool, device=device)
    for piece in pos.split(CHUNK):
        piece = piece.to(device)
        there = particles.on_mesh(piece)
        x, y = torch.where(there[:, None], piece, 0.0).unbind(1)
        row = (y / height - 0.5).round().long().clamp(0, lattice.rows - 1)
        column = (x / a - LATTICE_MARGIN - row % 2 / 2).round().long().clamp(0, lattice.columns - 1)
        taken[torch.where(there, row * lattice.columns + column, nobody)] = True
    at = taken[:nobody].nonzero().squeeze(1)
    row, column = at // lattice.columns, at % lattice.columns
    if particles.box is not None:
        inside = particles.inside(torch.stack(((column + LATTICE_MARGIN + row % 2 / 2) * a, (row + 0.5) * height), dim=1))
        row, column = row[inside], column[inside]
    return torch.stack((row, column), dim=1)
