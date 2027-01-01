"""
Lattices: the places that crystals (Lattice) and bodies of springs (BodyLattice) are painted on, and how a scene without springs
becomes one body of them.
"""
import math
from typing import TYPE_CHECKING

import numpy as np
import torch

from particle_mesh.kernels.interface import LATTICE_MARGIN, ROW_HEIGHT, ParticleKernels
from particle_mesh.physics.emitters import SHAPES, Shape, half_length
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
# The same two for a body of springs, in its spacings. Its neighbours push each other if they are not at their places
BODY_JITTER = 0.01
BODY_REACH = 0.8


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

    def places(self, sites: np.ndarray, particles: ParticleStore,
               kernels: ParticleKernels) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
        """The (n, 2) positions of these sites, slightly displaced at random; a bool mask of those where there is room, and which
        are within the walls; and the ties of those that come there, or None. One pass over the particles, and no wait."""
        row, column = _on_device(sites, particles.device)
        pos = torch.stack((column + LATTICE_MARGIN + row % 2 / 2, (row + 0.5) * ROW_HEIGHT), dim=1)
        pos = (pos + _shaken(pos, LATTICE_JITTER)) * self.spacing
        occupied = torch.zeros((self.rows, self.columns), dtype=torch.int32, device=particles.device)
        kernels.mark_occupied(particles.pos, particles.num_active, self.spacing, OCCUPIED_REACH * self.spacing, occupied)
        free = occupied[row, column] == 0
        return pos, free if particles.box is None else free & particles.inside(pos), None


class BodyLattice:
    """
    The places of one body of springs, for Lattice: a lattice of its own with a place at `origin`, hexagonal or square, and turned
    by an angle. What is taken from it is joined, so there is one for each stroke, throw or picture. In its frame that origin is
    (0, 0), and its rows lie along x.
    """

    def __init__(self, world: tuple[float, float], spacing: float, origin: tuple[float, float], body: int, square: bool = False,
                 shape: Shape = SHAPES["disk"], angle: float = 0.0):
        """body: its number (ParticleEditor.new_body). shape: of what takes places. It is turned with the lattice."""
        self.spacing, self.body, self.square, self.shape = spacing, body, square, shape
        self.height = spacing if square else ROW_HEIGHT * spacing                       # from row to row
        # In the world: numbers in a tie have 16 bits, and a brush that is zoomed out reaches in from far away
        self.origin = tuple(min(max(float(at), 0.0), side) for at, side in zip(origin, world, strict=True))
        self._turn = math.cos(angle), math.sin(angle)
        ends = [self._into(x, y) for x in (0.0, world[0]) for y in (0.0, world[1])]
        # The first row and column that there can be in the world, and how many
        (self._left, self._columns), (self._low, self._rows) = (
            (math.floor(min(along) / step) - 1, math.ceil(max(along) / step) - math.floor(min(along) / step) + 3)
            for along, step in zip(zip(*ends, strict=True), (spacing, self.height), strict=True))
        self._offered = np.zeros((self._rows, self._columns), dtype=bool)

    def _into(self, x, y):
        """Into its frame."""
        (c, s), x, y = self._turn, x - self.origin[0], y - self.origin[1]
        return x * c + y * s, y * c - x * s

    def _out(self, x, y):
        c, s = self._turn
        return x * c - y * s + self.origin[0], x * s + y * c + self.origin[1]

    def _in_row(self, row):
        """How much further right its places are, in spacings."""
        return 0.0 * row if self.square else row % 2 / 2

    def _around(self, left, bottom, right, top):
        """(rows, columns) that reach into a rectangle of its frame, for broadcasting."""
        row = np.arange(max(self._low, math.floor(bottom / self.height)),
                        min(self._low + self._rows, math.ceil(top / self.height) + 1))
        column = np.arange(max(self._left, math.floor(left / self.spacing) - 1),
                           min(self._left + self._columns, math.ceil(right / self.spacing) + 1))
        return row[:, None], column

    def take(self, x: float, y: float, radius: float, since: tuple[float, float] | None = None) -> np.ndarray:
        """Lattice.take, for its shape. Those that lie outside the world are among them."""
        (x0, y0), (x, y) = self._into(*(since or (x, y))), self._into(x, y)
        row, column = self._around(min(x, x0) - radius, min(y, y0) - radius, max(x, x0) + radius, max(y, y0) + radius)
        if not len(row) or not len(column):
            return np.empty((2, 0), dtype=np.int64)
        across, up = (column + self._in_row(row)) * self.spacing, row * self.height
        inside = self.shape.covers((across - x0) / radius, (up - y0) / radius, (x - x0) / radius, (y - y0) / radius)
        first = np.array(((row[0, 0],), (column[0],)))
        offered = self._offered[first[0, 0] - self._low:, first[1, 0] - self._left:][:len(row), :len(column)]
        new = np.stack(np.nonzero(inside & ~offered))
        offered |= inside
        return new + first

    def within(self, left: float, bottom: float, right: float, top: float) -> np.ndarray:
        """Lattice.within."""
        x, y = zip(*(self._into(x, y) for x in (left, right) for y in (bottom, top)), strict=True)
        sites = np.stack(np.broadcast_arrays(*self._around(min(x), min(y), max(x), max(y)))).reshape(2, -1)
        x, y = self.middles(sites)
        return sites[:, (x >= left) & (x < right) & (y >= bottom) & (y < top)]

    def middles(self, sites: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Lattice.middles."""
        row, column = sites
        return self._out((column + self._in_row(row)) * self.spacing, row * self.height)

    def places(self, sites: np.ndarray, particles: ParticleStore,
               kernels: ParticleKernels) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Lattice.places. With torch alone: 1 ms for a million particles, by estimate."""
        row, column = _on_device(sites, particles.device)
        places = torch.stack((column + self._in_row(row), row * (self.height / self.spacing)), dim=1)
        pos = torch.stack(self._out(*((places + _shaken(places, BODY_JITTER)) * self.spacing).unbind(1)), dim=1)
        return pos, self._free(sites, row, column, particles) & particles.inside(pos), self.ties(row, column)

    def _free(self, sites, row, column, particles):
        """Whether nobody is nearer than BODY_REACH to a place. Looked at is only the rectangle that they lie in."""
        (low, left), (rows, columns) = map(int, sites.min(axis=1)), map(int, np.ptp(sites, axis=1) + 1)
        nobody = rows * columns
        taken = torch.zeros(nobody + 1, dtype=torch.bool, device=particles.device)
        for some in particles.pos[:particles.num_active].split(CHUNK):
            x, y = self._into(*some.unbind(1))
            for above in (0, 1):
                j = (y / self.height).floor() + above
                u = x / self.spacing - self._in_row(j)
                for right in (0, 1):
                    i = u.floor() + right
                    near = ((u - i) * self.spacing) ** 2 + (y - j * self.height) ** 2 < (BODY_REACH * self.spacing) ** 2
                    near &= (j >= low) & (j < low + rows) & (i >= left) & (i < left + columns)         # false for NaN
                    at = (torch.where(near, j, low).long() - low) * columns + torch.where(near, i, left).long() - left
                    taken.index_fill_(0, torch.where(near, at, nobody), True)
        return ~taken[(row - low) * columns + column - left]

    def nearest(self, pos: torch.Tensor, particles: ParticleStore) -> torch.Tensor:
        """(m, 2) rows and columns of all places with one of these (n, 2) positions next to them, which may be on any device,
        without those that are outside the world or the walls. Waits for the device."""
        nobody = self._rows * self._columns
        taken = torch.zeros(nobody + 1, dtype=torch.bool, device=particles.device)
        for piece in pos.split(CHUNK):
            piece = piece.to(particles.device)
            there = particles.on_mesh(piece)
            x, y = self._into(*torch.where(there[:, None], piece, 0.0).unbind(1))
            row = (y / self.height).round().long()
            column = (x / self.spacing - self._in_row(row)).round().long()
            taken[torch.where(there, (row - self._low) * self._columns + column - self._left, nobody)] = True
        at = taken[:nobody].nonzero().squeeze(1)
        row, column = at // self._columns + self._low, at % self._columns + self._left
        inside = particles.inside(torch.stack(self.middles((row, column)), dim=1))
        return torch.stack((row[inside], column[inside]), dim=1)

    def ties(self, row: torch.Tensor, column: torch.Tensor) -> torch.Tensor:
        """For ParticleStore.ties. Hexagonal columns are counted along a slanted line there."""
        return ties(row, column if self.square else column - row // 2, self.body, self.square)


def _on_device(sites, device):
    """(rows, columns), without a wait."""
    host = host_buffer(sites.shape, torch.int64)
    host.copy_(torch.from_numpy(sites))
    return host.to(device, non_blocking=device.type == "cuda").unbind(0)


def _shaken(places, most):
    """A random way for each, up to `most` along each axis."""
    return (torch.rand(places.shape, device=places.device) * 2.0 - 1.0) * most


def place_area(spacing: float, square: bool = False) -> float:
    """What each place of a lattice has for itself."""
    return spacing ** 2 * (1.0 if square else ROW_HEIGHT)


def place_count(shape: Shape, radius: float, spacing: float, square: bool = False) -> int:
    """About how many places of a lattice such a stamp covers."""
    height = spacing if square else ROW_HEIGHT * spacing
    if shape.half_width:            # thin ones have few rows, and one of them is in the middle
        rows, columns = (2 * int(half * radius / step) + 1
                         for half, step in ((shape.half_width, height), (half_length(shape.half_width), spacing)))
        return rows * columns
    return max(1, round(shape.area * radius ** 2 / place_area(spacing, square)))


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
        lattice = engine.editor.new_lattice((engine.universe_w / 2.0, engine.universe_h / 2.0))
        sites = lattice.nearest(pos, particles)
        if len(sites) <= room or engine.spacing >= spec.high:
            break
        engine.set_param("spacing", engine.spacing * max(1.02, 1.01 * math.sqrt(len(sites) / room)))
    row, column = sites[:room].unbind(1)
    places = torch.stack(lattice.middles((row, column)), dim=1).float()
    masses = torch.ones(len(places), dtype=torch.int8, device=places.device)
    particles.clear()
    particles.tie(True)
    particles.append(places, torch.zeros_like(places), masses, lattice.ties(row, column))
    return len(places)
