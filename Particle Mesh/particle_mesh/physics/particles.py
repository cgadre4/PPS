"""
The particles: their preallocated arrays, sorting, and everything that adds or removes some.

The live ones fill the first num_active slots, in no particular order. With a fused kernel backend, particles that left
the mesh or were erased stay among them as parked slots (kernels.interface) until the next sort or compaction. The arrays
are swapped with spare ones by every sort and compaction, so never keep a reference to them across a step.
"""
import math

import torch
from torch.autograd.graph import increment_version

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.interface import ALIVE_MIN, PARKED_KEY, ParticleKernels
from particle_mesh.runtime.device import AsyncCounter, const_tensor

MAX_TILES = 1 << 16         # sort keys are int16


class ParticleStore:
    def __init__(self, capacity: int, grid: GridSpec, device: torch.device, kernels: ParticleKernels):
        """grid: the mesh (geometry.GridSpec). kernels: the particle backend (kernels.make_backend)."""
        self.device = device
        self.kernels = kernels
        self.regrid(grid)

        self.pos = torch.zeros((capacity, 2), device=device)
        self.vel = torch.zeros((capacity, 2), device=device)
        self.masses = torch.zeros(capacity, dtype=torch.int8, device=device)    # doubles as the +/-1 charge
        self._spare = None              # swap arrays for sorting and compaction, allocated on first use
        self.num_active = 0             # slots in use, parked ones included
        self.escaped = torch.zeros(1, dtype=torch.int32, device=device)     # particles parked since the last compaction
        self._escaped_seen = AsyncCounter(self.escaped)
        self._id = object()

    def regrid(self, grid: GridSpec) -> None:
        """Put the particles on another mesh of the same world. None of them moves; only the tiles they are sorted by
        change, so sort soon."""
        self.grid = grid
        self.size = (grid.world_w, grid.world_h)
        # Particles are sorted by tiles of tile x tile cells: the finest whose count fits an int16 key (8 cells on
        # 2048^2, 32 on 8192^2). int16 argsort is ~1.7x faster than float cell keys (AUDIT §8 F13) and ~2x faster than
        # int32 (AUDIT §9 B3).
        self.tile = 1
        while math.ceil(grid.width / self.tile) * math.ceil(grid.height / self.tile) > MAX_TILES:
            self.tile *= 2
        self.tiles_x = math.ceil(grid.width / self.tile)
        self.tiles_y = math.ceil(grid.height / self.tile)

    @property
    def live_count(self) -> int:
        """Particles on the mesh, as far as the host knows without waiting: escapes show up a few steps late."""
        return self.num_active - self._escaped_seen.value

    def key(self) -> tuple:
        """
        Changes whenever the particles' positions, masses or number may have changed through PyTorch: a tensor's
        _version counts in-place writes, also through views and out=. Writes by Taichi kernels do not count, so
        whoever launches one that moves particles has to call increment_version, or take the key again afterwards.
        """
        return (self._id, self.pos.data_ptr(), self.pos._version, self.masses.data_ptr(), self.masses._version,
                self.num_active)

    def inside(self, positions: torch.Tensor) -> torch.Tensor:
        """Bool mask of the (M, 2) positions on the mesh, [0, size); false for NaN."""
        size = const_tensor(self.size, positions.device, positions.dtype)
        return ((positions >= 0) & (positions < size)).all(dim=1)

    def contains_disk(self, x: float, y: float, radius: float) -> bool:
        """Whether every point of a disk is on the mesh, with a cell to spare for float32 rounding. Known without asking
        the GPU, unlike inside()."""
        margin = radius + self.grid.cell_size
        return margin <= x <= self.size[0] - margin and margin <= y <= self.size[1] - margin

    def tick(self) -> None:
        """Call once per step: lets live_count follow the number of parked particles, without a sync."""
        self._escaped_seen.poll()

    # ------------------------------------------------------------------ adding

    def free_slots(self, capacity: int, wanted: int) -> int:
        """How many of `wanted` more particles fit below `capacity`. Drops the parked ones first (one sync) if those are
        in the way."""
        if self.num_active + wanted > capacity:
            self.drop_parked()
        return max(0, min(wanted, capacity - self.num_active))

    def append(self, pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor) -> tuple[int, int]:
        """Add particles at the end; the caller has clipped them to free_slots(). Returns their (start, end) range."""
        start, end = self.num_active, self.num_active + len(pos)
        self.pos[start:end] = pos
        self.vel[start:end] = vel
        self.masses[start:end] = masses
        self.num_active = end
        return start, end

    # ------------------------------------------------------------------ removing and reordering

    def _take(self, order):
        """Make the slots listed in `order` the new particles 0..len(order), gathering straight into the spare arrays
        and swapping those in: one index pass, no copy back. `order` must leave out every parked slot."""
        n, kept = self.num_active, len(order)
        if self._spare is None:
            self._spare = tuple(torch.empty_like(t) for t in (self.pos, self.vel, self.masses))
        current = (self.pos, self.vel, self.masses)
        for source, target in zip(current, self._spare, strict=True):
            torch.index_select(source[:n], 0, order, out=target[:kept])
        self.pos, self.vel, self.masses = self._spare
        self._spare = current
        self.num_active = kept
        self.escaped.zero_()
        self._escaped_seen.reset()

    def _live(self):
        return self.pos[:self.num_active, 0] >= ALIVE_MIN

    def keep(self, mask: torch.Tensor) -> bool:
        """Delete the particles whose mask (bool, (num_active,)) is false, and the parked ones. The rest stay in order.
        One sync. Returns whether anything was removed."""
        return self._compact(mask & self._live() if self.kernels.fused else mask)

    def park_disk(self, x: float, y: float, radius: float) -> None:
        """Delete the particles within radius of (x, y) without a sync and without moving the others: they are parked, as
        a fused pass does with escapes. Only for particles that such a pass advances."""
        self.kernels.park_disk(self, x, y, radius)
        increment_version(self.pos)         # key() cannot see what a Taichi kernel writes

    def _compact(self, mask):
        """keep(), for a mask that is already false for every parked slot."""
        kept = int(mask.sum())
        if kept == self.num_active:
            return False
        self._take(mask.nonzero().squeeze(1))
        return True

    def drop_parked(self) -> bool:
        """Delete the parked particles now, so that num_active is exact (one sync)."""
        return int(self.escaped.item()) > 0 and self._compact(self._live())

    def drop_outside(self) -> bool:
        """Delete the particles outside the mesh (one sync): for steps that do not park their escapes."""
        return self._compact(self.inside(self.pos[:self.num_active]))

    def sort(self) -> None:
        """Reorder the particles by tile, which makes deposit and gather 2-4x faster (they then walk the grids
        coherently), and drop the parked ones."""
        n = self.num_active
        if n == 0:
            return
        keys = self.kernels.sort_keys(self.pos, n, self.grid.cell_size * self.tile, self.tiles_x, self.tiles_y)
        order = torch.argsort(keys)
        if self.kernels.fused:
            # Parked slots sorted to the end. Counting their keys, rather than trusting `escaped`, means that no live
            # particle can ever be cut off with them. One small sync per sort.
            order = order[:n - int((keys == PARKED_KEY).sum())]
        self._take(order)
