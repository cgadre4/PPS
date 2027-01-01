"""
The particles: their preallocated arrays, sorting, and everything that adds or removes some.

The live ones fill the first num_active slots, in no particular order. With a fused kernel backend, particles that left
the mesh or were erased stay among them as parked slots (kernels.interface) until the next sort or compaction. The arrays
are swapped with spare ones by every sort and compaction, so never keep a reference to them across a step.

A sort can be split: begin_sort() queues the work that finds the new order, and finish_sort(), some steps later, applies it.
In between the particles move on in the old order, some may be added and some parked. SortSchedule knows when it is time for one.
"""
import math
import weakref
from typing import NamedTuple, Protocol

import torch
from torch.autograd.graph import increment_version

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.interface import ALIVE_MIN, PARKED, PARKED_KEY, ParticleKernels
from particle_mesh.runtime.device import AsyncCounter, Readback, const_tensor, host_buffer, record_event

# Steps between clean-ups of particles that left the mesh, when no sort does it (SORT_INTERVAL 0)
PARKED_CLEANUP_INTERVAL = 50
# From this many particles on, SORT_INTERVAL_GAS pays: gas looks at a second grid, so the order counts for more
SORT_GAS_FROM = 50_000_000
MAX_TILES = 1 << 16         # sort keys are int16
# finish_sort() waits for the GPU after having returned this often without success: the order gets worse with every step
SORT_PATIENCE = 5
# extent() looks at no more particles than this, and leaves out this share of them on each side
EXTENT_SAMPLE = 200_000
EXTENT_SHARE = 0.01


class _Sort(NamedTuple):
    """A sort that has begun, of the first `count` slots."""
    order: torch.Tensor                 # the slots by tile, the parked ones last
    count: int
    live: torch.Tensor | None           # on the host once `event` is done: how many of them were not parked. None: all
    escaped: torch.Tensor               # what ParticleStore.escaped was then
    event: torch.Event | None           # None: everything is done already


class Tracked:
    """Slots of particles that somebody wants to find again. ParticleStore.track makes it and keeps it up to date as long as
    anyone holds on to it."""

    def __init__(self, index: torch.Tensor):
        self.index = index          # int64; -1: that particle is gone. May be replaced


class SavedParticles(NamedTuple):
    """A copy of the slots in use. ParticleStore.save makes it."""
    pos: torch.Tensor
    vel: torch.Tensor
    masses: torch.Tensor
    escaped: torch.Tensor
    escaped_seen: int           # what the host knew of `escaped`

    @property
    def nbytes(self) -> int:
        return self.pos.nbytes + self.vel.nbytes + self.masses.nbytes


class ParticleStore:
    def __init__(self, capacity: int, grid: GridSpec, device: torch.device, kernels: ParticleKernels,
                 sorts: bool = False):
        """grid: the mesh (geometry.GridSpec). kernels: the particle backend (kernels.make_backend). sorts: it will be
        sorted, so allocate the arrays for that now rather than in the middle of a step."""
        self.device = device
        self.kernels = kernels
        self._tracked = weakref.WeakSet()
        self._sort = None               # the _Sort that has begun, if any
        self._sort_checks = 0           # how often finish_sort() has looked at it
        self.regrid(grid)

        self.pos = torch.zeros((capacity, 2), device=device)
        self.vel = torch.zeros((capacity, 2), device=device)
        self.masses = torch.zeros(capacity, dtype=torch.int8, device=device)    # doubles as the +/-1 charge
        self._spare = self._allocate_spare() if sorts else None     # swap arrays for sorting and compaction
        self.num_active = 0             # slots in use, parked ones included
        self.escaped = torch.zeros(1, dtype=torch.int32, device=device)     # particles parked since the last compaction
        self._escaped_seen = AsyncCounter(self.escaped)
        self._outside = None            # Readback of how many were outside the mesh: see drop_outside_soon
        self._id = object()

    def regrid(self, grid: GridSpec) -> None:
        """Put the particles on another mesh of the same world. None of them moves; only the tiles they are sorted by
        change, so sort soon."""
        self.cancel_sort()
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

    def reaches_mesh(self, x: float, y: float, radius: float) -> bool:
        """Whether any point of a disk is on the mesh."""
        return math.hypot(x - min(max(x, 0.0), self.size[0]), y - min(max(y, 0.0), self.size[1])) < radius

    def contains_disk(self, x: float, y: float, radius: float) -> bool:
        """Whether every point of a disk is on the mesh, with a cell to spare for float32 rounding. Known without asking
        the GPU, unlike inside()."""
        margin = radius + self.grid.cell_size
        return margin <= x <= self.size[0] - margin and margin <= y <= self.size[1] - margin

    def extent(self) -> Readback:
        """Where the particles are, but for the outermost few: [left, right, bottom, top] in world units, infinite if all
        slots are parked; at least one has to be in use. Does not wait for the GPU: it is there some frames later."""
        along = self.pos[:self.num_active:-(-self.num_active // EXTENT_SAMPLE) or 1].t()
        along = torch.where(along >= ALIVE_MIN, along, torch.inf)           # parked ones last
        last = torch.isfinite(along).sum(dim=1, keepdim=True) - 1
        skipped = (last * EXTENT_SHARE).long()
        return Readback(along.sort(dim=1).values.gather(1, torch.cat((skipped, last - skipped), dim=1).clamp_(min=0)).view(4))

    def tick(self) -> None:
        """Call once per step: lets live_count follow the number of parked particles, without a sync."""
        self._escaped_seen.poll()

    # ------------------------------------------------------------------ saving

    @property
    def nbytes(self) -> int:
        """What save() takes up on the device."""
        return self.bytes_of(self.num_active)

    def bytes_of(self, count: int) -> int:
        """The same for another number of particles."""
        return sum(t.element_size() * t[:1].numel() for t in (self.pos, self.vel, self.masses)) * count

    def save(self) -> SavedParticles:
        """A copy of them on the device. Does not wait for it (2 ms for 100 million)."""
        return SavedParticles(*(t[:self.num_active].clone() for t in (self.pos, self.vel, self.masses)),
                              self.escaped.clone(), self._escaped_seen.value)

    def restore(self, saved: SavedParticles) -> None:
        """Put exactly those back, in the same slots. All that is tracked is gone."""
        self._lose_tracked()
        self.cancel_sort()
        n = len(saved.pos)
        for tensor, copy in zip((self.pos, self.vel, self.masses), saved, strict=False):
            tensor[:n] = copy
        self.num_active = n
        self.escaped.copy_(saved.escaped)
        self._escaped_seen.reset(saved.escaped_seen)

    def clear(self) -> None:
        """Delete all of them."""
        self._lose_tracked()
        self.cancel_sort()
        self.num_active = 0
        self.escaped.zero_()
        self._escaped_seen.reset()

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

    def append_some(self, pos: torch.Tensor, vel: torch.Tensor, masses: torch.Tensor, wanted: torch.Tensor,
                    park: bool) -> tuple[int, int]:
        """append(), but only of those whose `wanted` (bool, (len(pos),)) is true. How many that are is known on the device
        only. park: add the others as parked particles, which waits for nothing; only for particles that a fused pass
        advances. Otherwise they are left out, at the price of one sync."""
        if not park:
            return self.append(pos[wanted], vel[wanted], masses[wanted])
        self.escaped.add_((~wanted).sum())
        wanted = wanted[:, None]
        return self.append(torch.where(wanted, pos, PARKED), vel * wanted, masses)

    # ------------------------------------------------------------------ removing and reordering

    def _allocate_spare(self):
        return tuple(torch.empty_like(t) for t in (self.pos, self.vel, self.masses))

    def _take(self, order):
        """Make the slots listed in `order` the new particles 0..len(order), gathering straight into the spare arrays
        and swapping those in: one index pass, no copy back. The caller corrects the count of the parked ones. A sort
        that has begun is dropped, because its slots mean nothing any more."""
        self.cancel_sort()
        self._correct_tracked(order)
        n, kept = self.num_active, len(order)
        if self._spare is None:
            self._spare = self._allocate_spare()
        current = (self.pos, self.vel, self.masses)
        for source, target in zip(current, self._spare, strict=True):
            torch.index_select(source[:n], 0, order, out=target[:kept])
        self.pos, self.vel, self.masses = self._spare
        self._spare = current
        self.num_active = kept

    def track(self, index: torch.Tensor) -> Tracked:
        """Follow the particles in these slots (int64) through every sort and every deletion. Parked ones count as there
        until they are dropped."""
        tracked = Tracked(index)
        self._tracked.add(tracked)
        return tracked

    def _correct_tracked(self, order):
        """The slots in `order` become 0, 1, ...: see _take. Without a wait."""
        if not len(self._tracked):
            return
        new_slot = torch.full((self.num_active,), -1, dtype=torch.int32, device=self.device)
        new_slot[order] = torch.arange(len(order), dtype=torch.int32, device=self.device)
        for tracked in self._tracked:
            old = tracked.index
            tracked.index = torch.where(old >= 0, new_slot[old.clamp(min=0)], -1).long()

    def _lose_tracked(self):
        for tracked in self._tracked:
            tracked.index = torch.full_like(tracked.index, -1)

    def _live(self):
        return self.pos[:self.num_active, 0] >= ALIVE_MIN

    def keep(self, mask: torch.Tensor) -> bool:
        """Delete the particles whose mask (bool, (num_active,)) is false, and the parked ones. The rest stay in order.
        One sync. Returns whether anything was removed."""
        return self._compact(mask & self._live() if self.kernels.fused else mask)

    def delete_disk(self, x: float, y: float, radius: float) -> int:
        """Delete the particles within radius of (x, y), and the parked ones. One sync. Returns how many that were."""
        before, pos = self.num_active, self.pos[:self.num_active]
        dx, dy = pos[:, 0] - float(x), pos[:, 1] - float(y)
        self.keep(dx.mul_(dx).add_(dy.mul_(dy)) > float(radius) ** 2)
        return before - self.num_active

    def park_disk(self, x: float, y: float, radius: float, density: torch.Tensor | None = None, lowest: float = 0.0) -> None:
        """Delete the particles within radius of (x, y) without a sync and without moving the others: they are parked, as
        a fused pass does with escapes. Only for particles that such a pass advances. density, lowest: their deposit, to
        take them out of, and what no cell of it can be below (FusedKernels.park_disk)."""
        self.kernels.park_disk(self, x, y, radius, density, lowest)
        increment_version(self.pos)         # key() cannot see what a Taichi kernel writes

    def _compact(self, mask):
        """keep(), for a mask that is already false for every parked slot."""
        kept = int(mask.sum())
        if kept == self.num_active:
            return False
        self._take(mask.nonzero().squeeze(1))
        self.escaped.zero_()
        self._escaped_seen.reset()
        return True

    def drop_parked(self) -> bool:
        """Delete the parked particles now, so that num_active is exact (one sync)."""
        return int(self.escaped.item()) > 0 and self._compact(self._live())

    def drop_outside(self) -> bool:
        """Delete the particles outside the mesh (one sync): for steps that do not park their escapes."""
        self._outside = None
        return self._compact(self.inside(self.pos[:self.num_active]))

    def drop_outside_soon(self) -> bool:
        """drop_outside() for a solver that does not mind if they are there for a few steps more. Call it once per step: it
        only waits for the GPU when a count that has arrived meanwhile says that there are some."""
        count = self._outside.poll() if self._outside is not None else 0
        if count is None:
            return False
        if count:
            return self.drop_outside()
        self._outside = Readback((~self.inside(self.pos[:self.num_active])).sum())
        return False

    def sort_new(self, start: int, end: int) -> None:
        """Put the positions of the particles start:end into the order of their tiles. Only for new ones, whose velocities
        and masses have nothing to do with where they are, because those stay in place."""
        if start < end:
            pos = self.pos[start:end]
            keys = self.kernels.sort_keys(pos, end - start, self.grid.cell_size * self.tile, self.tiles_x, self.tiles_y)
            pos.copy_(torch.index_select(pos, 0, torch.sort(keys).indices))

    def sort(self) -> None:
        """Reorder the particles by tile, which makes deposit and gather 2-4x faster (they then walk the grids
        coherently), and drop the parked ones. Waits for the GPU: see begin_sort."""
        self.begin_sort()
        self.finish_sort(wait=True)

    @property
    def sorting(self) -> bool:
        """Whether a sort has begun and is not finished."""
        return self._sort is not None

    def begin_sort(self) -> None:
        """Queue the first half of a sort: find the new order. finish_sort() applies it. Anything else that reorders the
        particles meanwhile cancels it."""
        self.cancel_sort()
        n = self.num_active
        if n == 0:
            return
        keys = self.kernels.sort_keys(self.pos, n, self.grid.cell_size * self.tile, self.tiles_x, self.tiles_y)
        keys, order = torch.sort(keys)
        live = event = None
        if self.kernels.fused:
            # Parked slots sorted to the end. Finding their first key, rather than trusting `escaped`, means that no live
            # particle can ever be cut off with them. A search costs nothing; comparing all keys took 1.3 ms at 100M
            live = host_buffer(1, torch.int64)
            first_parked = torch.searchsorted(keys, const_tensor((PARKED_KEY,), self.device, keys.dtype))
            live.copy_(first_parked, non_blocking=True)
            event = record_event(self.device)
        self._sort = _Sort(order, n, live, self.escaped.clone(), event)
        self._sort_checks = 0

    def finish_sort(self, wait: bool = False) -> bool:
        """
        Apply the order begin_sort() asked for, if the GPU has found it by now: call this once per step until it returns
        True. Particles added since then stay behind the sorted ones, and those parked since then stay parked. After
        SORT_PATIENCE calls in vain, or with wait, it waits for the GPU.
        """
        begun = self._sort
        if begun is None:
            return False
        if begun.event is not None and not begun.event.query():
            self._sort_checks += 1
            if not wait and self._sort_checks <= SORT_PATIENCE:
                return False
            begun.event.synchronize()
        live = begun.count if begun.live is None else int(begun.live)
        order = begun.order[:live]
        if self.num_active > begun.count:
            order = torch.cat((order, torch.arange(begun.count, self.num_active, device=self.device)))
        self._take(order)
        self.escaped.sub_(begun.escaped)
        self._escaped_seen.reset(max(0, self._escaped_seen.value - (begun.count - live)))
        return True

    def cancel_sort(self) -> None:
        """Forget the sort that has begun, if any. For those who write to the arrays by hand, too: it would drop the rows
        that were parked when it began."""
        self._sort = None


class DensityStamp(Protocol):
    """What a sort needs of the solver that keeps a density of the particles."""
    def density_is_current(self, particles: ParticleStore) -> bool: ...
    def stamp_density(self, particles: ParticleStore) -> None: ...


class SortSchedule:
    """When the particles are sorted, so that the deposit and the gather hit the memory coherently."""

    def __init__(self, interval: int, gas_interval: int = 0):
        self.interval = interval        # steps from one sort to the next; 0: never
        self.gas_interval = gas_interval        # the same for SORT_GAS_FROM particles and more that are a gas; 0: no other
        self.last = 0                   # the step in which the last sort began; -inf: never were they, on this mesh

    def interval_for(self, count: int, gas: bool) -> int:
        """Steps from one sort to the next, for so many particles. gas: whether they are one that
        Pressure.wants_order."""
        return min(self.interval, self.gas_interval) if gas and self.gas_interval and count >= SORT_GAS_FROM else self.interval

    def tidy(self, particles: ParticleStore, step: int, orbits_wait: bool, solver: DensityStamp, gas: bool = False) -> None:
        """Sort when it is due, or at least drop the particles that have left the mesh. Never while new disks still wait for
        their orbit speeds (orbits_wait), because those are stored as index ranges. Call it once per step. solver: whose
        density stays valid, as the order does not matter to it. gas: see interval_for."""
        if orbits_wait:
            return
        if self.interval > 0:
            if particles.sorting:
                self._finish(particles, solver)
            elif step - self.last >= self.interval_for(particles.num_active, gas):
                # The first sort on another mesh is worth waiting for: the order is of no use at all until then. Any
                # other one is spread over two steps or more, half of its work in each, and never waits
                first = self.last == -math.inf
                self.last = step
                particles.begin_sort()
                if first or not particles.kernels.fused:
                    self._finish(particles, solver, wait=True)
        elif step % PARKED_CLEANUP_INTERVAL == 0 and particles.live_count < particles.num_active:
            particles.drop_parked()

    @staticmethod
    def _finish(particles, solver, wait=False):
        density_is_current = solver.density_is_current(particles)
        if particles.finish_sort(wait) and density_is_current:
            solver.stamp_density(particles)

    def soon(self, step: int) -> None:
        """The particles are not in the order of the last sort any more: begin another one in the next step."""
        self.last = min(self.last, step - self.interval)

    def restart(self, step: int) -> None:
        """They are in order now."""
        self.last = step

    def forget_order(self) -> None:
        """Their tiles are different ones now."""
        self.last = -math.inf
