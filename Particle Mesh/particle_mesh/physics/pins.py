"""
Pinned masses: up to Pins.MOST heavy bodies that attract like so many particles and never move.

Matter that falls into a point crosses it in less than a step and is thrown out: with a pin of a million particles that was
84 % of what started at rest near it (AUDIT, "Pinned masses"). So a pin is a blob, as wide as the fastest matter around it
goes in WIDTH steps. Its density is (1 - d^2 / R^2)^2, and the share of its mass within d is 1 - (1 - d^2 / R^2)^3.

On the mesh a pin is added to the density for the time of the solve, and what was there is put back exactly: the picture, the
gas and everything else that reads the density know nothing of it. With exact forces pull() has the same law.
"""
import math
from collections.abc import Iterator, Sequence
from contextlib import contextmanager
from typing import NamedTuple

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.physics.outcome import Outcome
from particle_mesh.physics.registry import ForceParams, Potential
from particle_mesh.runtime.device import host_buffer

# R is this many steps of a particle that falls towards the pin. With 2, up to 10 % are thrown out, with 3 none, and 4 keeps the
# energy within 1 % of strength * mass
WIDTH = 4.0
# And at least so many cells, or the mesh would not know its shape
CELLS = 3.0


class Pin(NamedTuple):
    x: float
    y: float
    mass: float             # in particles; negative: a negative charge


class Pins:
    """Those of an engine. `items` is what an undo gives back; it may be set to any other pins."""
    MOST = 16

    def __init__(self):
        self.items: tuple[Pin, ...] = ()
        self._dt = 0.0                  # of the last step that has asked
        self._blobs = None, []          # what they were made for, and (rows, columns, density of mass 1) of each
        self._table = None, None        # the same for pull(): (4, k) x, y, mass, 1 / R^2

    def __bool__(self) -> bool:
        return bool(self.items)

    def __len__(self) -> int:
        return len(self.items)

    # ------------------------------------------------------------------ edits

    def add(self, pin: Pin, potential: Potential) -> Outcome:
        """potential: the force that is in use. Not every one goes with pins."""
        if potential.crowded:
            return Outcome(1, 0, "Pins need a force with a long range")
        if len(self.items) >= self.MOST:
            return Outcome(1, 0, f"There are {self.MOST} pins already. Remove one first")
        self.items += (pin,)
        return Outcome(1, 1)

    def near(self, x: float, y: float, radius: float) -> bool:
        """Whether there is one within radius of (x, y)."""
        return any(math.hypot(pin.x - x, pin.y - y) <= radius for pin in self.items)

    def remove(self, x: float, y: float, radius: float) -> int:
        """Remove those within radius of (x, y). Returns how many that were."""
        before = len(self.items)
        self.items = tuple(pin for pin in self.items if math.hypot(pin.x - x, pin.y - y) > radius)
        return before - len(self.items)

    def clear(self) -> None:
        self.items = ()

    def suit(self, potential: Potential) -> None:
        """What is left of them under another force: nothing if it is short, and no negative mass without charges."""
        if potential.crowded:
            self.clear()
        elif not potential.uses_charge:
            self.items = tuple(pin._replace(mass=abs(pin.mass)) for pin in self.items)

    def scale(self, factor: float) -> None:
        """All masses times that, for a scene that has fewer particles now."""
        self.items = tuple(pin._replace(mass=pin.mass * factor) for pin in self.items)

    # ------------------------------------------------------------------ what they do

    def radii(self, strength: float, cell: float, dt: float) -> tuple[float, ...]:
        """R of each, in world units. In quarters of an octave, so that a slider that is dragged does not make new blobs in
        every frame. dt: of the step; 0: that of the last one."""
        self._dt = dt or self._dt
        return tuple(self._radius(math.sqrt(abs(strength * pin.mass)) * self._dt, cell) for pin in self.items)

    @staticmethod
    def _radius(step, cell):
        return 2.0 ** (math.ceil(4.0 * math.log2(max(CELLS * cell, WIDTH * step)) - 1e-9) / 4.0)

    @contextmanager
    def on_mesh(self, density: torch.Tensor, grid: GridSpec, strength: float, dt: float) -> Iterator[None]:
        """Meanwhile their masses are part of density, whose first grid.width columns are the mesh. Afterwards it is what it was,
        to the last bit, but PyTorch counts it as written to."""
        radii = self.radii(strength, grid.cell_size, dt)
        there = []
        try:
            for pin, (rows, columns, blob) in zip(self.items, self._blobs_for(radii, density.device, grid), strict=True):
                place = density[rows, columns]
                there.append((place, place.clone()))
                place.add_(blob, alpha=pin.mass)
            yield
        finally:
            for place, before in reversed(there):       # pins may overlap: the last one goes first
                place.copy_(before)

    def _blobs_for(self, radii, device, grid):
        key = tuple((pin.x, pin.y) for pin in self.items), radii, grid
        if self._blobs[0] != key:
            self._blobs = key, [_blob(pin, radius, grid, device) for pin, radius in zip(self.items, radii, strict=True)]
        return self._blobs[1]

    def pull(self, pos: torch.Tensor, potential: Potential, params: ForceParams, strength: float, cell: float,
             dt: float) -> tuple[torch.Tensor, torch.Tensor]:
        """The acceleration (ax, ay) that they give (n, 2) positions, for a unit charge if the potential uses charges."""
        key = self.items, self.radii(strength, cell, dt)
        if self._table[0] != key:
            rows = zip(*((pin.x, pin.y, pin.mass * strength, 1.0 / radius ** 2) for pin, radius in zip(*key, strict=True)),
                       strict=True)
            self._table = key, _filled(tuple(rows), pos.device)
        x, y, mass, narrow = self._table[1]
        dx, dy = x - pos[:, :1], y - pos[:, 1:]
        squared = dx * dx + dy * dy
        d = squared.sqrt()
        factor = potential.attraction(params.unit(), d).div_(d.clamp_(min=1e-12)).mul_(mass)
        if potential.inner_mass_only:
            outside = (1.0 - squared * narrow).clamp_(min=0.0)
            factor.mul_(1.0 - outside * outside * outside)
        return (factor * dx).sum(dim=1), (factor * dy).sum(dim=1)


def _blob(pin, radius, grid, device):
    """(rows, columns, density of mass 1) on the cells that lie on the mesh."""
    spans, offsets = [], []
    for at, size in ((pin.y / grid.cell_size - 0.5, grid.height), (pin.x / grid.cell_size - 0.5, grid.width)):
        reach = radius / grid.cell_size
        first = min(max(math.ceil(at - reach), 0), size - 1)
        last = max(min(math.floor(at + reach), size - 1), first)
        spans.append(slice(first, last + 1))
        offsets.append((torch.arange(first, last + 1, device=device, dtype=torch.float32) - at) / reach)
    blob = (1.0 - offsets[0][:, None] ** 2 - offsets[1] ** 2).clamp_(min=0.0).square_()
    return *spans, blob / blob.sum().clamp_(min=1e-30)


def _filled(rows: Sequence[Sequence[float]], device: torch.device) -> torch.Tensor:
    """A small tensor of numbers that change. By way of pinned memory: anything else waits for the GPU, table[i, j] = x too."""
    host = host_buffer((len(rows), len(rows[0])), torch.float32)
    host.copy_(torch.tensor(rows, dtype=torch.float32))
    return host.to(device, non_blocking=host.is_pinned())
