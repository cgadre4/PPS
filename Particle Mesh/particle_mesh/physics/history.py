"""
Undo and redo of edits: snapshots of the particles on the device, as many as a memory budget allows. The engine makes and
restores them (SimulationEngine.snapshot); here are only the two lists.
"""
from typing import NamedTuple

import torch

from particle_mesh.physics.engine import SimulationEngine, Snapshot
from particle_mesh.runtime.device import empty_cache

MAX_LEVELS = 20


class Restored(NamedTuple):
    label: str              # of the edit
    sim_time: float         # that the simulation has gone back to, or forward
    reversible: bool        # False: there was no room for the way back


class _Level(NamedTuple):
    label: str
    snapshot: Snapshot


class History:
    """
    Undo goes back to the moment before an edit, so it throws away what has been simulated since. That is why it is
    reversible itself: it first puts the present on the redo list. Both lists together stay within the budget; the levels
    that are farthest away go first.
    """

    def __init__(self, engine: SimulationEngine, budget_bytes: int):
        self.engine = engine
        self.budget = budget_bytes
        self._undo: list[_Level] = []       # the last one is the next one to be restored
        self._redo: list[_Level] = []

    def record(self, label: str) -> bool:
        """Call before an edit. Returns False if not even one snapshot fits: the edit cannot be undone then, and neither
        can earlier ones."""
        self._redo.clear()
        snapshot = self._snapshot()
        if snapshot is None and self._undo and self.engine.snapshot_bytes <= self.budget:
            self._undo.clear()              # the device is full, so make room and try again
            empty_cache(self.engine.device)
            snapshot = self._snapshot()
        if snapshot is None:
            self._undo.clear()
            return False
        self._undo.append(_Level(label, snapshot))
        del self._undo[:-MAX_LEVELS]
        return True

    def undo(self) -> Restored | None:
        """Back to before the last edit. None: there is nothing to undo."""
        return self._restore(self._undo, self._redo)

    def redo(self) -> Restored | None:
        """Undo the last undo. None: there is nothing to redo."""
        return self._restore(self._redo, self._undo)

    @property
    def undo_potential(self) -> str | None:
        """The force law that undo() leads to."""
        return self._undo[-1].snapshot.potential if self._undo else None

    @property
    def redo_potential(self) -> str | None:
        return self._redo[-1].snapshot.potential if self._redo else None

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def _restore(self, source, back):
        if not source:
            return None
        level = source.pop()
        present = self._snapshot(level.snapshot.nbytes)
        if present is None:
            back.clear()                    # what they lead to does not follow from the restored state any more
        else:
            back.append(_Level(level.label, present))
        self.engine.restore(level.snapshot)
        return Restored(level.label, level.snapshot.sim_time, present is not None)

    def _snapshot(self, in_use=0):
        """A snapshot of the present, or None if the budget, of which `in_use` bytes are taken, or the device has no room
        for it. Drops the farthest levels, but only if that is enough."""
        needed = self.engine.snapshot_bytes + in_use
        if needed > self.budget:
            return None
        while needed + sum(level.snapshot.nbytes for level in self._undo + self._redo) > self.budget:
            del (self._undo or self._redo)[0]
        try:
            return self.engine.snapshot()
        except torch.OutOfMemoryError:
            return None
