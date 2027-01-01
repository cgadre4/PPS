"""
Undo and redo of edits. An edit of the particles keeps a snapshot of them on the device, as many as a memory budget allows; the
module snapshots makes and restores it. A changed setting keeps its two values. Here are only the two lists.
"""
from collections.abc import Callable, Mapping
from typing import NamedTuple

import torch

from particle_mesh.physics import snapshots
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.snapshots import Snapshot
from particle_mesh.runtime.device import empty_cache

MAX_SNAPSHOTS = 20
MAX_LEVELS = 100

# Of a setting: a number, a word, a tuple, or an object that only equals itself. They are only handed on here
Value = float | str | bool | tuple | object


class Restored(NamedTuple):
    label: str                      # of the edit
    sim_time: float | None          # that the simulation has gone back to, or forward. None: it has not, nor has a particle moved
    reversible: bool                # False: there was no room for the way back
    values: Mapping[str, Value]     # the settings that were set, by key
    problem: str = ""               # why nothing has changed after all: the solver of that time cannot be made


class Level(NamedTuple):
    """An edit, seen from one of its two sides."""
    label: str
    snapshot: Snapshot | None           # the particles and their force on the other side. None: the edit did not touch them
    before: Mapping[str, Value]         # what else the edit has changed, and nothing but that; may be empty
    after: Mapping[str, Value]


def _bytes(level):
    return level.snapshot.nbytes if level.snapshot is not None else 0


class History:
    """
    Undo goes back to the moment before an edit. If that touched the particles, it throws away what has been simulated since.
    That is why it is reversible itself: it first puts the present on the redo list. The snapshots of both lists together
    stay within the budget; the levels that are farthest away go first.
    """

    def __init__(self, engine: SimulationEngine, budget_bytes: int, apply: Callable[[str, Value], None] | None = None):
        """apply(key, value) sets a setting: whoever records changes of settings has to say how."""
        self.engine = engine
        self.budget = budget_bytes
        self._apply = apply
        self._undo: list[Level] = []        # the last one is the next one to be restored
        self._redo: list[Level] = []
        self._recorded = False              # whether the last record() has made the last level of _undo

    def most(self, snapshot_bytes: int) -> int:
        """How many edits can be undone at most, if each keeps so much."""
        return min(MAX_SNAPSHOTS, self.budget // max(snapshot_bytes, 1))

    # ------------------------------------------------------------------ edits

    def record(self, label: str) -> bool:
        """Call before an edit of the particles. Returns False if not even one snapshot fits: the edit cannot be undone then,
        and neither can earlier ones."""
        self._redo.clear()
        snapshot = self._snapshot()
        if snapshot is None and self._undo and snapshots.snapshot_bytes(self.engine) <= self.budget:
            self._undo.clear()              # the device is full, so make room and try again
            empty_cache(self.engine.device)
            snapshot = self._snapshot()
        self._recorded = snapshot is not None
        if snapshot is None:
            self._undo.clear()
            return False
        self._push(Level(label, snapshot, {}, {}))
        return True

    def amend(self, before: Mapping[str, Value], after: Mapping[str, Value]) -> bool:
        """Call after the edit that record() was called for, if it has changed settings, too: the values of those. Returns False,
        and does nothing, if there was no room for its snapshot, or if it is not the last level any more."""
        if self._recorded:
            self._undo[-1] = self._undo[-1]._replace(before=dict(before), after=dict(after))
        return self._recorded

    def record_change(self, label: str, before: Mapping[str, Value], after: Mapping[str, Value]) -> None:
        """Call before or after a change of settings that has touched no particle."""
        self._redo.clear()
        self._recorded = False
        self._push(Level(label, None, dict(before), dict(after)))

    def _push(self, level):
        self._undo.append(level)
        del self._undo[:-MAX_LEVELS]
        with_particles = [i for i, level in enumerate(self._undo) if level.snapshot is not None]
        if len(with_particles) > MAX_SNAPSHOTS:
            del self._undo[:with_particles[-MAX_SNAPSHOTS]]     # with what lies between the two

    # ------------------------------------------------------------------ back and forth

    def undo(self) -> Restored | None:
        """Back to before the last edit. None: there is nothing to undo."""
        return self._restore(self._undo, self._redo, "before")

    def redo(self) -> Restored | None:
        """Undo the last undo. None: there is nothing to redo."""
        return self._restore(self._redo, self._undo, "after")

    @property
    def undo_potential(self) -> str | None:
        """The force law that undo() leads to. None: the present one."""
        return self._potential(self._undo)

    @property
    def redo_potential(self) -> str | None:
        return self._potential(self._redo)

    @property
    def undo_solver(self) -> str | None:
        """The solver that undo() leads to, a key of physics.solver.LABELS, if it is another one. That takes a while."""
        return self._solver(self._undo)

    @property
    def redo_solver(self) -> str | None:
        return self._solver(self._redo)

    @staticmethod
    def _potential(levels):
        return levels[-1].snapshot.potential if levels and levels[-1].snapshot is not None else None

    def _solver(self, levels):
        solver = levels[-1].snapshot.solver if levels and levels[-1].snapshot is not None else None
        return solver if solver != self.engine.settings.solver else None

    @property
    def can_undo(self) -> bool:
        return bool(self._undo)

    @property
    def can_redo(self) -> bool:
        return bool(self._redo)

    def _restore(self, source, back, side):
        if not source:
            return None
        level = source.pop()
        self._recorded = False
        values = getattr(level, side)
        if level.snapshot is None:
            back.append(level)
            self._set(values)
            return Restored(level.label, None, True, values)
        present = self._snapshot(level.snapshot.nbytes)
        if problem := self.engine.use_solver(level.snapshot.solver):
            source.append(level)
            if present is not None:         # else the world stays empty
                snapshots.restore(self.engine, present)
            return Restored(level.label, None, False, {}, problem)
        if present is None:
            back.clear()                    # what they lead to does not follow from the restored state any more
        else:
            back.append(level._replace(snapshot=present))
        self._set(values)                   # before the force, so that the field kernel is made once, for these
        snapshots.restore(self.engine, level.snapshot)
        return Restored(level.label, level.snapshot.sim_time, present is not None, values)

    def _set(self, values):
        for key, value in values.items():
            self._apply(key, value)

    def _snapshot(self, in_use=0):
        """A snapshot of the present, or None if the budget, of which `in_use` bytes are taken, or the device has no room
        for it. Drops the farthest levels, but only if that is enough."""
        needed = snapshots.snapshot_bytes(self.engine) + in_use
        if needed > self.budget:
            return None
        while needed + sum(map(_bytes, self._undo + self._redo)) > self.budget:
            del (self._undo if any(map(_bytes, self._undo)) else self._redo)[0]
        try:
            return snapshots.snapshot(self.engine)
        except torch.OutOfMemoryError:
            return None
