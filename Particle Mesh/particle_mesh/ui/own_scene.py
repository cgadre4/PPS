"""
The user's own scene, and the moment that it begins at: what he has laid and thrown into an empty world, or what he keeps with a
key. T brings that moment back (Session.restart), with the settings as they are now: so the same throw can be seen again with
other springs. Part of the ui.session.Session.
"""
from collections.abc import Mapping
from typing import TYPE_CHECKING, NamedTuple

import torch

from particle_mesh.physics import snapshots
from particle_mesh.physics.history import Value
from particle_mesh.physics.registry import POTENTIALS
from particle_mesh.physics.snapshots import Snapshot

if TYPE_CHECKING:
    from particle_mesh.ui.session import Session

# The edits that add something: those of Session.record, and a pinned mass (Session.pin)
ADDITIONS = "paint", "throw", "stream", "picture", "pin"
# The settings that the particles of the start were laid with. Another spacing or size of the atoms would tear them apart
KEPT = "spacing", "sigma", "pins"
# A start may take this part of the memory for undo
SHARE = 0.25

CLEARED = "Cleared. T brings the scene back"
TOO_MANY = "Too many particles to keep a start. Ctrl+Z goes back step by step"
# What a scene began with, by Snapshot.solver
_BEGAN_WITH = {"pm": "the particle mesh", "nbody": "exact forces"}


class Start(NamedTuple):
    number: int                         # its own, which its scene has as well: scene_table.SceneChoice.own
    snapshot: Snapshot | None           # None: there was no room for one
    values: Mapping[str, Value]         # of KEPT


class OwnScene:
    """
    Whoever adds something to an empty world begins a scene of his own. Its start is the moment after the last thing that was
    added, and so it has what he threw already in flight. Painting into a scene from the gallery leaves that one's start alone,
    unless the user keeps a moment of it. There is one start, that of the last scene of his own.
    """

    def __init__(self, session: "Session"):
        self._session = session
        self._start: Start | None = None
        self._count = 0                     # of the starts so far
        self._begins = False                # what is being added is the first of another scene
        self._version: int | None = None    # the engine's scene_version when something was being added. None: nothing is

    # ------------------------------------------------------------------ what becomes the start

    def before(self, edit: str) -> None:
        """Session.record is about to record this edit. Or a mass has just been pinned."""
        engine = self._session.engine
        if edit not in ADDITIONS:
            self.look(busy=False, at_once=True)     # the tool was let go in this very frame
        elif self._session.settings.undo_memory_mb:
            goes_on = self._version == engine.scene_version
            self._begins = (goes_on and self._begins) or engine.live_count == 0
            self._version = engine.scene_version

    def look(self, busy: bool, at_once: bool = False) -> None:
        """Call once per frame: what was being added may all be there. busy: a tool is at work. It waits for the end of that, for
        a picture that is on its way, and for the step that gives a painted disk its speed; at_once: only for the tool."""
        engine, version = self._session.engine, self._version
        if version is None or busy or not at_once and (self._session.pictures.placement or engine.orbits.due):
            return
        begins, self._begins, self._version = self._begins, False, None
        # Another version: an undo or another scene has come between, and nothing of it is left
        if version == engine.scene_version and (begins or engine.scene.own) and engine.live_count:
            self._start = None              # or there would be two for a moment
            number = self._next()
            self._set(number, self._copy(number))

    def went_back(self, values: Mapping[str, Value], particles: bool) -> None:
        """After an undo or redo of these settings, and of the particles or not. What it has taken away must not come back with T,
        so this moment becomes the start, if that is not the one of the scene that is there again. The pins are those of now."""
        engine, start = self._session.engine, self._start
        if particles:
            if engine.scene.own and (start is None or start.number != engine.scene.own):
                self._begins, self._version = False, engine.scene_version           # for look()
        elif "pins" in values and start is not None and start.number == engine.scene.own:
            self._start = start._replace(values={**start.values, "pins": self._session.edits.read("pins")})

    def keep(self) -> None:
        """This moment is the start from now on, whatever scene it is."""
        session, engine = self._session, self._session.engine
        session.finish_change()
        session.end_drag()                  # a hand would go on holding what is somewhere else after a restart
        session.pictures.finish(engine, session.notices)
        number = self._next()
        snapshot = self._copy(number)
        if snapshot is None:                # the start that there is stays
            session.notices.say(TOO_MANY, "warning")
            return
        self._begins, self._version = False, None
        self._set(number, snapshot)
        session.notices.say("Kept. T comes back to this moment")

    def _next(self):
        self._count += 1
        return self._count

    def _copy(self, number):
        """A snapshot of this moment, as one of the scene with this number. None: there is no room for it."""
        engine = self._session.engine
        if snapshots.snapshot_bytes(engine) > SHARE * self._session.history.budget:
            return None
        if engine.orbits.due:               # a snapshot does not know who still waits for his speed
            engine.mover.apply_orbits(engine.particles, engine.law, engine.orbits)
        before, engine.scene = engine.scene, engine.scene._replace(own=number)
        try:
            return snapshots.snapshot(engine)
        except torch.OutOfMemoryError:
            return None
        finally:
            engine.scene = before

    def _set(self, number, snapshot):
        engine, edits = self._session.engine, self._session.edits
        self._start = Start(number, snapshot, {key: edits.read(key) for key in KEPT})
        engine.scene = engine.scene._replace(own=number)
        self._session.notices.withdraw(CLEARED)         # T brings this one back from now on

    # ------------------------------------------------------------------ back to it

    def refusal(self) -> str:
        """Why T cannot bring back the start of the present scene, if it is an own one. "": it can."""
        engine, start = self._session.engine, self._start
        if start is None or start.number != engine.scene.own:
            return "The start of this scene is not kept any more"
        if start.snapshot is None:
            return TOO_MANY
        if start.snapshot.solver != engine.settings.solver:
            return f"Your scene began with {_BEGAN_WITH[start.snapshot.solver]}. Choose that solver, then press T"
        return ""

    def restart(self) -> None:
        """Back to the start of the present scene, as an edit. If that cannot be, say why, and nothing changes. What a stroke or a
        picture has laid by now belongs to the start, and no more comes of them."""
        session = self._session
        session.end_drag()
        session.pictures.drop()
        self.look(busy=False, at_once=True)
        if reason := self.refusal():
            session.notices.say(reason, "warning", seconds=8.0)
        else:
            start = self._start
            session.pending.with_force(start.snapshot.potential, lambda: self._again(start))

    def _again(self, start):
        session, engine = self._session, self._session.engine
        session.end_drag()
        session.pictures.drop()
        session.record("restart")
        with session.edits.together():
            for key, value in start.values.items():
                session.edits.apply(key, value)
            if POTENTIALS[start.snapshot.potential].near:
                engine.set_pressure_model("none")
            snapshots.restore(engine, start.snapshot)
            session.sight.check()
        session.notices.withdraw(CLEARED)
        session.notices.withdraw(session.offer)
        session.notices.say("Your scene again")
