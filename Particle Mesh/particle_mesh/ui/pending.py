"""
What the user has asked for and what takes longer than a frame: another force law, and another solver. Part of the
ui.session.Session.
"""
import os
from collections.abc import Callable
from typing import TYPE_CHECKING

from particle_mesh.number_text import format_number
from particle_mesh.physics import registry
from particle_mesh.physics.scene_table import SCENES, scene_for
from particle_mesh.physics.solver import LABELS
from particle_mesh.physics.solver_switch import switch
from particle_mesh.physics.state_io import NO_GAS_WITH_SPRINGS, SavedState, restore

if TYPE_CHECKING:
    from particle_mesh.ui.session import Session
    from particle_mesh.ui.store import SceneFile

SPRINGS_GET_READY = "Getting ready: springs"


class Pending:
    """
    The field kernel of another force is built in stages, about 80 ms in all, while the scene goes on with the present one. So are
    the kernels of springs, which take a second the first time.
    Another solver blocks for up to a second or more, so a frame says so first (ui.state.ResolutionRequest). Any other edit
    meanwhile makes the change happen at once: their order is that in which the user asked for them.
    """

    def __init__(self, session: "Session"):
        self._session = session
        self._change: tuple[str, Callable[[], None]] | None = None      # the force it leads to, and the change
        self.force = ""                                 # the force that the user has chosen, while it waits
        self._used = {session.settings.solver}          # the solvers whose kernels are there

    @property
    def waits(self) -> bool:
        return self._change is not None or self._session.controls.resolution.solver is not None

    @property
    def goes_back(self) -> bool:
        """An undo or redo is on its way to another force."""
        return self._change is not None and not self.force

    def with_force(self, kind: str | None, change: Callable[[], None]) -> None:
        """Run `change`, which leads to this force law. None: to the present one."""
        engine = self._session.engine
        near = kind is not None and registry.POTENTIALS[kind].near and not engine.near.compiled
        if kind is None or kind == engine.potential_type or not (engine.solver.has_field or near):
            change()
            return
        self._change = kind, change
        if near:
            self._session.notices.say(SPRINGS_GET_READY)

    def choose_force(self, kind: str, change: Callable[[], None]) -> None:
        """The same for a force that the user has chosen."""
        self.with_force(kind, change)
        if self._change is not None:
            self.force = kind

    def forget_force(self) -> bool:
        """The chosen one that still waits has never acted. Returns whether there was one."""
        if not self.force:
            return False
        self._change, self.force = None, ""
        self._session.notices.withdraw(SPRINGS_GET_READY)
        engine = self._session.engine
        engine.prepare_potential(engine.potential_type)             # drops what has been built
        return True

    def with_solver(self, kind: str, change: Callable[[], None]) -> None:
        """Run `change`, which leads to this solver, after a frame that says so."""
        self.later(kind, change, f"Getting ready: {LABELS[kind].lower()}")

    def later(self, kind: str, change: Callable[[], None], text: str) -> None:
        """The same with another message. kind: the solver that it leads to, if that is another one. A drag ends here: a tool at
        work must not see the change."""
        self._session.end_drag()
        if kind not in self._used:
            self._used.add(kind)
            self._session.notices.withdraw(text)
            text = f"{text.rstrip('.')}. The first time on a computer this can take 20 s"
        self._session.notices.say(text)

        def run():
            self._session.notices.withdraw(text)            # what came of it is said next
            change()
        self._session.controls.resolution.solver = run

    def finish(self) -> None:
        """What still waits happens now."""
        waiting, self._change, self.force = self._change, None, ""
        if waiting is not None:
            self._session.notices.withdraw(SPRINGS_GET_READY)
            waiting[1]()
        request = self._session.controls.resolution
        change, request.solver = request.solver, None
        if change is not None:
            change()

    def look(self) -> None:
        """Call once per frame."""
        if self._change is not None and self._session.engine.prepare_potential(self._change[0]):
            self.finish()


def take_state(session: "Session", state: SavedState, file: "SceneFile") -> bool:
    """Put a saved scene in the place of the present one, as one edit, with the solver that it was made for. file: where it is
    from. Returns whether that has worked. Ask state_io.refusal() before."""
    engine, name = session.engine, os.path.basename(file.path)
    session.end_drag()
    session.pictures.drop()
    session.record("opening a file")
    wrong: list[str] = []
    with session.edits.together():
        if not (problem := engine.use_solver(state.solver)):
            outcome = restore(engine, state)
            session.store.file = file
            wrong = session.edits.apply_view(state.view)
        session.sight.check()
    if problem:
        session.notices.say(f"{name} is not opened. {problem}. Ctrl+Z brings the other particles back", "error", seconds=8.0)
        return False
    session.made_a_scene(f"{name}: {format_number(outcome.done)} particles" + f". {outcome.reason}" * bool(outcome.reason))
    if wrong:
        session.notices.say(f"In the file these make no sense, and stay as they were: {', '.join(wrong)}", "warning", seconds=8.0)
    return True


def take_solver(session: "Session", kind: str) -> None:
    """Go on with another solver now, and say what became of the particles."""
    session.end_drag()
    session.record("another solver")
    with session.edits.together():
        requested, done, reason, _ = switch(session.engine, kind)
        session.sight.check()
    if requested and not done:
        session.notices.say(reason, "warning", seconds=8.0)
        return
    count = format_number(done)
    which = f"{count} of {format_number(requested)} particles" if done < requested else f"the {count} particles of this scene"
    session.notices.say(f"{LABELS[kind]}, with {which}" + (f". {reason}" if reason else ""), seconds=8.0)


def take_force(session: "Session", kind: str) -> None:
    """Another force law now. Atoms and charges are not much to look at in a scene that was made for another force: then offer
    one. With springs all that is there is one blob afterwards."""
    engine = session.engine
    there, gas = engine.live_count > 0, engine.has_gas and engine.pressure_model != "none"
    session.record("another force")
    with session.edits.together():
        engine.set_potential(kind)
        session.sight.check()
    if engine.potential.near and there:
        session.notices.say(f"All of it is one blob now, at rest: {format_number(engine.live_count)} particles"
                            + f". {NO_GAS_WITH_SPRINGS}" * gas, seconds=8.0)
    session.notices.withdraw(session.offer)
    force, made_for = engine.potential, registry.POTENTIALS[SCENES[engine.scene.key].potential]
    if force.lattice > made_for.lattice or force.uses_charge > made_for.uses_charge:
        spec = scene_for(engine.potential_type, engine.solver)
        session.offer = f"{force.label} shows best in the scene {spec.label}"
        session.notices.say(session.offer, seconds=8.0, action=("Load it", f"scene.{spec.key}"))
