"""
What the user has asked for and what takes longer than a frame: another force law, and another solver. Part of the
ui.session.Session.
"""
from collections.abc import Callable
from typing import TYPE_CHECKING

from particle_mesh.number_text import format_number
from particle_mesh.physics.solver import LABELS
from particle_mesh.physics.solver_switch import switch

if TYPE_CHECKING:
    from particle_mesh.ui.session import Session


class Pending:
    """
    The field kernel of another force is built in stages, about 80 ms in all, while the scene goes on with the present one.
    Another solver blocks for up to a second or more, so a frame says so first (ui.state.ResolutionRequest). Any other edit
    meanwhile makes the change happen at once: their order is that in which the user asked for them.
    """

    def __init__(self, session: "Session"):
        self._session = session
        self._change: tuple[str, Callable[[], None]] | None = None      # the force it leads to, and the change
        self.force = ""                                 # the force that the user has chosen, while it waits
        self._used = {session.settings.solver}          # the solvers whose kernels are there
        self._announced = ""                            # the message that another solver is on its way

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
        if kind is None or kind == engine.potential_type or not engine.solver.has_field:
            change()
        else:
            self._change = kind, change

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
        engine = self._session.engine
        engine.prepare_potential(engine.potential_type)             # drops what has been built
        return True

    def with_solver(self, kind: str, change: Callable[[], None]) -> None:
        """Run `change`, which leads to this solver, after a frame that says so."""
        first = "" if kind in self._used else ". The first time on a computer this can take 20 s"
        self._used.add(kind)
        self._announced = f"Getting ready: {LABELS[kind].lower()}{first}"
        self._session.notices.say(self._announced)
        self._session.controls.resolution.solver = change

    def finish(self) -> None:
        """What still waits happens now."""
        waiting, self._change, self.force = self._change, None, ""
        if waiting is not None:
            waiting[1]()
        request = self._session.controls.resolution
        change, request.solver = request.solver, None
        if change is not None:
            self._session.notices.withdraw(self._announced)
            change()

    def look(self) -> None:
        """Call once per frame."""
        if self._change is not None and self._session.engine.prepare_potential(self._change[0]):
            self.finish()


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
