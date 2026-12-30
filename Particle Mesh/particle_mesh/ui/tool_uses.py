"""
What the tools of ui.tools do from the press of a button to its release. ui.canvas_layer calls them; nothing here knows a
button.
"""
import math
from typing import NamedTuple, Protocol

import numpy as np

from particle_mesh.kernels.interface import NO_FORCE
from particle_mesh.physics.force_tools import FORCE_TOOLS
from particle_mesh.physics.outcome import full
from particle_mesh.physics.strokes import Stroke
from particle_mesh.ui import readouts
from particle_mesh.ui.image_loader import Placement
from particle_mesh.ui.session import Session


class Spot(NamedTuple):
    """Where the brush is, in the picture that this frame draws."""
    x: float                            # world units
    y: float
    radius: float                       # world units
    screen: tuple[float, float]         # pixels, y down
    screen_radius: float


class ToolUse(Protocol):
    """One use of a tool, from press to release: begin(), then move() in every frame, then end() or cancel()."""

    def begin(self, spot: Spot) -> None:
        """The button went down."""

    def move(self, spot: Spot | None, seconds: float) -> None:
        """seconds: since the last call. spot: None while the pointer is over a panel, where the user cannot see what the
        tool does."""

    def end(self) -> None:
        """The button is up."""

    def cancel(self) -> None:
        """Esc, or something is about to replace the particles. What has been done stays."""


class PaintUse:
    """One disk at once, and more while the button is held (physics.strokes)."""

    def __init__(self, session: Session):
        self._session = session
        self._stroke = None
        self._recorded = False          # the history has the state from before
        self._away = False              # the brush was over a panel in the last frame

    def begin(self, spot: Spot) -> None:
        self._record(spot)
        controls = self._session.controls
        count = max(1, int(math.pi * spot.screen_radius ** 2 * controls.spawn_density))
        self._stroke = Stroke(self._session.engine, spot.radius, count, controls.spawn_vel, controls.brush_charge,
                              controls.spawn_rate)
        outcome = self._stroke.begin(spot.x, spot.y)
        self._session.tell(outcome)
        self._session.watch(outcome)

    def move(self, spot: Spot | None, seconds: float) -> None:
        if spot is not None:
            self._record(spot)
            if self._away:
                self._stroke.lift(spot.x, spot.y)
            self._stroke.radius = spot.radius
            self._session.tell(self._stroke.spray(spot.x, spot.y, seconds))
        self._away = spot is None

    def end(self) -> None:
        self._stroke.end()

    cancel = end

    def _record(self, spot):
        """Beside the mesh and without any room nothing comes of it, and levels that change nothing would push the others
        out of the history."""
        if not self._recorded and _reaches(self._session, spot) and self._session.engine.editor.free_slots(1):
            self._recorded = True
            self._session.record("paint")


class EraseUse:
    """Everything under the brush."""

    def __init__(self, session: Session):
        self._session = session
        self._recorded = False

    def begin(self, spot: Spot) -> None:
        self.move(spot, 0.0)

    def move(self, spot: Spot | None, seconds: float) -> None:
        if spot is None:
            return
        engine = self._session.engine
        if not self._recorded and engine.num_active > 0 and _reaches(self._session, spot):
            self._recorded = True
            self._session.record("erase")
        self._session.tell(engine.editor.remove_particles(spot.x, spot.y, spot.radius))
        self._session.conservation.edited()

    def end(self) -> None:
        self._session.engine.editor.end_erasing()

    cancel = end


class PictureUse:
    """A click puts the picture there. Without one it asks for one."""

    def __init__(self, session: Session):
        self._session = session
        self._asks = False

    def begin(self, spot: Spot) -> None:
        session, pictures = self._session, self._session.pictures
        engine = session.engine
        if pictures.loader.opening is not None:
            session.notices.say(pictures.status, "warning")
        elif pictures.image is None:
            self._asks = True
        elif engine.editor.is_full:
            session.notices.say(full(engine.num_active, engine.capacity()), "warning")
        else:
            pictures.place(Placement((spot.x, spot.y), readouts.picture_size(session), session.camera.zoom,
                                     session.param("spawn_density"), (engine.universe_w, engine.universe_h),
                                     int(np.random.randint(1 << 31)), session.controls.start_turning,
                                     engine.editor.new_lattice() if engine.potential.crowded else None), session.notices)

    def move(self, spot: Spot | None, seconds: float) -> None:
        pass

    def end(self) -> None:
        if self._asks:                  # not before: the window of the dialog would never see the button come up
            self._session.pictures.choose(None)

    def cancel(self) -> None:
        pass


class ForceUse:
    """Pushes what is under the brush around (physics.force_tools), as long as the simulation runs. One use is one edit, which
    begins with the first step that the force acts in: with the time standing still nothing happens, and nothing is recorded."""

    def __init__(self, session: Session, key: str, turns: float = 1.0):
        """key: of FORCE_TOOLS. turns: -1: the other way round."""
        self._session = session
        self._tool = FORCE_TOOLS[key]
        self._turns = turns
        self._recorded = False
        self._at: tuple[float, float] | None = None     # where the hand was in the last frame

    def begin(self, spot: Spot) -> None:
        self.move(spot, 0.0)

    def move(self, spot: Spot | None, seconds: float) -> None:
        session, before = self._session, self._at
        self._at = None if spot is None else (spot.x, spot.y)
        force = NO_FORCE
        if spot is not None and session.playback.steps_now and session.engine.num_active and _reaches(session, spot):
            force = self._force(spot, before or self._at, seconds)
        if force[3:6] != NO_FORCE[3:6]:
            if not self._recorded:
                self._recorded = True
                session.record(self._tool.label.lower())
            session.conservation.edited()
        session.engine.tool_force = force

    def _force(self, spot, before, seconds):
        """The hand moves in seconds of the clock, and the particles in those of the simulation: of the step of this frame."""
        engine, dt = self._session.engine, self._session.step_dt
        hand = (spot.x - before[0]) / dt, (spot.y - before[1]) / dt
        force = self._tool.make(spot.x, spot.y, spot.radius, hand, self._session.param("tool_strength"),
                                engine.potential.speed_scale(engine.force_params, engine.live_count))
        return force._replace(turn=self._turns * force.turn, drag=force.drag * seconds / dt)

    def end(self) -> None:
        self._session.engine.tool_force = NO_FORCE

    cancel = end


def _reaches(session, spot):
    """Whether the brush is over the mesh at all: otherwise there is nothing to do, and so nothing to undo."""
    return session.engine.particles.reaches_mesh(spot.x, spot.y, spot.radius)
