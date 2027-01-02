"""
What the tools of ui.tools do from the press of a button to its release. ui.canvas_layer calls them; nothing here knows a
button.
"""
import math
from collections import deque
from typing import NamedTuple, Protocol

import numpy as np

from particle_mesh.kernels.interface import NO_FORCE
from particle_mesh.physics.emitters import Stream, Throw
from particle_mesh.physics.force_tools import FASTEST_DRAG, FORCE_TOOLS
from particle_mesh.physics.outcome import OUTSIDE, OUTSIDE_THE_BOX, Outcome, full
from particle_mesh.physics.strokes import Stroke, pour
from particle_mesh.render.pins import mark_radius
from particle_mesh.ui import brush, readouts
from particle_mesh.ui.image_loader import Placement
from particle_mesh.ui.session import Session

SHORTEST_THROW = 4 / 1080       # of the window's height: a shorter drag has no direction
STREAM_SPREAD = 0.15            # radians between the outer edges of what a nozzle pours
RECENT = 0.1                    # seconds of the clock before a release: what is thrown has the speed of the hand in them


class Spot(NamedTuple):
    """Where the brush is, in the picture that this frame draws."""
    x: float                            # world units
    y: float
    radius: float                       # world units


class ToolUse(Protocol):
    """One use of a tool, from press to release: begin(), then move() in every frame, then end() or cancel(). One that is aimed
    has the place where it began as `aim`, in world units: the ring stays there then, with an arrow to the pointer."""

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
    """One stamp at once, and more while the button is held (physics.strokes)."""

    def __init__(self, session: Session):
        self._session = session
        self._stroke = None
        self._sprays = True
        self._recorded = False          # the history has the state from before
        self._away = False              # the brush was over a panel in the last frame

    def begin(self, spot: Spot) -> None:
        self._record(spot)
        controls = self._session.controls
        self._sprays = controls.paint == "spray"
        self._stroke = Stroke(self._session.engine, spot.radius, brush.count(self._session), controls.spawn_vel,
                              controls.brush_charge, controls.spawn_rate, *_stamp(self._session))
        outcome = self._stroke.begin(spot.x, spot.y)
        self._session.tell(outcome)
        self._session.watch(outcome)

    def move(self, spot: Spot | None, seconds: float) -> None:
        if self._session.engine.potential.near:
            self._session.conservation.edited()         # the blob that is being laid stands still, whatever hits it
        if not self._sprays:
            return
        if spot is not None:
            self._record(spot)
            if self._away:
                self._stroke.lift(spot.x, spot.y)
            self._stroke.radius, self._stroke.count_per_disk = spot.radius, brush.count(self._session)
            self._session.tell(self._stroke.spray(spot.x, spot.y, seconds))
        self._away = spot is None

    def end(self) -> None:
        self._stroke.end()

    cancel = end

    def _record(self, spot):
        if not self._recorded and _has_room(self._session, spot):
            self._recorded = True
            self._session.record("paint")


class EraseUse:
    """Everything under the brush, pins too."""

    def __init__(self, session: Session):
        self._session = session
        self._recorded = False
        self._pins = session.engine.pins.items      # as an undo will want them

    def begin(self, spot: Spot) -> None:
        self.move(spot, 0.0)

    def move(self, spot: Spot | None, seconds: float) -> None:
        if spot is None:
            return
        engine = self._session.engine
        pinned = engine.pins.near(*spot[:3])
        if not self._recorded and (pinned or engine.num_active > 0 and _reaches(self._session, spot)):
            self._recorded = True
            self._session.record("erase")
        if pinned:
            before, history = engine.pins.items, self._session.history
            engine.pins.remove(*spot[:3])
            if not history.amend({"pins": self._pins}, {"pins": engine.pins.items}):
                # A change of a setting has come between, with a key, or there was no room for the particles
                self._session.edits.end_change()
                history.record_change("a pinned mass", {"pins": before}, {"pins": engine.pins.items})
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
                                     session.param("spawn_density"), engine.particles.bounds,
                                     int(np.random.randint(1 << 31)), session.controls.start_turning,
                                     engine.editor.new_lattice((spot.x, spot.y)) if engine.potential.lattice else None),
                           session.notices)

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


class HoldUse:
    """Takes what is under the brush at the press, and carries it along until the release (physics.hand). Also while the time
    stands still. The brush may change its size meanwhile: what it holds stays what it was, and so does the ring around it."""

    def __init__(self, session: Session):
        self._session = session
        # Of the last frames: how long each took, how much time its step simulates, and where the hand is in it
        self._path: deque[tuple[float, float, tuple[float, float]]] = deque()

    @property
    def circle(self) -> Spot | None:
        """Where the ring has to be: around what is held, which may be behind the pointer."""
        hand = self._session.engine.hand
        return Spot(*hand.at, hand.radius) if hand.holds(self._session.engine) else None

    def begin(self, spot: Spot) -> None:
        session, engine = self._session, self._session.engine
        if engine.num_active and _reaches(session, spot):
            session.record("hold")
            engine.hand.take(engine, *spot)
            self._path.append((0.0, 0.0, engine.hand.at))

    def move(self, spot: Spot | None, seconds: float) -> None:
        session, engine = self._session, self._session.engine
        if engine.hand.holds(engine):
            if spot is not None:
                engine.hand.carry(engine, spot.x, spot.y, steps=session.playback.steps_now)
            self._remember(seconds)
            session.conservation.edited()

    def _remember(self, seconds):
        """The first entry of the path is only a place: the way from there is what the others took."""
        session, path = self._session, self._path
        if not session.playback.steps_now:
            path.clear()
        path.append((seconds, session.step_dt, session.engine.hand.at))
        while len(path) > 2 and sum(entry[0] for entry in path) - path[0][0] - path[1][0] >= RECENT:
            path.popleft()

    def _velocity(self):
        """That of the hand in the time of the simulation, as far as ForceUse could bring somebody to it. 0 if no time goes by."""
        session, engine, (first, *others) = self._session, self._session.engine, self._path
        if not others or not session.playback.steps_now:
            return 0.0, 0.0
        time = sum(dt for _, dt, _ in others)
        x, y = ((now - before) / time for now, before in zip(others[-1][2], first[2], strict=True))
        most = FASTEST_DRAG * engine.potential.speed_scale(engine.force_params, engine.live_count)
        part = min(1.0, most / max(math.hypot(x, y), 1e-9))
        return part * x, part * y

    def end(self) -> None:
        self._let_go(throws=self._session.controls.let_go == "fly")

    def cancel(self) -> None:
        """Nobody has opened the hand, so nothing flies off."""
        self._let_go(throws=False)

    def _let_go(self, throws):
        session, engine = self._session, self._session.engine
        if engine.hand.holds(engine):
            engine.hand.let_go(engine, session.controls.let_go == "rest", self._velocity() if throws else None)
            session.conservation.edited()


class ThrowUse:
    """Drag and let go: a stamp flies off that way, from where the drag began. Or a nozzle there, which pours to where the hand is
    for as long as the time goes on."""

    def __init__(self, session: Session):
        self._session = session
        self._pours = brush.pours(session)
        self._recorded = self._dry = False
        self._stream: Stream | None = None
        self._spot: Spot | None = None          # where the hand was last seen over the scene
        self.aim: tuple[float, float] | None = None

    def begin(self, spot: Spot) -> None:
        self.aim, self._spot = (spot.x, spot.y), spot

    def move(self, spot: Spot | None, seconds: float) -> None:
        self._spot = spot or self._spot
        if self._pours and not self._dry and spot is not None and self._session.playback.steps_now:
            self._pour()

    def end(self) -> None:
        if self._pulled:
            if not self._pours:
                self._fly()
        elif self._stream is None:
            self._session.notices.say("Hold and drag: it pours to where you drag" if self._pours else
                                      "Drag and let go: it flies that way, the faster the longer the drag")

    def cancel(self) -> None:
        pass

    @property
    def _pulled(self):
        """Whether the drag is long enough to have a direction."""
        camera = self._session.camera
        return math.dist(self.aim, self._spot[:2]) * camera.zoom >= SHORTEST_THROW * camera.height

    def _velocity(self):
        engine = self._session.engine
        typical = engine.potential.speed_scale(engine.force_params, engine.live_count + brush.count(self._session))
        return Throw(self.aim, self._spot[:2], self._spot.radius).velocity(typical)

    def _record(self, place):
        if not self._recorded and _has_room(self._session, place):
            self._recorded = True
            self._session.record("stream" if self._pours else "throw")

    def _fly(self):
        session, controls = self._session, self._session.controls
        self._record(self._spot._replace(x=self.aim[0], y=self.aim[1]))
        stroke = Stroke(session.engine, self._spot.radius, brush.count(session), controls.spawn_vel, controls.brush_charge,
                        controls.spawn_rate, *_stamp(session), self._velocity())
        outcome = stroke.begin(*self.aim)
        stroke.end()
        session.tell(outcome)
        session.watch(outcome)

    def _pour(self):
        """What comes out in the time that this frame simulates."""
        if not self._pulled:
            return
        session, controls, radius = self._session, self._session.controls, brush.MOUTH * self._spot.radius
        (vx, vy), rate = self._velocity(), controls.spawn_rate * brush.count(session)
        if self._stream is None:
            self._stream = Stream(rate, 0.0, 0.0, STREAM_SPREAD, radius)
        stream = self._stream
        stream.rate, stream.radius, stream.speed, stream.angle = rate, radius, math.hypot(vx, vy), math.atan2(vy, vx)
        self._record(self._spot._replace(x=self.aim[0], y=self.aim[1]))
        outcome = pour(session.engine, stream, self.aim, session.step_dt, controls.brush_charge)
        session.conservation.edited()
        session.tell(outcome)
        self._dry = outcome.reason not in ("", OUTSIDE, OUTSIDE_THE_BOX)         # full: it begins again with another press


class PinUse:
    """A click pins a mass there, or removes the pin that is there."""

    def __init__(self, session: Session):
        self._session = session

    def begin(self, spot: Spot) -> None:
        session, camera = self._session, self._session.camera
        reach = mark_radius(camera.height) / camera.zoom
        if session.engine.pins.near(spot.x, spot.y, reach):
            session.unpin(spot.x, spot.y, reach)
        elif not (0.0 <= spot.x <= session.engine.universe_w and 0.0 <= spot.y <= session.engine.universe_h):
            session.tell(Outcome(1, 0, OUTSIDE))
        else:
            session.pin(spot.x, spot.y, brush.pin_mass(session))

    def move(self, spot: Spot | None, seconds: float) -> None:
        pass

    def end(self) -> None:
        pass

    def cancel(self) -> None:
        pass


def _stamp(session):
    """(shape, angle) for a Stroke."""
    return brush.shape(session), math.radians(session.controls.brush_angle)


def _has_room(session, spot):
    """Where nothing may be added and without any room nothing comes of it, and levels that change nothing would push the others
    out of the history."""
    engine = session.engine
    return engine.particles.reaches_inside(spot.x, spot.y, spot.radius) and engine.editor.free_slots(1) > 0


def _reaches(session, spot):
    """Whether the brush is over the mesh at all: otherwise there is nothing to do, and so nothing to undo."""
    return session.engine.particles.reaches_mesh(spot.x, spot.y, spot.radius)
