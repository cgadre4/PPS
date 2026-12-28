"""
What a brush drag does to the simulation, and that all of one drag is undone at once.
"""
from particle_mesh.physics.outcome import NO_FREE_PLACE, Outcome
from particle_mesh.physics.strokes import Stroke
from particle_mesh.ui.canvas_layer import FrameIntent
from particle_mesh.ui.gestures import Gesture
from particle_mesh.ui.session import Session


class Painter:
    def __init__(self, session: Session):
        self.session = session
        self._stroke = None             # physics.strokes.Stroke while the paint button is down
        self._recorded = False          # the history has the state from before the present drag
        self._arriving = None           # how many places of a crystal were free under the first stamp: runtime.device.Readback

    def frame(self, intent: FrameIntent) -> None:
        """Do what this frame's input asks for, and tell the user if nothing comes of it."""
        self._look_for_arrivals()
        painting = self.session.gesture.owner is Gesture.SPAWN
        if self._stroke is not None and not (painting and intent.held):
            self._stroke.end()
            self._stroke = None
        if not intent.held:
            self._recorded = False      # another drag
        if painting:
            self._paint(intent)
        elif intent.erase:
            self._erase(intent)

    def _look_for_arrivals(self):
        free = self._arriving.poll() if self._arriving is not None else None
        if free is not None:
            self._arriving = None
            if free == 0:
                self.session.notices.say(NO_FREE_PLACE, "warning")

    def _tell(self, outcome: Outcome):
        if outcome.reason:
            self.session.notices.say(outcome.reason, "warning")

    def _record(self, label):
        if not self._recorded:
            self._recorded = True
            self.session.record(label)

    def _reaches(self, intent):
        """Whether the brush is over the mesh at all: otherwise there is nothing to do, and so nothing to undo."""
        return self.session.engine.particles.reaches_mesh(intent.world_x, intent.world_y, intent.world_radius)

    def _paint(self, intent):
        controls, engine, stroke = self.session.controls, self.session.engine, self._stroke
        x, y = intent.world_x, intent.world_y
        if not intent.spawn:            # over the panel: the user cannot see what it does
            if stroke is not None:
                stroke.lift(x, y)
            return
        # Without any room nothing comes of it, and levels that change nothing would push the others out of the history
        if not self._recorded and self._reaches(intent) and engine.free_slots(1):
            self._record("paint")
        if stroke is None:
            self._stroke = Stroke(engine, intent.world_radius, intent.spawn_count, controls.spawn_vel,
                                  controls.brush_charge, controls.spawn_rate)
            outcome = self._stroke.begin(x, y)
            self._arriving = outcome.arriving
        else:
            stroke.radius = intent.world_radius
            outcome = stroke.spray(x, y, intent.seconds)
        self._tell(outcome)

    def _erase(self, intent):
        engine = self.session.engine
        if engine.num_active > 0 and self._reaches(intent):
            self._record("erase")
        self._tell(engine.remove_particles(intent.world_x, intent.world_y, intent.world_radius))
