"""
What a brush drag does to the simulation, and that all of one drag is undone at once.
"""
from particle_mesh.physics.strokes import Stroke
from particle_mesh.ui.gestures import Gesture
from particle_mesh.ui.input import FrameIntent
from particle_mesh.ui.session import Session


class Painter:
    def __init__(self, session: Session):
        self.session = session
        self._stroke = None             # physics.strokes.Stroke while the paint button is down
        self._recorded = False          # the history has the state from before the present drag

    def frame(self, intent: FrameIntent) -> None:
        """Do what this frame's input asks for."""
        painting = self.session.gesture.owner is Gesture.SPAWN
        if self._stroke is not None and not (painting and intent.held):
            self._stroke.end()
            self._stroke = None
        if not intent.held:
            self._recorded = False      # another drag
        if intent.erase_ended:
            self.session.engine.end_erasing()
        if painting:
            self._paint(intent)
        elif intent.erase:
            self._erase(intent)

    def _record(self, label):
        if not self._recorded:
            self._recorded = True
            self.session.record(label)

    def _reaches(self, intent):
        """Whether the brush is over the mesh at all: otherwise there is nothing to do, and so nothing to undo."""
        return self.session.engine.particles.reaches_mesh(intent.world_x, intent.world_y, intent.world_radius)

    def _paint(self, intent):
        controls, stroke = self.session.controls, self._stroke
        x, y = intent.world_x, intent.world_y
        if not intent.spawn:            # over the panel: the user cannot see what it does
            if stroke is not None:
                stroke.lift(x, y)
            return
        if self._reaches(intent):
            self._record("paint")
        if stroke is None:
            self._stroke = Stroke(self.session.engine, intent.world_radius, intent.spawn_count, controls.spawn_vel,
                                  controls.brush_charge, controls.spawn_rate)
            self._stroke.begin(x, y)
        else:
            stroke.radius = intent.world_radius
            stroke.spray(x, y, intent.seconds)

    def _erase(self, intent):
        engine = self.session.engine
        if engine.num_active > 0 and self._reaches(intent):
            self._record("erase")
            engine.remove_particles(intent.world_x, intent.world_y, intent.world_radius)
