"""
What a brush drag does to the simulation, and that all of one drag is undone at once.
"""
from particle_mesh.ui.input import FrameIntent
from particle_mesh.ui.session import Session


class Painter:
    def __init__(self, session: Session):
        self.session = session
        self._recorded = False          # the history has the state from before the present drag

    def frame(self, intent: FrameIntent) -> None:
        """Do what this frame's input asks for."""
        engine, controls = self.session.engine, self.session.controls
        if not intent.held:
            self._recorded = False      # another drag
        if intent.erase_ended:
            engine.end_erasing()
        if not (intent.spawn or intent.erase):
            return
        x, y, radius = intent.world_x, intent.world_y, intent.world_radius
        if not engine.particles.reaches_mesh(x, y, radius) or (intent.erase and engine.num_active == 0):
            return                      # nothing to do, and so nothing to undo
        if not self._recorded:
            self._recorded = True
            self.session.record("paint" if intent.spawn else "erase")
        if intent.spawn:
            engine.add_galaxy(x, y, radius, count=intent.spawn_count, vel_mult=controls.spawn_vel,
                              charge=controls.brush_charge, held=intent.held)
        else:
            engine.remove_particles(x, y, radius)
