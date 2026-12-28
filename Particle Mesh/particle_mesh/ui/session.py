"""
Everything the user can see, set and ask for, in one object. It knows neither a window nor a widget: the keys (ui.keymap),
the cards (ui.app_ui) and scripts all work on a Session, mostly through the table of commands (ui.commands).
"""
import math
import os
import time
from collections.abc import Callable

from particle_mesh.number_text import format_number
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.history import History
from particle_mesh.physics.outcome import NO_FREE_PLACE, Outcome
from particle_mesh.physics.scenes import START_SCENES
from particle_mesh.render import color_modes
from particle_mesh.render.camera import EASE_SECONDS, SimulationCamera
from particle_mesh.render.legend import Legend
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.settings import Settings
from particle_mesh.ui.image_loader import ImageError, Images
from particle_mesh.ui.notices import Notices
from particle_mesh.ui.playback import Playback, next_speed
from particle_mesh.ui.state import Controls
from particle_mesh.view_state import ViewState

# A second Esc within this many seconds quits
QUIT_SECONDS = 2.0
LOSS_SECONDS = 6.0              # the same for quitting in one step, which would lose an edited scene
CLEARED = "Cleared. T brings the start scene back"
HOW_TO_RETURN = "Press M to show the panels"
HOW_TO_GET_HELP = "F1 shows what all keys and the mouse do"
NO_PARTICLES = "There are no particles to show"
# Frame rate caps on offer besides FPS_TARGET, the configured one and none
FPS_CAPS = (240.0,)


class Session:
    def __init__(self, engine: SimulationEngine, camera: SimulationCamera, controls: Controls, view: ViewState,
                 palettes: Palettes, renderer: MeshRenderer, settings: Settings, images: Images | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        """renderer: the mesh renderer, whose resolution can be changed. images: the pictures that can be turned into
        particles; default: those in the working folder. clock: seconds, for messages and the second Esc."""
        self.engine = engine
        self.camera = camera
        self.controls = controls
        self.view = view
        self.palettes = palettes
        self.renderer = renderer
        self.settings = settings
        self.images = images if images is not None else Images()
        self.notices = Notices(clock)
        # Ends the mouse drag in the scene, and says whether there was one. ui.canvas_layer puts its own here
        self.cancel_drag: Callable[[], bool] = lambda: False
        # Closes what lies over the scene, the topmost first, and says whether there was something. ui.app_ui puts its own here
        self.close_card: Callable[[], bool] = lambda: False
        # What the panels leave free of the window, in pixels: left, bottom, right, top. ui.app_ui puts its own here
        self.free_area: Callable[[], tuple[float, float, float, float]] = lambda: (0.0, 0.0, float(camera.width),
                                                                                   float(camera.height))
        self.playback = Playback()
        self.history = History(engine, settings.undo_memory_mb * 2 ** 20)
        self._undo_works = settings.undo_memory_mb > 0
        self.fps = 0.0                          # frames per second, as measured by the app
        self.speed = 0.0                        # simulated seconds per second, likewise
        self.fps_caps = (*sorted({settings.fps_target, controls.fps_cap, *FPS_CAPS} - {0.0}), 0.0)     # 0: none
        self._arriving = None                   # how many places of a crystal were free, on its way from the GPU
        self._extent = None                     # where the particles are, on its way from the GPU, for fit()
        self.quit = False                       # the app ends after this frame
        self._clock = clock
        self._quit_asked = -math.inf            # when Esc last found nothing to cancel
        self._loss_asked = -math.inf            # when the user was last told what quitting would lose
        self.edited = False                     # since the start scene or another one was made
        self._refusal = ""                      # why nothing, or not all, came of the last use of a tool
        self._knows_the_key = False             # that brings the panels back
        self._owners = {"engine": engine, "controls": controls, "view": view}       # by ParamSpec.owner

    # ------------------------------------------------------------------ parameters

    def param(self, key: str) -> float:
        """The value of a parameter of params.PARAMS, whatever holds it."""
        spec = self.settings.param(key)
        return getattr(self._owners[spec.owner], spec.attribute)

    def set_param(self, key: str, value: float) -> None:
        """Set a parameter, clamped to its range."""
        spec = self.settings.param(key)
        if spec.owner == "engine":
            self.engine.set_param(key, value)
        else:
            setattr(self._owners[spec.owner], spec.attribute, spec.clamp(float(value)))

    # ------------------------------------------------------------------ the view

    @property
    def legend(self) -> Legend | None:
        """What the colours of the last picture stand for. None: there is no picture, or it is not known yet."""
        return self.renderer.legend

    def _aim(self):
        """The camera, looking at the middle of what the panels leave free."""
        self.camera.free_area = self.free_area()
        return self.camera

    def zoom_by(self, factor: float, seconds: float = 0.0) -> None:
        """Zoom about the middle of the scene: for the buttons, where the cursor points at no place in it."""
        camera = self._aim()
        camera.zoom_around_mouse(*camera.middle, factor, seconds)

    def reset_view(self, seconds: float = EASE_SECONDS) -> None:
        """Back to the middle of the world, at zoom 1."""
        self._extent = None
        self._aim().reset(seconds)

    def fit(self) -> None:
        """Show all the particles, but for the outermost few, as soon as it is known where they are: some frames later."""
        if self.engine.live_count == 0:
            self._extent = None
            self.notices.say(NO_PARTICLES, "error")
        else:
            self._extent = self.engine.particles.extent()

    def move_camera(self, seconds: float) -> None:
        """Let the camera go on to where it was sent. Call once per frame, after all input; seconds: since the last one."""
        extent = self._extent.poll() if self._extent is not None else None
        if extent is not None:
            self._extent = None
            left, right, bottom, top = extent
            if math.isfinite(left):
                self._aim().fit((left, bottom, right, top))
                self.notices.say("View fits the particles")
            else:                       # the last ones were gone, but the count did not know yet
                self.notices.say(NO_PARTICLES, "error")
        self.camera.update(seconds)

    def color_by(self, key: str) -> None:
        """What the colours of the particles stand for: a key of render.color_modes.MODES, or color_modes.AUTO."""
        self.view.color_by, self.view.show_potential = key, False
        if not self.controls.ui_open:       # the legend says it, and the row of the modes
            self._say_color_mode()

    def _say_color_mode(self):
        key, engine = self.view.color_by, self.engine
        mode = color_modes.in_use(key, engine.potential, engine.solver.has_field)
        self.notices.say(f"Colours show the {mode.label.lower()}{' (automatic)' if key == color_modes.AUTO else ''}")

    def _check_color_mode(self):
        """Call when the force law may be another one: it may not have what the colours stand for."""
        mode = color_modes.MODES.get(self.view.color_by)
        if mode is not None and mode.uses_charge and not self.engine.potential.uses_charge:
            self.view.color_by = color_modes.AUTO
            if not self.view.show_potential:        # which stays, and does not have these colours
                self._say_color_mode()

    # ------------------------------------------------------------------ edits, which can be undone

    def end_drag(self) -> bool:
        """End a drag in the scene although its button is still down. Returns whether there was one. Call it before
        anything that replaces the particles: what the end of a stroke does to the engine belongs to those of before."""
        return self.cancel_drag()

    @property
    def refused(self) -> bool:
        """Whether the last use of a tool did not do all that was asked for, as long as the user is being told why."""
        return bool(self._refusal) and any(notice.text == self._refusal for notice in self.notices.showing)

    def tell(self, outcome: Outcome) -> None:
        """Say why less has come of a request than was asked for, if so."""
        if outcome.requested or outcome.reason:     # a brush that rests between two disks asks for nothing
            self._refusal = outcome.reason
        if outcome.reason:
            self.notices.say(outcome.reason, "warning")

    def watch(self, outcome: Outcome) -> None:
        """Say so if it turns out, some frames later, that none of the places of a crystal was free."""
        self._arriving = outcome.arriving

    def look_for_answers(self) -> None:
        """Call once per frame, for watch()."""
        free = self._arriving.poll() if self._arriving is not None else None
        if free is not None:
            self._arriving = None
            if free == 0:
                self.notices.say(NO_FREE_PLACE, "warning")

    def record(self, edit: str) -> None:
        """Call before every change of the particles, with what it is about to do. If it cannot be undone, the user is
        told so, once."""
        self.edited = True
        worked, self._undo_works = self._undo_works, self.history.record(edit)
        if worked and not self._undo_works:
            engine = self.engine
            self.notices.say(f"Undo is off: {format_number(engine.num_active)} particles need "
                             f"{format_number(engine.snapshot_bytes, 2)}B", "warning")

    def undo(self) -> None:
        self.end_drag()                 # or the button that is still down would go on
        done = self.history.undo()
        self.edited |= done is not None
        if done is None:
            self.notices.say("Nothing to undo")
        elif done.reversible:
            self.notices.say(f"Undone: {done.label} (back to {done.sim_time:.1f} s). Ctrl+Y brings it back")
        else:
            self.notices.say(f"Undone: {done.label}. Not enough memory for redo", "warning")
        self._check_color_mode()

    def redo(self) -> None:
        self.end_drag()
        done = self.history.redo()
        self.notices.say("Nothing to redo" if done is None else f"Redone: {done.label}")
        self._check_color_mode()

    def clear(self) -> None:
        self.end_drag()
        if self.engine.num_active > 0:
            self.record("clear")
            self.engine.clear()
            self.notices.say(CLEARED)
        else:
            self.notices.say("There are no particles")

    def restart(self, scene: str | None = None) -> None:
        """The start scene again, with the present force law and parameters. scene: another one, a key of START_SCENES."""
        self.end_drag()
        self.record("restart" if scene is None else "scene")
        self.engine.restart(scene)
        self.edited = False
        self.notices.withdraw(CLEARED)
        self.notices.say("Started again" if scene is None else START_SCENES[scene].label)

    def set_potential(self, kind: str) -> None:
        """Another force law. An edit, because it gives every particle a new mass or charge."""
        if kind != self.engine.potential_type:
            self.end_drag()
            self.record("another force")
            self.engine.set_potential(kind)
            self._check_color_mode()

    # ------------------------------------------------------------------ what else takes more than an assignment

    def change_speed(self, faster: bool) -> None:
        """The next time scale of playback.SPEEDS, as far as the configured range goes."""
        speed = next_speed(self.param("time_scale"), faster)
        if speed is not None:
            self.set_param("time_scale", speed)
        self.notices.say(f"Time scale {self.param('time_scale'):.3g}x")

    def set_fps_cap(self, cap: float) -> None:
        """The most frames per second: one of fps_caps, else ValueError."""
        if cap not in self.fps_caps:
            raise ValueError(f"FPS cap {cap!r}: use one of {self.fps_caps}")
        self.controls.fps_cap = cap

    def browse_image(self) -> None:
        """Let the user pick a picture, which is offered from now on."""
        name = self.images.browse()
        if name:
            self.notices.say(f"{name} can be spawned now")

    def spawn_image(self, path: str) -> None:
        """Add the particles that a picture stands for, as large as the window shows it."""
        camera, engine, name = self.camera, self.engine, os.path.basename(path)
        try:
            points = self.images.load(path, camera.cam_x, camera.cam_y, camera.zoom, self.controls.spawn_density,
                                      camera.width, camera.height, engine.universe_w, engine.universe_h)
        except ImageError as error:
            self.notices.say(f"{name} cannot be read: {error}", "error", seconds=8.0)
            return
        if len(points) == 0:
            self.notices.say(f"{name}: no particles. It is too dark, or beside the mesh", "warning")
            return
        if engine.free_slots(1):            # otherwise nothing comes of it, so there is nothing to undo
            self.record("image")
        outcome = engine.load_particles_from_array(points)
        if outcome.reason:
            self.notices.say(f"{name}: {outcome.reason}", "warning")
        else:
            self.notices.say(f"{name}: {format_number(outcome.done)} particles")

    def toggle_panels(self) -> None:
        """Hide the panels, or show them again. How to get them back is said once."""
        self.controls.ui_open = not self.controls.ui_open
        if self.controls.ui_open:
            self.notices.withdraw(HOW_TO_RETURN)
        elif not self._knows_the_key:
            self._knows_the_key = True
            self.notices.say(HOW_TO_RETURN)

    def cancel(self) -> None:
        """End the drag that is going on, or close what is open. If there is neither, ask whether to quit, and quit if that
        has just been asked: nothing is saved, so one Esc too many must not close the app."""
        if self.end_drag():
            self.notices.say("Cancelled")
        elif self.close_card():
            pass
        elif self._clock() - self._quit_asked <= QUIT_SECONDS:
            self.quit = True
            return
        else:
            self._quit_asked = self._clock()
            self.notices.say("Press Esc again to quit", "warning", QUIT_SECONDS)
            return
        self._quit_asked = -math.inf

    def ask_to_quit(self) -> None:
        """End the app. If that would lose something that the user has made, only when asked for a second time."""
        if self.edited and self.engine.live_count and self._clock() - self._loss_asked > LOSS_SECONDS:
            self._loss_asked = self._clock()
            self.notices.say("This scene is not saved. Quit again to close it", "warning", LOSS_SECONDS)
        else:
            self.quit = True
