"""
Everything the user can see, set and ask for, in one object. It knows neither a window nor a widget: the keys (ui.keymap),
the cards (ui.app_ui) and scripts all work on a Session, mostly through the table of commands (ui.commands).
"""
import math
import time
from collections.abc import Callable

from particle_mesh.number_text import format_number
from particle_mesh.physics.conservation import Conservation
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.history import History
from particle_mesh.physics.outcome import NO_FREE_PLACE, NO_FREE_PLACE_FOR_A_BLOB, Outcome
from particle_mesh.physics.pins import Pin
from particle_mesh.physics.registry import POTENTIALS
from particle_mesh.physics.scene_table import SCENES, SceneChoice, count_for, load_scene, refusal
from particle_mesh.physics.snapshots import snapshot_bytes
from particle_mesh.physics.solver_switch import no_room
from particle_mesh.physics.step_guard import StepGuard
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.legend import Legend
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.settings import Settings
from particle_mesh.ui.dialogs import NO_DIALOGS, Dialogs
from particle_mesh.ui.edits import Edits
from particle_mesh.ui.image_loader import ImageLoader
from particle_mesh.ui.notices import Notices
from particle_mesh.ui.own_scene import CLEARED, OwnScene
from particle_mesh.ui.pending import Pending, take_force, take_solver
from particle_mesh.ui.pictures import Pictures
from particle_mesh.ui.playback import Playback, next_speed
from particle_mesh.ui.sight import Sight
from particle_mesh.ui.state import Controls
from particle_mesh.ui.store import SceneFile, Store
from particle_mesh.view_state import ViewState

# A second Esc within this many seconds quits
QUIT_SECONDS = 2.0
LOSS_SECONDS = 6.0              # the same for quitting in one step, which would lose an edited scene
CANCELLED = "Picture cancelled"
NO_WALLS_HERE = "This scene has no walls. W puts some up"
HOW_TO_RETURN = "Press M to show the panels"
# Until they have used a tool
FIRST_STEPS = "Drag to paint, right-drag to erase, wheel to zoom. More scenes at the top left, F1 for all keys"
# Frame rate caps on offer besides FPS_TARGET, the configured one and none
FPS_CAPS = (240.0,)


class Session:
    def __init__(self, engine: SimulationEngine, camera: SimulationCamera, controls: Controls, view: ViewState,
                 palettes: Palettes, renderer: MeshRenderer, pictures: Pictures | None = None,
                 clock: Callable[[], float] = time.perf_counter, dialogs: Dialogs = NO_DIALOGS,
                 pictures_folder: str | None = None):
        """renderer: the mesh renderer, whose resolution can be changed. pictures: those that can be turned
        into particles; default: any, and those in the working folder are on offer. clock: seconds, for messages and the
        second Esc. dialogs: what asks the user for a file; default: nothing does. pictures_folder: where pictures of the
        window go; default: there are none."""
        self.engine = engine
        self.camera = camera
        self.controls = controls
        self.view = view
        self.palettes = palettes
        self.renderer = renderer
        settings = engine.settings
        self.pictures = pictures or Pictures(ImageLoader(dialogs))
        self.store = Store(dialogs, pictures_folder)        # files of scenes, and pictures of the window
        self.notices = Notices(clock)
        # Ends the mouse drag in the scene, and says whether there was one. ui.canvas_layer puts its own here
        self.cancel_drag: Callable[[], bool] = lambda: False
        self.tool_at_work: Callable[[], bool] = lambda: False       # likewise: whether that drag uses a tool
        # Closes what lies over the scene, the topmost first, and says whether there was something. ui.app_ui puts its own here
        self.close_card: Callable[[], bool] = lambda: False
        # What the panels leave free of the window, in pixels: left, bottom, right, top. ui.app_ui puts its own here
        self.free_area: Callable[[], tuple[float, float, float, float]] = lambda: (0.0, 0.0, float(camera.width),
                                                                                   float(camera.height))
        self.playback = Playback()
        self.clock = clock
        self.edits = Edits(self)                # the settings, and their changes
        self.pending = Pending(self)            # another force or solver that is on its way
        self.sight = Sight(self)                # where the camera looks, and what the colours stand for
        self.own = OwnScene(self)               # a scene that the user has made, and its start
        self.history = History(engine, settings.undo_memory_mb * 2 ** 20, self.edits.apply)
        self._undo_works = settings.undo_memory_mb > 0
        self.conservation = Conservation()      # of energy and momentum, while somebody looks at it
        self.step_guard = StepGuard()
        self.fps = 0.0                          # frames per second, as measured by the app
        self.speed = 0.0                        # simulated seconds per second, likewise
        self.fps_caps = (*sorted({settings.fps_target, controls.fps_cap, *FPS_CAPS} - {0.0}), 0.0)     # 0: none
        self._arriving = None                   # how many places of a crystal were free, on its way from the GPU
        self.quit = False                       # the app ends after this frame
        self._quit_asked = -math.inf            # when Esc last found nothing to cancel
        self._loss_asked = -math.inf            # when the user was last told what quitting would lose
        self.edited = False                     # since the start scene or another one was made
        self._own_palette = ""                  # the last one that did not come with a scene
        self.offer = ""                         # the message that offers a scene for the force: pending.take_force
        self._refusal = ""                      # why nothing, or not all, came of the last use of a tool
        self._knows_the_key = False             # that brings the panels back
        self._owners = {"engine": engine, "controls": controls, "view": view}       # by ParamSpec.owner

    @property
    def settings(self) -> Settings:
        """Those of the engine. With another solver some have other start values."""
        return self.engine.settings

    @property
    def step_dt(self) -> float:
        """How many seconds the step of this frame simulates."""
        return self.engine.step_length(self.controls.time_scale / self.settings.fps_target)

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

    @property
    def legend(self) -> Legend | None:
        """What the colours of the last picture stand for. None: there is no picture, or it is not known yet."""
        return self.renderer.legend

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

    def look_for_answers(self, busy: bool = False) -> None:
        """Call once per frame, for watch(), another force, files, the pictures and changes of settings that are over. busy: a
        tool is at work."""
        self.edits.update()
        free = self._arriving.poll() if self._arriving is not None else None
        if free is not None:
            self._arriving = None
            if free == 0:
                self.notices.say(NO_FREE_PLACE_FOR_A_BLOB if self.engine.potential.near else NO_FREE_PLACE, "warning")
        self.pending.look()
        self.store.poll(self)
        # While a file is on its way none begins: the file would take it along in the middle of that
        self.pictures.follow(self.engine, self.record, self.notices, hold=busy or self.pending.waits)
        self.own.look(busy)

    def record(self, edit: str) -> None:
        """Call before every change of the particles, with what it is about to do. If it cannot be undone, the user is
        told so, once."""
        self.finish_change()                                # which was asked for before this edit
        self.edits.end_change()                             # likewise
        self.pictures.finish(self.engine, self.notices)     # or the rest of it would belong to this edit
        self.edited = True
        self.conservation.edited()
        self.own.before(edit)
        worked, self._undo_works = self._undo_works, self.history.record(edit)
        if worked and not self._undo_works:
            engine = self.engine
            self.notices.say(f"Undo is off: {format_number(engine.num_active)} particles need "
                             f"{format_number(snapshot_bytes(engine), 2)}B", "warning")

    def finish_change(self) -> None:
        """What still waits for its force law or its solver happens now."""
        self.pending.finish()

    @property
    def force(self) -> str:
        """The force law that the user has chosen, a key of registry.POTENTIALS. The engine may follow some frames later."""
        return self.pending.force or self.engine.potential_type

    @property
    def can_undo(self) -> bool:
        return (bool(self.pending.force) or self.edits.pending or self.history.can_undo or self.pictures.placement is not None)

    @property
    def can_redo(self) -> bool:
        if self.edits.pending:
            return False
        return self.history.can_redo or self.pending.goes_back

    def undo(self) -> None:
        if self.pending.forget_force():     # chosen, but it does not act yet: this is all that there is to undo
            self.notices.say("Undone: another force")
            return
        self.finish_change()
        self.edits.end_change()
        if self.pictures.cancel():      # a picture that is not there yet: this is all that there is to undo
            self.notices.say(CANCELLED)
            return
        self.pictures.drop()
        self.end_drag()                 # or the button that is still down would go on
        self._back_to(self.history.undo_solver, self.history.undo_potential, self._undo)

    def _undo(self):
        done = self.history.undo()
        self._went_to(done)
        if done is None:
            self.notices.say("Nothing to undo")
        elif done.problem:
            self.notices.say(f"Not undone. {done.problem}", "error", seconds=8.0)
        elif done.sim_time is None:
            self.notices.say(f"Undone: {done.label}{self._now(done.values, ', back to ')}")
        elif done.reversible:
            self.notices.say(f"Undone: {done.label} (back to {done.sim_time:.1f} s). Ctrl+Y brings it back")
        else:
            self.notices.say(f"Undone: {done.label}. Not enough memory for redo", "warning")
        self.sight.check()

    def _went_to(self, done):
        """The scene after an undo or redo is not the one that was saved last, unless only settings have changed."""
        if done is not None and not done.problem:
            self.edited |= done.sim_time is not None or "pins" in done.values
            self.own.went_back(done.values, particles=done.sim_time is not None)

    def _now(self, values, before):
        """What a setting is now, if it is a single one."""
        return "".join(before + self.edits.text(key, value) for key, value in values.items()) if len(values) == 1 else ""

    def redo(self) -> None:
        self.finish_change()
        self.edits.end_change()
        self.end_drag()
        self._back_to(self.history.redo_solver, self.history.redo_potential, self._redo)

    def _back_to(self, solver, potential, change):
        if solver is None:
            self.pending.with_force(potential, change)
        else:
            self.pending.with_solver(solver, change)

    def _redo(self):
        done = self.history.redo()
        self._went_to(done)
        if done is None:
            self.notices.say("Nothing to redo")
        elif done.problem:
            self.notices.say(f"Not redone. {done.problem}", "error", seconds=8.0)
        else:
            self.notices.say(f"Redone: {done.label}{self._now(done.values, ', ') if done.sim_time is None else ''}")
        self.sight.check()

    def pin(self, x: float, y: float, mass: float) -> None:
        """Pin a mass, in particles, to this place. One change."""
        with self.edits.one("pins", "a pinned mass"):
            outcome = self.engine.pins.add(Pin(x, y, mass), self.engine.potential)
        if outcome.done:
            self.edited = True
            self.own.before("pin")
        self.tell(outcome)

    def unpin(self, x: float, y: float, radius: float) -> int:
        """Remove the pins within radius of there. Returns how many that were."""
        with self.edits.one("pins", "a pinned mass"):
            removed = self.engine.pins.remove(x, y, radius)
        self.edited |= removed > 0
        return removed

    def clear(self) -> None:
        self.end_drag()
        cancelled = self.pictures.cancel()
        self.pictures.drop()
        if self.engine.num_active > 0 or self.engine.pins:
            self.record("clear")
            with self.edits.together():
                self.engine.clear()
            own, engine = self.engine.scene.own, self.engine
            lost = self.own.refusal() if own else refusal(engine.solver, SCENES[engine.scene.key])
            self.notices.say(CLEARED if not lost else f"Cleared{'. Ctrl+Z brings it back' * self._undo_works}")
        else:
            self.notices.say(CANCELLED if cancelled else "There are no particles")

    def restart(self) -> None:
        """The scene as it began, with the present parameters. One from the gallery also has the present force law."""
        self.finish_change()                    # it may be another solver, which not every scene is for
        if self.engine.scene.own:
            self.own.restart()
            return
        if reason := refusal(self.engine.solver, SCENES[self.engine.scene.key]):
            self.notices.say(reason, "warning")
            return
        self.end_drag()
        self.pictures.drop()
        self.record("restart")
        with self.edits.together():
            outcome = self.engine.restart()
            self.store.file = SceneFile()
        self.made_a_scene("Started again")
        self.tell(outcome)

    def scene_count(self, key: str) -> int:
        """How many particles load_scene() gives this scene now."""
        return count_for(self.engine, SCENES[key], self.controls.scene_count)

    def load_scene(self, key: str, count: int | None = None, seed: int = 0) -> None:
        """Another scene, a key of scene_table.SCENES, with all that belongs to it: force, parameters, gas, colours and view.
        One edit. count: of particles; default: what the user has chosen, or what suits it. Another seed puts them elsewhere.
        The first one with springs comes some frames later."""
        self.finish_change()                    # it may be another solver, which not every scene is for
        engine, spec = self.engine, SCENES[key]
        if reason := refusal(engine.solver, spec):
            self.notices.say(reason, "warning")
        elif POTENTIALS[spec.potential].near:
            self.pending.with_force(spec.potential, lambda: self._load_scene(key, count, seed))
        else:
            self._load_scene(key, count, seed)

    def _load_scene(self, key, count, seed):
        engine, spec = self.engine, SCENES[key]
        self.end_drag()
        self.pictures.drop()
        self.record("scene")
        walls = engine.walls and bool(engine.scene.own or not SCENES[engine.scene.key].walls)       # which the user has put up
        if (palette := self.edits.read("palette")) != SCENES[engine.scene.key].palette:
            self._own_palette = palette
        with self.edits.together():
            outcome = load_scene(engine, SceneChoice(key, self.scene_count(key) if count is None else count, seed),
                                 keep_walls=walls and spec.potential == engine.potential_type)
            self.view.color_by = spec.color_by
            self.edits.apply("palette", spec.palette or self._own_palette or self.edits.usual()["palette"])
            self.sight.reset()
            self.store.file = SceneFile()
        self.made_a_scene("" if self.controls.ui_open else spec.label)      # its card at the top left says it
        if walls and not engine.walls:
            self.notices.say(NO_WALLS_HERE)
        self.tell(outcome)

    def made_a_scene(self, text: str) -> None:
        """There is another scene now, of which the user has made nothing yet. text: what to say, if anything."""
        self.edited = False
        self.engine.scene = self.engine.scene._replace(own=0)       # a file need not say which one it is
        self.controls.page = ""                 # the gallery that it was chosen from
        self.notices.withdraw(CLEARED)
        self.notices.withdraw(self.offer)
        if text:
            self.notices.say(text)

    def set_potential(self, kind: str) -> None:
        """Another force law, now or in a few frames (`force` says it at once). An edit, because it gives every particle a new
        mass or charge."""
        self.pending.forget_force()             # this one takes its place
        self.finish_change()
        if kind == self.engine.potential_type:
            return
        self.end_drag()
        self.pending.choose_force(kind, lambda: take_force(self, kind))

    def set_solver(self, kind: str) -> None:
        """Go on with another solver, a key of physics.solver.LABELS, two frames later."""
        self.finish_change()
        if reason := no_room(self.engine, kind):
            self.notices.say(reason, "warning", seconds=8.0)
        elif kind != self.settings.solver:
            self.pending.with_solver(kind, lambda: take_solver(self, kind))

    # ------------------------------------------------------------------ what else takes more than an assignment

    @property
    def changing(self) -> str | None:
        """The parameter whose slider is held."""
        return self.edits.changing

    def reset_settings(self) -> None:
        """All of them, as config.json says. The scene stays as it is."""
        self.notices.say("All settings are the usual ones again" if self.edits.reset() else "All settings are as they were")

    def reset_section(self, section: str, title: str) -> None:
        """The settings of one section of the inspector (edits.SECTIONS), as config.json says. title: what it is called."""
        if self.edits.reset(section, title):
            self.notices.say(f"{title}: back to the usual settings")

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

    def toggle_settings(self) -> None:
        """Hide the card of the settings, or show it again. The scene has its place meanwhile."""
        self.controls.settings_open = not self.controls.settings_open

    def toggle_panels(self) -> None:
        """Hide all cards, or show them again. How to get them back is said once."""
        self.controls.ui_open = not self.controls.ui_open
        if self.controls.ui_open:
            self.notices.withdraw(HOW_TO_RETURN)
        elif not self._knows_the_key:
            self._knows_the_key = True
            self.notices.say(HOW_TO_RETURN)

    def cancel(self) -> None:
        """End the drag that is going on, or close what is open. If there is neither, ask whether to quit, and quit if that
        has just been asked: nothing is saved by itself, so one Esc too many must not close the app."""
        cancelled = self.pictures.cancel()
        if self.end_drag() or cancelled:
            self.notices.say(CANCELLED if cancelled else "Cancelled")
        elif self.close_card():
            pass
        elif self.clock() - self._quit_asked <= QUIT_SECONDS:
            self.quit = True
            return
        else:
            self._quit_asked = self.clock()
            unsaved = "This scene is not saved: Ctrl+S saves it. " * self._would_be_lost
            self.notices.say(f"{unsaved}Press Esc again to quit", "warning", QUIT_SECONDS)
            return
        self._quit_asked = -math.inf

    @property
    def _would_be_lost(self):
        """Whether there is something that the user has made."""
        return bool(self.edited and (self.engine.live_count or self.engine.pins))

    def ask_to_quit(self) -> None:
        """End the app. If that would lose something that the user has made, only when asked for a second time."""
        if self._would_be_lost and self.clock() - self._loss_asked > LOSS_SECONDS:
            self._loss_asked = self.clock()
            self.notices.say("This scene is not saved: Ctrl+S saves it. Quit again to close it", "warning", LOSS_SECONDS)
        else:
            self.quit = True
