"""
Composition root: builds the window, engine, renderer and UI, and runs the frame loop.

Frame: another resolution, if asked for -> input, which runs the commands of keys and buttons -> camera -> the tool ->
engine.step(dt), or engine.refresh(dt) while paused -> the cards, which are painted while the GPU steps -> render, with the
cards over the picture -> window.show() -> FPS throttle (run() only).
dt = (1 / FPS_TARGET) * controls.time_scale, however many frames per second there are.
"""
import collections
import functools
import gc
import itertools
import os
import sys
import time
from collections.abc import Callable, Iterator

import taichi as ti
import torch

from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.warm_up import steps
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.compose import UiPlane
from particle_mesh.render.ggui_window import Window
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.runtime import bootstrap
from particle_mesh.runtime.device import get_torch_device
from particle_mesh.runtime.upload_heap import hold_upload_heap
from particle_mesh.settings import ConfigError, Settings, load_settings
from particle_mesh.ui import keymap, win32
from particle_mesh.ui.app_ui import AppUi
from particle_mesh.ui.canvas_layer import CanvasLayer
from particle_mesh.ui.dialogs import NO_DIALOGS, Dialogs
from particle_mesh.ui.input import InputReader
from particle_mesh.ui.router import Router
from particle_mesh.ui.scale import fitting_scale
from particle_mesh.ui.session import FIRST_STEPS, Session
from particle_mesh.ui.start_screen import show_start
from particle_mesh.ui.state import Controls, ResolutionRequest
from particle_mesh.ui.user_file import Memory, UserFile
from particle_mesh.view_state import ViewState

WINDOW_TITLE = "Particle Mesh"
BACKGROUND = (0.0, 0.0, 0.0)         # as an empty place in a picture
WARM_UP_FRAMES = 3                  # that do not count for the frame rate
FIRST_START = 6.0                   # seconds that the first part of the warm-up only takes if it has to compile
FASTER_AFTER = 0.5                  # seconds for reading what the window will be busy with: see App._prepare_faster

WindowFactory = Callable[..., ti.ui.Window]     # called like ti.ui.Window


class FrameLimiter:
    """
    Holds the frame rate at a cap by keeping a schedule. time.sleep wakes up a little late every time (0.2 to 0.3 ms on
    Windows); sleeping for the rest of each frame by itself would lose that in every frame, 7 % of the rate at 240 FPS.
    """

    def __init__(self):
        self._cap = None
        self._due = 0.0         # when the last frame should have ended

    def wait(self, cap: float) -> None:
        """Call after every frame. cap: frames per second, 0 for no limit."""
        now = time.perf_counter()
        if cap != self._cap:
            self._cap, self._due = cap, now
        elif cap > 0:
            # At most one frame behind: a slow frame must not be followed by a burst of fast ones
            self._due = max(self._due + 1.0 / cap, now - 1.0 / cap)
            if self._due > now:
                time.sleep(self._due - now)


class App:
    def __init__(self, window: ti.ui.Window, session: Session, reader: InputReader):
        self.window = window
        self.canvas = window.get_canvas()
        self.session = session
        # The parts of the session that every frame needs
        self.engine = session.engine
        self.camera = session.camera
        self.palettes = session.palettes
        self.controls = session.controls
        self.view = session.view                # what is shown, and how
        self.mesh_renderer = session.renderer
        self.reader = reader
        self.canvas_layer, self.app_ui = CanvasLayer(session), AppUi(session)
        self.interface = self._interface_for(self.app_ui)       # what the picture is shown with, where the cards go
        self._next: tuple[AppUi, UiTiles | UiPlane] | None = None       # the same in another size, until all of it is painted
        self.router = Router((self.app_ui, self.canvas_layer), functools.partial(keymap.run, session))
        self.hook = None                # ui.win32.WindowHook, set by build_app
        self.memory: Memory | None = None       # what the user has set, for the next start. Set by build_app
        self.upload_heap = None         # runtime.upload_heap.UploadHeapHold, set by build_app
        self.warming: Iterator[str] = iter(())      # what later frames may need, a part per item. Set by build_app
        self.opening = False            # the scene waits for the end of `warming`. Set by build_app
        self._solver = self.engine.solver.key       # that everything here was made for
        self._warm: set[tuple[str, int]] = set()    # solvers and cell sizes for which nothing is left to warm up
        self._looked_at = self._scene()             # for a faster solver
        self._faster_at: float | None = None        # when it will be prepared
        # For the readouts of FPS and speed, refreshed every 0.5 s. The first frames do not count: much is made in them
        self._fps_frames, self._fps_simulated = -1 - WARM_UP_FRAMES, 0.0
        self._fps_since = time.time()

    def _interface_for(self, app_ui):
        ui = app_ui.ui
        return (UiTiles(ui.width, ui.height, ui.scale) if self.mesh_renderer.shader
                else UiPlane(ui.width, ui.height, self.engine.device))

    def _change_ui_scale(self, time):
        """Cards of another size are made beside those on the screen, a little in every frame, and take their place when all
        of them are there and nobody has a hand on the old ones."""
        wanted, shown = self.controls.ui_scale, self.app_ui
        if wanted != (self._next[0] if self._next else shown).scale:
            self._next = None
            if wanted != shown.scale:
                app_ui = AppUi(self.session, before=shown)
                self._next = app_ui, self._interface_for(app_ui)
        elif self._next:
            app_ui, interface = self._next
            app_ui.draw(interface, time)
            if app_ui.complete and self.router.owner is None and not shown.takes_keys():
                interface.make_room()
                self.router.replace(shown, app_ui)
                app_ui.begin()
                self.session.sight.keep_start()
                self.app_ui, self.interface, self._next = app_ui, interface, None

    def _change_resolution(self):
        """Grant what the buttons for the resolution asked for. The frame after the click only says that it is coming."""
        request = self.controls.resolution
        if not request.pending:
            return
        if not request.announced:
            request.announced = True
            return
        self.controls.resolution = ResolutionRequest()
        if request.physics is not None:
            collections.deque(self.warming, 0)      # it would keep the old solver
            outcome, grid = self.engine.set_physics_multiplier(request.physics), self.engine.grid
            if outcome.reason:
                self.session.notices.say(f"Not changed. {outcome.reason}", "error", seconds=8.0)
            else:
                self.session.notices.say(f"Physics mesh {grid.width} x {grid.height}")
        if request.render is not None:
            self.mesh_renderer.set_render_multiplier(request.render)
        if request.solver is not None:
            request.solver()
            self._follow_solver()

    def _follow_solver(self):
        """What the picture and the later frames need is not the same for another solver."""
        engine = self.engine
        if engine.solver.key != self._solver:
            self._solver = engine.solver.key
            self.mesh_renderer.set_solver_mode(has_glass(self.session.settings.glass, engine))
            self.warming = iter(())
            if (self._solver, engine.physics_multiplier) not in self._warm:
                self.warming = itertools.chain(steps(engine), self.mesh_renderer.warm_up(
                    engine, self.camera, self.palettes.get(self.view.palette), self.view))
                next(self.warming, None)    # what the next frame needs anyway

    def _warm_up(self):
        """One more part of what later frames may need, a seventh of a second at most. Not while the user does something: that
        would be felt, and what he needs is compiled when he needs it."""
        if self._fps_frames > 0 and not self.router.busy and not self.app_ui.takes_keys():
            if next(self.warming, None) is None:
                self._warm.add((self._solver, self.engine.physics_multiplier))
                self.opening = False

    def _stands(self, frame):
        """Whether the scene stands still after its first step, although it is not paused. After the start the time begins when
        everything is prepared, or the scene would jerk for its first two seconds. Whoever does something does not have to
        wait: the rest is prepared between his frames."""
        self.opening = self.opening and not (self.router.busy or frame.presses)
        return self.opening and self.engine.step_count > 0

    def _scene(self):
        return self.engine.physics_multiplier, self.engine.scene_version

    def _prepare_faster(self, now):
        """For many particles some meshes have a faster solver, but it has to be loaded. That is looked at when the mesh or the
        scene has changed. A message comes first, and nobody has a hand on anything."""
        solver, count = self.engine.solver, self.engine.num_active
        if self.router.busy:
            return
        if self._faster_at is None:
            if self._scene() != self._looked_at:
                self._looked_at = self._scene()
                if count >= solver.faster_from:
                    self._faster_at = now + FASTER_AFTER
                    self.session.notices.say("Preparing a faster solver for this mesh. The first time on a computer this takes "
                                             "about 15 s")
        elif now >= self._faster_at:
            self._faster_at = None
            if count >= solver.faster_from and (problem := prepare_faster(self.engine)):
                self.session.notices.say(f"No faster solver: {problem}", "error", seconds=8.0)

    def frame(self) -> None:
        """One frame, without the FPS throttle."""
        self._change_resolution()
        engine, canvas, view = self.engine, self.canvas, self.view

        # FPS and speed, as measured over half a second
        self._fps_frames += 1
        now = time.time()
        if self._fps_frames <= 0:
            self._fps_since, self._fps_simulated = now, 0.0
        elif now - self._fps_since >= 0.5:
            self.session.fps = self._fps_frames / (now - self._fps_since)
            self.session.speed = self._fps_simulated / (now - self._fps_since)
            self._fps_frames, self._fps_simulated = 0, 0.0
            self._fps_since = now
        self._warm_up()
        self._prepare_faster(now)

        # Keys, camera and this frame's brush action
        frame = self.reader.read()
        self.router.process(frame)
        self.canvas_layer.frame(frame, self.router)
        self._follow_solver()

        dt = self.session.step_dt
        counts = None
        if not self._stands(frame) and self.session.playback.steps_this_frame():
            # The step may draw the particles in the same pass that moves them (counts is None if it did not)
            window = None if view.show_potential else self.mesh_renderer.window(self.camera)
            counts = engine.step(dt, window)
            self._fps_simulated += dt
            self.session.step_guard.update(engine)
            if self.app_ui.details.visible and self.controls.ui_open:       # only for who looks: it takes a while
                self.session.conservation.update(engine, now)
        else:
            engine.refresh(dt, need_field=view.show_potential or view.show_field)

        canvas.set_background_color(BACKGROUND)
        active_map = self.palettes.get(view.palette)
        self.app_ui.draw(self.interface, frame.pointer.time, self.canvas_layer.tag)
        self._change_ui_scale(frame.pointer.time)
        self.interface.ring(self.canvas_layer.ring)
        self.mesh_renderer.set_covered(self.app_ui.ui.covered())
        self.mesh_renderer.changing, self.mesh_renderer.flashing = self.session.changing, self.session.sight.flashing
        if engine.num_active > 0:
            # Density or potential view and force arrows; possibly those of the previous frame (FramePresenter)
            self.mesh_renderer.render_particles(canvas, engine, self.camera, active_map, view, counts,
                                                self.interface)
        else:
            self.mesh_renderer.render_empty(canvas, engine, self.camera, self.interface)

        if self.hook is not None and self.hook.take_close():
            self.session.ask_to_quit()
        if self.memory is not None:
            self.memory.update(self.app_ui.inspector)
        if self.session.quit:
            self.window.running = False
        self.window.show()

    def run(self) -> None:
        # What the libraries have made by now stays. Without this Python looks through all of it now and then: 80 ms
        gc.freeze()
        limiter = FrameLimiter()
        try:
            while not self._ended():
                self.frame()
                limiter.wait(self.controls.fps_cap)
        finally:
            self.close()

    def _ended(self):
        """Whether the window is closed and everything is written. If a save fails that was still going on, the app goes on as
        well: the user has to hear of it, and the scene is still there."""
        if self.window.running:
            return False
        if self.memory is not None:
            self.memory.write()
        if self.session.store.finish(self.session):
            return True
        self.window.running, self.session.quit = True, False
        return False

    def close(self) -> None:
        """Give back what other programs could use. May be called more than once."""
        if self.upload_heap is not None:
            self.upload_heap.close()
            self.upload_heap = None
        if self.hook is not None:
            self.hook.detach()              # or nobody could close the window of a program that has ended with an exception
            self.hook = None


def prepare_faster(engine: SimulationEngine) -> str:
    """engine.solver.prepare_faster(), but returns what went wrong, or nothing."""
    try:
        engine.solver.prepare_faster()
    except Exception as error:              # whatever it is, the solver goes on as before
        return f"{type(error).__name__}: {error}"
    return ""


def overlaps_frames(choice: bool | str, engine: SimulationEngine) -> bool:
    """Whether to show each frame one frame late while the GPU computes the next (display.OVERLAP_FRAMES). "auto":
    where it was measured to pay off (AUDIT §13), on CUDA with the fused kernels, whose steps never wait for the GPU."""
    if choice == "auto":
        return engine.device.type == "cuda" and engine.kernels.fused
    if not isinstance(choice, bool):
        raise ValueError(f"display.OVERLAP_FRAMES must be true, false or \"auto\", not {choice!r}")
    return choice


def uses_shader(choice: str, window: ti.ui.Window) -> bool:
    """Whether the window's shader puts the user interface over the picture (display.UI_COMPOSITOR), and not torch. "auto" and
    "shader": where the window has ours."""
    return choice != "torch" and getattr(window, "has_shader", False)


def hands_over_numbers(choice: bool | str, device: torch.device) -> bool:
    """Whether to give our shader pictures of numbers instead of colours (display.INDEXED_IMAGE). "auto": where it was
    measured to pay off (AUDIT §14), on CUDA."""
    return device.type == "cuda" if choice == "auto" else choice


def has_glass(choice: bool | str, engine: SimulationEngine) -> bool:
    """Whether the cards are frosted glass (display.GLASS) and not flat. "auto": with the mesh solver on CUDA. The exact one
    makes so short a frame that it would show, and behind its cards there is little to see."""
    return engine.device.type == "cuda" and engine.solver.has_field if choice == "auto" else choice


def build_app(settings: Settings, window_factory: WindowFactory | None = None,
              engine_factory: Callable[[Settings], SimulationEngine] = SimulationEngine, warm_up: bool = True,
              dialogs: Dialogs = NO_DIALOGS, pictures_folder: str | None = None,
              user_file: UserFile | None = None) -> App:
    """
    Wires the app together: everything it makes gets its sizes and start values from `settings`. Requires
    bootstrap.init_taichi() first (the engine reads the active arch).
    window_factory: by default a window with our shader (ggui_window). engine_factory(settings) makes the
    engine. warm_up: prepare what the first frames need, and the rest while they run (App.warming), so that no first use of
    anything stalls; False: nothing, for tests. dialogs: what asks the user for a file. pictures_folder: where pictures of the
    window go. user_file: where some settings are kept for the next start; None: they are not, and the app starts as `settings`
    says. Only main() passes the real ones: nothing else may open a window, or read and write among the user's files.
    """
    # Before the window, whose first uploads would otherwise go into that heap. Released by App.close, or at exit
    upload_heap = hold_upload_heap(settings.hold_upload_heap, get_torch_device())
    if upload_heap is not None:
        print(f"Upload heap: holding {upload_heap.held_bytes >> 20} MiB (display.HOLD_UPLOAD_HEAP)")
    window = (window_factory or Window)(WINDOW_TITLE, (settings.width, settings.height), vsync=False, pos=(0, 0))
    # Wheel, keys and text from the Windows message loop; None elsewhere or if the window isn't found
    hook = win32.attach(WINDOW_TITLE)
    size, shader = (settings.width, settings.height), uses_shader(settings.ui_compositor, window)
    if warm_up:
        show_start(window, *size, fitting_scale(*size, settings.ui_scale), shader, get_torch_device())

    engine = engine_factory(settings)
    bootstrap.print_status(engine)
    warming, began = steps(engine) if warm_up else iter(()), time.monotonic()
    next(warming, None)
    if warm_up:
        if time.monotonic() - began > FIRST_START:      # on this computer: frames that take seconds each would look broken
            collections.deque(warming, 0)
        if engine.num_active >= engine.solver.faster_from and (problem := prepare_faster(engine)):
            print(f"[Kernels] No faster solver for this mesh: {problem}")
    engine.precompute_kernel()

    palettes = Palettes(engine.device)      # on the sim device; view.palette is the active one
    view = ViewState.from_settings(settings)
    camera = SimulationCamera(settings.width, settings.height, engine.universe_w, engine.universe_h)
    camera.glides = settings.motion
    mesh_renderer = MeshRenderer(engine.kernels, settings, overlap=overlaps_frames(settings.overlap_frames, engine),
                                 shader=shader,
                                 indexed=hands_over_numbers(settings.indexed_image, engine.device),
                                 glass=has_glass(settings.glass, engine))
    if warm_up:
        warming = itertools.chain(warming, mesh_renderer.warm_up(engine, camera, palettes.get(view.palette), view))
    session = Session(engine, camera, Controls.from_settings(settings), view, palettes, mesh_renderer, dialogs=dialogs,
                      pictures_folder=pictures_folder)
    app = App(window, session, InputReader(window, settings.width, settings.height, hook))
    if user_file is not None:
        app.memory = Memory(user_file, session, app.app_ui.inspector)
    session.sight.reset(seconds=0.0)         # only the app knows what its cards leave free
    session.notices.say(FIRST_STEPS, seconds=12.0)
    app.hook, app.warming, app.opening = hook, warming, warm_up
    session.pictures.loader.owner = session.store.owner = hook.hwnd if hook is not None else None
    app.upload_heap = upload_heap
    return app


def user_file_path() -> str:
    """Where the settings of the user are kept: $PPS_USER_FILE, if that is set."""
    folder = (os.path.join(os.environ["APPDATA"], "ParticleMesh") if sys.platform == "win32" and os.environ.get("APPDATA") else
              os.path.join(os.path.expanduser("~"), ".config", "particle-mesh"))
    return os.environ.get("PPS_USER_FILE") or os.path.join(folder, "settings.json")


def main(settings: Settings | None = None, window_factory: WindowFactory | None = None, warm_up: bool = True) -> App:
    """Run the app until its window closes. settings: default, this machine's (load_settings). warm_up: see build_app.
    Returns the App. A mistake in the configuration ends the program with a message."""
    try:
        settings = settings or load_settings()
    except ConfigError as error:
        sys.exit(str(error))                # to stderr, with exit code 1
    bootstrap.configure_torch_env()
    bootstrap.init_taichi(settings.taichi_backend)
    app = build_app(settings, window_factory, warm_up=warm_up, dialogs=win32.DIALOGS,
                    pictures_folder=os.path.join(win32.pictures_folder(), "Particle Mesh"),
                    user_file=UserFile(user_file_path()))
    app.run()
    return app
