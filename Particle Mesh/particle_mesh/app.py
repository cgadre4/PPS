"""
Composition root: builds the window, engine, renderers and UI, and runs the frame loop.

Frame: another resolution, if asked for -> input, which runs the commands of keys -> brush spawn/erase -> engine.step(dt),
or engine.refresh(dt) while paused -> render (PM mesh or N-body circles) -> ImGui panel -> overlays -> window.show() -> FPS throttle (run() only).
dt = (1 / FPS_TARGET) * controls.time_scale, however many frames per second there are.
"""
import time
from collections.abc import Callable

import taichi as ti

from particle_mesh.physics.engine import MeshError, SimulationEngine
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.circle_renderer import CircleRenderer
from particle_mesh.render.colormap import Palettes
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.overlays import BrushOverlay
from particle_mesh.render.themes import THEMES
from particle_mesh.runtime import bootstrap
from particle_mesh.runtime.device import get_torch_device
from particle_mesh.runtime.upload_heap import hold_upload_heap
from particle_mesh.settings import Settings, load_settings
from particle_mesh.ui import win32
from particle_mesh.ui.input import InputController
from particle_mesh.ui.panel import Panel
from particle_mesh.ui.session import Session
from particle_mesh.ui.state import Controls, ResolutionRequest
from particle_mesh.view_state import ViewState

WINDOW_TITLE = "PyTorch + Taichi Flexible Physical Sandbox"
BACKGROUND = (0.02, 0.02, 0.03)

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
    def __init__(self, window: ti.ui.Window, session: Session, controller: InputController, panel: Panel,
                 brush: BrushOverlay, circle_renderer: CircleRenderer):
        self.window = window
        self.canvas = window.get_canvas()
        self.imgui = window.get_gui()
        self.session = session
        # The parts of the session that every frame needs
        self.engine = session.engine
        self.camera = session.camera
        self.palettes = session.palettes
        self.controls = session.controls
        self.view = session.view                # what is shown, and how
        self.mesh_renderer = session.renderer
        self.controller = controller
        self.panel = panel
        self.brush = brush
        self.circle_renderer = circle_renderer
        self.hook = None                # ui.win32.WindowHook, set by build_app
        self.upload_heap = None         # runtime.upload_heap.UploadHeapHold, set by build_app
        self.frame_dt = 1.0 / session.settings.fps_target       # simulated seconds per frame at time scale 1
        # For the readouts of FPS and speed, refreshed every 0.5 s
        self._fps_frames, self._fps_simulated = 0, 0.0
        self._fps_since = time.time()

    def _change_resolution(self):
        """Grant what the panel's resolution buttons asked for. The frame after the click only says that it is coming."""
        request = self.controls.resolution
        if not request.pending:
            return
        if not request.announced:
            request.announced = True
            return
        self.controls.resolution = done = ResolutionRequest()
        if request.physics is not None:
            try:
                self.engine.set_physics_multiplier(request.physics)
            except MeshError as error:
                print(f"[Mesh] {error}")
                done.problem = f"Not changed: {error}"
        if request.render is not None:
            self.mesh_renderer.set_render_multiplier(request.render)

    def frame(self) -> None:
        """One frame, without the FPS throttle."""
        self._change_resolution()
        engine, canvas, controls, view = self.engine, self.canvas, self.controls, self.view
        has_field = engine.solver.has_field

        # FPS and speed, as measured over half a second
        self._fps_frames += 1
        now = time.time()
        if now - self._fps_since >= 0.5:
            self.session.fps = self._fps_frames / (now - self._fps_since)
            self.session.speed = self._fps_simulated / (now - self._fps_since)
            self._fps_frames, self._fps_simulated = 0, 0.0
            self._fps_since = now

        # Keys, camera and this frame's brush action
        intent = self.controller.process(self.session)
        if intent.spawn:
            engine.add_galaxy(intent.world_x, intent.world_y, intent.world_radius, count=intent.spawn_count,
                              vel_mult=controls.spawn_vel, charge=controls.brush_charge, held=intent.held)
        if intent.erase:
            engine.remove_particles(intent.world_x, intent.world_y, intent.world_radius)
        if intent.erase_ended:
            engine.end_erasing()

        dt = self.frame_dt * controls.time_scale
        counts = None
        if self.session.playback.steps_this_frame():
            # The PM step can draw the particles in the same pass that moves them (counts is None if it did not)
            window = self.mesh_renderer.window(self.camera) if has_field and not view.show_potential else None
            counts = engine.step(dt, window)
            self._fps_simulated += dt
        else:
            engine.refresh(dt, need_field=view.show_potential or view.show_field)

        canvas.set_background_color(BACKGROUND)
        active_map = self.palettes.get(view.palette)
        if has_field and engine.num_active > 0:
            # Density or potential view and force arrows; possibly those of the previous frame (FramePresenter)
            self.mesh_renderer.render_pm(canvas, engine, self.camera, active_map, view, counts)
        else:
            self.mesh_renderer.reset()
            # Circles coloured by speed (or charge in Coulomb mode), computed on the sim device
            if engine.num_active > 0:
                self.circle_renderer.render_nbody(canvas, engine, self.camera, active_map)

        # The panel comes first: GGUI draws it on top of everything whatever the order, and the ring's upload can wait
        # for the GPU to finish the last picture. While the panel is hidden there is an arrow that brings it back
        panel_open = controls.ui_open
        if panel_open:
            self.panel.render(self.imgui, self.session)
        self.brush.draw_ring(canvas, intent.ring_norm, controls.radius, self.camera.width, self.camera.height,
                             erasing=intent.erase)
        if not panel_open:
            self.brush.draw_arrow(canvas)

        if self.session.quit:
            self.window.running = False
        self.window.show()

    def run(self) -> None:
        limiter = FrameLimiter()
        try:
            while self.window.running:
                self.frame()
                limiter.wait(self.controls.fps_cap)
        finally:
            self.close()

    def close(self) -> None:
        """Give back what other programs could use. May be called more than once."""
        if self.upload_heap is not None:
            self.upload_heap.close()
            self.upload_heap = None


def overlaps_frames(choice: bool | str, engine: SimulationEngine) -> bool:
    """Whether to show each PM frame one frame late while the GPU computes the next (display.OVERLAP_FRAMES). "auto":
    where it was measured to pay off (AUDIT §13), on CUDA with the fused kernels, whose steps never wait for the GPU."""
    if choice == "auto":
        return engine.device.type == "cuda" and engine.kernels.fused
    if not isinstance(choice, bool):
        raise ValueError(f"display.OVERLAP_FRAMES must be true, false or \"auto\", not {choice!r}")
    return choice


def build_app(settings: Settings, window_factory: WindowFactory | None = None,
              engine_factory: Callable[[Settings], SimulationEngine] = SimulationEngine, warm_up: bool = True) -> App:
    """
    Wires the app together: everything it makes gets its sizes and start values from `settings`. Requires
    bootstrap.init_taichi() first (the engine reads the active arch, CircleRenderer creates Taichi fields).
    window_factory: ti.ui.Window by default. engine_factory(settings) makes the engine. warm_up: prepare everything a
    frame can need, so that no first use of anything stalls; False starts sooner, for tests.
    """
    window_factory = window_factory or ti.ui.Window
    # Before the window, whose first uploads would otherwise go into that heap. Released by App.close, or at exit. The
    # N-body circles do not get any faster by it, so there the heap is left to other programs
    upload_heap = hold_upload_heap(settings.hold_upload_heap, get_torch_device()) if settings.solver == "pm" else None
    if upload_heap is not None:
        print(f"Upload heap: holding {upload_heap.held_bytes >> 20} MiB (display.HOLD_UPLOAD_HEAP)")
    window = window_factory(WINDOW_TITLE, (settings.width, settings.height), vsync=False, pos=(0, 0))
    # Wheel, keys and text from the Windows message loop; None elsewhere or if the window isn't found
    hook = win32.attach(WINDOW_TITLE)
    brush = BrushOverlay()

    engine = engine_factory(settings)
    bootstrap.print_status(engine)
    if warm_up:
        engine.warm_up()
    engine.precompute_kernel()

    palettes = Palettes(THEMES, engine.device)      # on the sim device; view.palette is the active one
    view = ViewState.from_settings(settings)
    camera = SimulationCamera(settings.width, settings.height, engine.universe_w, engine.universe_h)
    circle_renderer = CircleRenderer(settings.circle_buffer_size)
    mesh_renderer = MeshRenderer(engine.kernels, settings, overlap=overlaps_frames(settings.overlap_frames, engine))
    if warm_up and engine.solver.has_field:
        mesh_renderer.warm_up(engine, camera, palettes.get(view.palette), view)
    session = Session(engine, camera, Controls.from_settings(settings), view, palettes, mesh_renderer, settings)
    app = App(window, session, InputController(window, hook), Panel(), brush, circle_renderer)
    app.hook = hook
    app.upload_heap = upload_heap
    return app


def main(settings: Settings | None = None, window_factory: WindowFactory | None = None, warm_up: bool = True) -> App:
    """Run the app until its window closes. settings: default, this machine's (load_settings). warm_up: see build_app.
    Returns the App."""
    settings = settings or load_settings()
    bootstrap.configure_torch_env()
    bootstrap.init_taichi(settings.taichi_backend)
    app = build_app(settings, window_factory, warm_up=warm_up)
    app.run()
    return app
