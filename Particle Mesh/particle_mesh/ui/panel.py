import ctypes
import glob
import math
from collections.abc import Callable

import taichi as ti

from particle_mesh.geometry import RENDER_MULTIPLIERS
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.colormap import Palettes
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.settings import Settings
from particle_mesh.ui.image_loader import browse_custom_image, load_image_particles
from particle_mesh.ui.state import Controls

IMAGE_PATTERNS = ('*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff')
# Zoom factor of the panel's Zoom In / Zoom Out buttons
PANEL_ZOOM_STEP = 1.5
# Frame rate caps the panel offers besides FPS_TARGET, the configured one and none
FPS_CAPS = (240.0,)


def scan_images() -> list[str]:
    """Spawnable images in the working folder."""
    files = []
    for pattern in IMAGE_PATTERNS:
        files.extend(glob.glob(pattern))
    return sorted(set(files))


def slider(gui: ti.ui.Gui, label: str, value: float, low: float, high: float) -> float:
    """The slider's new value, or `value` itself if the user did not move it. ImGui works in float32, so an untouched
    slider hands back a rounded value, which must not find its way into the simulation."""
    new = gui.slider_float(label, value, low, high)
    return value if ctypes.c_float(new).value == ctypes.c_float(value).value else new


class SimulationGUI:
    def __init__(self, engine: SimulationEngine, camera: SimulationCamera, settings: Settings, palettes: Palettes,
                 controls: Controls, mesh_renderer: MeshRenderer, browse: Callable = browse_custom_image,
                 load: Callable = load_image_particles, scan: Callable[[], list[str]] = scan_images):
        """
        The ImGui control panel. It calls engine commands, writes engine parameters and the shared Controls
        (brush, spawn and time-scale values, requests for another resolution) in place. settings: the slider ranges and
        the panel's size. mesh_renderer: whose resolution it shows. browse / load / scan are the image picker, image
        loader and folder scan (injectable for tests).
        """
        self.engine = engine
        self.mesh_renderer = mesh_renderer
        self.palettes = palettes  # colour themes (render.colormap.Palettes)
        self.controls = controls  # ui.state.Controls
        self.camera = camera
        self.settings = settings
        self._owners = {"engine": engine, "controls": controls, "view": engine.view}    # by ParamSpec.owner
        self._browse = browse
        self._load = load
        self._scan = scan
        self.ui_w = settings.ui_width       # panel width, fraction of the window
        self.fps_caps = [*sorted({settings.fps_target, controls.fps_cap, *FPS_CAPS} - {0.0}), 0.0]

        # Image spawner variables. The folder is scanned once (and on "Rescan"), not every frame.
        self.custom_image_path = None
        self.custom_image_name = None
        self.image_files = self._scan()

    def _param(self, gui, key):
        """The slider of a parameter (params.PARAMS), labelled "<label>###<key>": ImGui identifies it by what follows ###,
        so the label may change. On a logarithmic scale ImGui would show the exponent only, so there the label contains
        the value. Returns whether the user moved it; only then is the value written."""
        spec = self.settings.param(key)
        owner = self._owners[spec.owner]
        value = getattr(owner, spec.attribute)
        if spec.scale == "log":
            low, high, shown = math.log10(spec.low), math.log10(spec.high), math.log10(value)
            new = slider(gui, f"{spec.label}: {spec.text(value)}###{key}", shown, low, high)
        else:
            low, high, shown = spec.low, spec.high, value
            new = slider(gui, f"{spec.label}###{key}", shown, low, high)
        if new == shown:
            return False
        if ctypes.c_float(new).value in (ctypes.c_float(low).value, ctypes.c_float(high).value):
            new = spec.low if new < (low + high) / 2 else spec.high     # an end means the end, not nearly
        elif spec.scale == "log":
            new = 10.0 ** new
        setattr(owner, spec.attribute, spec.clamp(new))
        return True

    def _scene_centre(self):
        """Screen pixel at the centre of the scene area, right of the panel (the panel is open while it draws)."""
        return (self.ui_w + (1.0 - self.ui_w) / 2.0) * self.camera.width, self.camera.height / 2.0

    def _zoom_controls(self, gui):
        """Zoom slider (log2 of the zoom, between the camera's limits) and Zoom In / Zoom Out buttons, all about the
        centre of the scene area."""
        cam = self.camera
        log_zoom = math.log2(cam.zoom)
        new_log = slider(gui, "Zoom (log2)", log_zoom, math.log2(cam.min_zoom), math.log2(cam.max_zoom))
        if new_log != log_zoom:
            cam.zoom_around_mouse(*self._scene_centre(), 2.0 ** new_log / cam.zoom)
        if gui.button("Zoom In"):
            cam.zoom_around_mouse(*self._scene_centre(), PANEL_ZOOM_STEP)
        if gui.button("Zoom Out"):
            cam.zoom_around_mouse(*self._scene_centre(), 1.0 / PANEL_ZOOM_STEP)

    def _fps_controls(self, gui, fps):
        controls, target = self.controls, self.settings.fps_target
        gui.text(f"FPS: {fps:.1f} ({f'at most {controls.fps_cap:g}' if controls.fps_cap else 'no cap'})")
        for cap in self.fps_caps:
            if gui.button(f"FPS cap: {cap:g}" if cap else "FPS cap: off"):
                controls.fps_cap = cap
        gui.text(f"Every frame is 1/{target:g} s: time runs faster above {target:g} FPS")

    def _resolution_controls(self, gui):
        """The buttons only ask. The app grants it after the next frame, which says so here (ui.state.ResolutionRequest)."""
        engine, view, request = self.engine, self.mesh_renderer.picture, self.controls.resolution
        grid = engine.grid
        gui.text("")
        gui.text("--- RESOLUTION ---")
        gui.text(f"Physics mesh {grid.width} x {grid.height}, cell {grid.cell_size:g} (x{engine.physics_multiplier})")
        gui.text(f"Render {view.width} x {view.height} (x{view.cell})")
        gui.text("Preparing the mesh..." if request.pending else request.problem)     # always a line: nothing jumps
        for multiplier in engine.base_grid.multipliers():
            if gui.button(f"Physics x{multiplier}"):
                request.physics = multiplier
        for multiplier in RENDER_MULTIPLIERS:
            if gui.button(f"Render x{multiplier}"):
                request.render = multiplier

    def _spawn_image(self, path, spawn_density):
        camera = self.camera
        np_coords = self._load(
            path,
            camera.cam_x, camera.cam_y, camera.zoom,
            spawn_density, camera.width, camera.height,
            self.engine.universe_w, self.engine.universe_h
        )
        if np_coords is not None:
            self.engine.load_particles_from_array(np_coords)

    def render(self, gui: ti.ui.Gui, fps_display: float) -> None:
        """Renders the ImGui panel. Its sliders write the engine's parameters and self.controls in place."""
        engine, controls = self.engine, self.controls
        pm = engine.solver_type == 'pm'
        gui.begin("Simulation Controls", 0.0, 0.0, self.ui_w, 1.0)

        # --- System Stats ---
        gui.text("--- SYSTEM STATS ---")
        gui.text(f"Solver: {engine.solver_type.upper()}")
        gui.text(f"Total Stars: {engine.live_count} / {engine.capacity()}")
        self._fps_controls(gui, fps_display)

        # The picture of N-body mode is made of dots, not of render cells
        if pm:
            self._resolution_controls(gui)

        gui.text("")
        gui.text("--- ACTIVE POTENTIAL ---")
        gui.text(f"Selected: {engine.potential_type.upper()}")
        if gui.button("Force: Gravity"):
            engine.set_potential('gravity')
        if gui.button("Force: Lennard-Jones"):
            engine.set_potential('lennard_jones')
        if gui.button("Force: Mutual Springs"):
            engine.set_potential('harmonic')
        if gui.button("Force: Coulomb"):
            engine.set_potential('coulomb')  # randomises +/-1 charges

        # --- Gas Pressure (PM Mode only) ---
        if pm:
            gui.text("")
            gui.text("--- GAS PRESSURE ---")
            gui.text(f"Selected: {engine.pressure_model.upper()}")
            if gui.button("Gas: Cold Dust (None)"):
                engine.set_pressure_model('none')
            if gui.button("Gas: Isothermal (Linear)"):
                engine.set_pressure_model('isothermal')
            if gui.button("Gas: Polytropic (Adiabatic)"):
                engine.set_pressure_model('polytropic')

        # --- Visual Theme Theme ---
        gui.text("")
        gui.text("--- VISUALS ---")
        gui.text(f"Theme: {self.palettes.names[engine.color_theme]}")
        if gui.button("Next Color Theme"):
            engine.color_theme = self.palettes.cycle(engine.color_theme)
        self._zoom_controls(gui)

        # --- Advanced View Settings (PM Mode only) ---
        if pm:
            gui.text("")
            gui.text("--- VIEW SETTINGS ---")
            self._param(gui, "potential_min_log")
            self._param(gui, "potential_max_log")
            self._param(gui, "field_min_log")
            self._param(gui, "field_max_log")

        # --- Engine Modifiers ---
        gui.text("")
        gui.text("--- ENGINE MODIFIERS ---")

        # Universal Force Range (Yukawa screening)
        if self._param(gui, "gravity_range"):
            engine.request_kernel_rebuild()

        # Gas pressure scaling (PM Mode only)
        if pm:
            self._param(gui, "pressure")
            if engine.pressure_model == 'polytropic':
                self._param(gui, "polytropic_gamma")

        self._param(gui, "friction")

        # Force Softening
        # Softening length in world units: Plummer epsilon of N-body and of the sampled PM kernels (and the pressure
        # smoothing length). The sampled kernels depend on it, so changes rebuild them.
        if self._param(gui, "softening_length"):
            engine.request_kernel_rebuild()

        self._param(gui, "time_scale_log")

        # --- Potential Coefficients ---
        gui.text("")
        gui.text("--- POTENTIAL COEFFICIENTS ---")
        if engine.potential_type in ('gravity', 'coulomb'):
            self._param(gui, "gravity")

        elif engine.potential_type == 'harmonic':
            self._param(gui, "spring_k")

        elif engine.potential_type == 'lennard_jones':
            self._param(gui, "epsilon")
            if self._param(gui, "sigma"):
                engine.request_kernel_rebuild()
            if engine.crowding.value >= 2:
                gui.text(f"Dense scene: force divided by {engine.crowding.value}")

        # --- Uniform Gravity Field ---
        gui.text("")
        gui.text("--- UNIFORM FIELD ---")
        self._param(gui, "uniform_gravity_mag")
        self._param(gui, "uniform_gravity_angle")

        # --- Spawner Brush ---
        gui.text("")
        gui.text("--- SPAWNER BRUSH ---")
        self._param(gui, "brush_radius")
        # Gravity: multiple of the circular orbit speed (1 = equilibrium disk, negative = counter-rotating).
        # Other potentials: thermal speed multiplier.
        self._param(gui, "spawn_velocity")
        self._param(gui, "spawn_density")

        spawn_type_text = "Uniform Disk" if engine.uniform_spawn else "Dense Core"
        gui.text(f"Spawn Mode: {spawn_type_text}")
        if gui.button("Toggle Spawn Mode"):
            engine.uniform_spawn = not engine.uniform_spawn

        # --- Astro-Image Loading ---
        gui.text("")
        gui.text("--- LOAD ASTRO-IMAGE ---")
        if gui.button("Browse Image (Explorer)..."):
            path, name = self._browse()
            if path:
                self.custom_image_path = path
                self.custom_image_name = name

        if self.custom_image_path and self.custom_image_name:
            if gui.button(f"Spawn {self.custom_image_name}"):
                self._spawn_image(self.custom_image_path, controls.spawn_density)

        # Images in the working folder (scanned at startup; rescan on demand)
        if gui.button("Rescan Images"):
            self.image_files = self._scan()
        for img_name in self.image_files:
            if img_name != self.custom_image_name and gui.button(f"Spawn {img_name}"):
                self._spawn_image(img_name, controls.spawn_density)

        # --- Shortcuts Legend ---
        gui.text("")
        gui.text("--- CONTROL HOTKEYS ---")
        gui.text("LMB: Spawn | RMB: Delete")
        gui.text("Space+LMB / MMB Drag: Pan View")
        gui.text("Wheel, Ctrl+LMB Drag or Up/Down: Zoom")
        gui.text("Ctrl+RMB Drag: Brush Size")
        if pm:
            gui.text("P: Toggle Potential View")
            gui.text("F: Toggle Vector Field")
        gui.text("R: Reset View")
        gui.text("Left/Right Arrow: Color Theme")

        gui.text("")
        gui.text("--- DEBUG READOUT ---")
        gui.text(f"Zoom Level: {self.camera.zoom:.2f}x")

        if gui.button("Reset View"):
            self.camera.reset()

        gui.end()
