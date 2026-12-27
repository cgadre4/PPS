import ctypes
import glob
import math
from collections.abc import Callable

import taichi as ti

from particle_mesh.geometry import RENDER_MULTIPLIERS
from particle_mesh.physics import registry
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.spawner import crystal_count
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.colormap import Palettes
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.settings import Settings
from particle_mesh.ui.image_loader import browse_custom_image, load_image_particles
from particle_mesh.ui.state import Controls
from particle_mesh.view_state import ViewState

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
                 controls: Controls, view: ViewState, mesh_renderer: MeshRenderer, browse: Callable = browse_custom_image,
                 load: Callable = load_image_particles, scan: Callable[[], list[str]] = scan_images):
        """
        The ImGui control panel. It calls engine commands and writes the shared Controls (brush, spawn and time-scale
        values, requests for another resolution) and the ViewState (what is shown, and how) in place. settings: the slider ranges and
        the panel's size. mesh_renderer: whose resolution it shows. browse / load / scan are the image picker, image
        loader and folder scan (injectable for tests).
        """
        self.engine = engine
        self.mesh_renderer = mesh_renderer
        self.palettes = palettes  # colour themes (render.colormap.Palettes)
        self.controls = controls
        self.view = view
        self.camera = camera
        self.settings = settings
        self._owners = {"engine": engine, "controls": controls, "view": view}    # by ParamSpec.owner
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
        the value. The value is only written if the user moved it."""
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
            return
        if ctypes.c_float(new).value in (ctypes.c_float(low).value, ctypes.c_float(high).value):
            new = spec.low if new < (low + high) / 2 else spec.high     # an end means the end, not nearly
        elif spec.scale == "log":
            new = 10.0 ** new
        if spec.owner == "engine":
            self.engine.set_param(key, new)
        else:
            setattr(owner, spec.attribute, spec.clamp(new))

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
        engine, picture, request = self.engine, self.mesh_renderer.picture, self.controls.resolution
        grid = engine.grid
        gui.text("")
        gui.text("--- RESOLUTION ---")
        gui.text(f"Physics mesh {grid.width} x {grid.height}, cell {grid.cell_size:g} (x{engine.physics_multiplier})")
        gui.text(f"Render {picture.width} x {picture.height} (x{picture.cell})")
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
        """Renders the ImGui panel."""
        engine, controls, view = self.engine, self.controls, self.view
        gui.begin("Simulation Controls", 0.0, 0.0, self.ui_w, 1.0)

        # --- System Stats ---
        gui.text("--- SYSTEM STATS ---")
        gui.text(f"Solver: {engine.solver_type.upper()}")
        gui.text(f"Total Stars: {engine.live_count} / {engine.capacity()}")
        self._fps_controls(gui, fps_display)

        # The picture of N-body mode is made of dots, not of render cells
        if engine.solver.has_field:
            self._resolution_controls(gui)

        gui.text("")
        gui.text("--- ACTIVE POTENTIAL ---")
        gui.text(f"Selected: {engine.potential.label}")
        for potential in registry.POTENTIALS.values():
            if gui.button(f"Force: {potential.label}"):
                engine.set_potential(potential.key)

        # --- Gas Pressure ---
        if engine.solver.has_gas:
            gui.text("")
            gui.text("--- GAS PRESSURE ---")
            gui.text(f"Selected: {registry.GAS_MODELS[engine.pressure_model].label}")
            for model in registry.GAS_MODELS.values():
                if gui.button(f"Gas: {model.label}"):
                    engine.set_pressure_model(model.key)

        # --- Visual Theme Theme ---
        gui.text("")
        gui.text("--- VISUALS ---")
        gui.text(f"Theme: {self.palettes.names[view.palette]}")
        if gui.button("Next Color Theme"):
            view.palette = self.palettes.cycle(view.palette)
        self._zoom_controls(gui)

        # --- Advanced View Settings ---
        if engine.solver.has_field:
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
        self._param(gui, "gravity_range")

        if engine.solver.has_gas:
            self._param(gui, "sound_speed")
            if registry.GAS_MODELS[engine.pressure_model].uses_gamma:
                self._param(gui, "polytropic_gamma")
            used, wanted = engine.solver.sound_speed
            if engine.pressure.active and used < wanted:
                gui.text(f"Limited by the time step: {used:.0f} of {wanted:.0f} units/s")

        self._param(gui, "friction")

        # Force Softening
        # Softening length in world units: Plummer epsilon of N-body and of the sampled PM kernels (and the pressure
        # smoothing length)
        self._param(gui, "softening_length")

        self._param(gui, "time_scale_log")

        # --- Potential Coefficients ---
        gui.text("")
        gui.text("--- POTENTIAL COEFFICIENTS ---")
        for key in engine.potential.params:
            self._param(gui, key)
        if engine.potential.crowded and engine.crowding.value >= 2:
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
        # Potentials with orbits: multiple of the circular orbit speed (1 = equilibrium disk, negative = counter-rotating).
        # The others: of their thermal speed.
        self._param(gui, "spawn_velocity")
        self._param(gui, "spawn_density")
        if engine.potential.crowded:
            places = crystal_count(controls.radius / self.camera.zoom, engine.crystal_spacing)
            gui.text(f"A stamp is a crystal of about {places} (whatever the density)")

        if engine.potential.uses_charge:
            gui.text(f"Brush charge: {controls.brush_charge}")
            for charge in registry.CHARGES:
                if gui.button(f"Paint: {charge}"):
                    controls.brush_charge = charge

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
        if engine.solver.has_field:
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
