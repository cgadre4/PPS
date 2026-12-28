"""
The ImGui control panel. It holds no logic: every widget reads the session (ui.session) and the tables, and either sets a
parameter (params.PARAMS) or runs a command (ui.commands).
"""
import ctypes
import math
import re
from collections.abc import Iterable
from typing import Protocol

import taichi as ti

from particle_mesh.geometry import RENDER_MULTIPLIERS
from particle_mesh.physics import registry
from particle_mesh.physics.spawner import crystal_count
from particle_mesh.render import color_modes
from particle_mesh.render.palettes import PALETTES
from particle_mesh.ui import commands, keymap
from particle_mesh.ui.session import Session

# ---------------------------------------------------------------------- widgets

ROUNDED = 0.00051       # what ImGui's rounding to "%.3f" can take away, and a little for float32


def slider(gui: ti.ui.Gui, label: str, value: float, low: float, high: float) -> float:
    """The slider's new value, or `value` itself if the user did not move it. ImGui works in float32, so an untouched
    slider hands back a rounded value, which must not find its way into the simulation."""
    new = gui.slider_float(label, value, low, high)
    return value if ctypes.c_float(new).value == ctypes.c_float(value).value else new


def log_slider(gui: ti.ui.Gui, label: str, value: float, low: float, high: float, base: int = 10) -> float:
    """The same along the logarithm of the value to `base` (10 or 2). ImGui knows the exponent only. It rounds it to the
    three decimals that it shows, so whatever is that close to an end means the end; and it takes any number that is
    typed, however large."""
    log = math.log10 if base == 10 else math.log2
    shown, first, last = log(value), log(low), log(high)
    new = slider(gui, label, shown, first, last)
    if new == shown:
        return value
    if new <= first + ROUNDED:
        return low
    if new >= last - ROUNDED:
        return high
    return float(base) ** new


def param_slider(gui: ti.ui.Gui, session: Session, key: str) -> None:
    """The slider of a parameter (params.PARAMS), labelled "<label>###<key>": ImGui identifies it by what follows ###, so
    the label may change. On a logarithmic scale the label contains the value, because ImGui shows only its exponent.
    The value is only written if the user moved it."""
    spec, value = session.settings.param(key), session.param(key)
    if spec.scale == "log":
        new = log_slider(gui, f"{spec.label}: {spec.text(value)}###{key}", value, spec.low, spec.high)
    else:
        new = slider(gui, f"{spec.label}###{key}", value, spec.low, spec.high)
    if new != value:
        # A float32 that stands for an end means the end, not nearly
        ends = {ctypes.c_float(end).value: end for end in (spec.low, spec.high)}
        session.set_param(key, ends.get(ctypes.c_float(new).value, spec.clamp(new)))


def button(gui: ti.ui.Gui, session: Session, command_id: str) -> None:
    """A button that runs a command."""
    if gui.button(commands.COMMANDS[command_id].label):
        commands.run(session, command_id)


def choice(gui: ti.ui.Gui, session: Session, command_ids: Iterable[str]) -> None:
    """A row for each of these commands that can be run now. The active ones are ticked: ImGui has no buttons here that
    can look pressed."""
    for command_id in command_ids:
        command = commands.COMMANDS[command_id]
        if command.enabled(session):
            active = command.active(session)
            if gui.checkbox(command.label, active) != active:
                commands.run(session, command_id)


# ---------------------------------------------------------------------- sections

class Section(Protocol):
    """A part of the panel, without any state of its own."""
    title: str

    def visible(self, session: Session) -> bool:
        """Whether there is anything to see and set."""
        return True

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        """Its widgets, and what the user does with them."""


class Run(Section):
    title = "RUN"

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        engine, controls, target = session.engine, session.controls, session.settings.fps_target
        gui.text(f"Solver: {engine.solver_type.upper()}")
        gui.text(f"Particles: {engine.live_count:,} of {engine.capacity():,}")
        choice(gui, session, ["play_pause"])
        for command in ("single_step", "slower", "faster"):
            button(gui, session, command)
        param_slider(gui, session, "time_scale")
        gui.text(f"Time: {engine.sim_time:.2f} s, {session.speed:.2g}x real time")
        for command in ("undo", "redo", "clear", "restart", "quit"):
            button(gui, session, command)
        gui.text(f"FPS: {session.fps:.1f} ({f'at most {controls.fps_cap:g}' if controls.fps_cap else 'no cap'})")
        for cap in session.fps_caps:
            active = controls.fps_cap == cap
            if gui.checkbox(f"FPS cap: {cap:g}" if cap else "FPS cap: off", active) != active:
                controls.fps_cap = cap
        gui.text(f"Every frame is 1/{target:g} s: time runs faster above {target:g} FPS")


class Keys(Section):
    title = "KEYS"

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        choice(gui, session, ["help"])
        if session.controls.help_open:
            for keys, what in keymap.help_lines():
                gui.text(f"{keys}: {what}")


class View(Section):
    title = "VIEW"

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        camera = session.camera
        choice(gui, session, ["view_density", "view_potential", "arrows"])
        choice(gui, session, [f"color.{key}" for key in (color_modes.AUTO, *color_modes.MODES)])
        gui.text(session.legend.text if session.legend else "")
        choice(gui, session, [f"palette.{palette.name.lower()}" for palette in PALETTES])
        choice(gui, session, ["auto_exposure"])
        param_slider(gui, session, "exposure")
        param_slider(gui, session, "contrast")
        gui.text(f"Zoom: {camera.zoom:.2f}x")
        zoom = log_slider(gui, "Zoom (log2)", camera.zoom, camera.min_zoom, camera.max_zoom, base=2)
        if zoom != camera.zoom:
            session.zoom_by(zoom / camera.zoom)
        for command in ("fit", "zoom_in", "zoom_out", "reset_view"):
            button(gui, session, command)


class Force(Section):
    title = "FORCE"

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        engine = session.engine
        choice(gui, session, [f"potential.{key}" for key in registry.POTENTIALS])
        for key in (*engine.potential.params, "gravity_range", "softening_length", "friction"):
            param_slider(gui, session, key)
        if engine.potential.crowded and engine.crowding.value >= 2:
            gui.text(f"Dense scene: force divided by {engine.crowding.value}")


class Gas(Section):
    title = "GAS"

    def visible(self, session: Session) -> bool:
        return session.engine.solver.has_gas

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        engine = session.engine
        choice(gui, session, [f"gas.{key}" for key in registry.GAS_MODELS])
        param_slider(gui, session, "sound_speed")
        if registry.GAS_MODELS[engine.pressure_model].uses_gamma:
            param_slider(gui, session, "polytropic_gamma")
        used, wanted = engine.solver.sound_speed
        if engine.pressure.active and used < wanted:
            gui.text(f"Limited by the time step: {used:.0f} of {wanted:.0f} units/s")


class UniformField(Section):
    title = "UNIFORM FIELD"

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        param_slider(gui, session, "uniform_gravity_mag")
        param_slider(gui, session, "uniform_gravity_angle")


class Brush(Section):
    title = "BRUSH"

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        engine = session.engine
        for key in ("brush_radius", "spawn_velocity", "spawn_density", "spawn_rate"):
            param_slider(gui, session, key)
        if engine.potential.crowded:
            places = crystal_count(session.controls.radius / session.camera.zoom, engine.crystal_spacing)
            gui.text(f"A stamp is a crystal of about {places} (whatever the density)")
        choice(gui, session, ["charge.plus", "charge.minus", "charge.mixed", "spawn_mode"])


class Image(Section):
    title = "IMAGE"

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        images = session.images
        if gui.button("Browse Image (Explorer)..."):
            images.browse()
        if gui.button("Rescan Images"):
            images.rescan()
        for path, name in images.offered:
            if gui.button(f"Spawn {name}"):
                session.spawn_image(path)


class Resolution(Section):
    """The choices only ask. The app grants it after the next frame, which says so here (ui.state.ResolutionRequest)."""
    title = "RESOLUTION"

    def draw(self, gui: ti.ui.Gui, session: Session) -> None:
        engine, picture = session.engine, session.renderer.picture
        meshed, grid = engine.solver.has_field, engine.grid
        if meshed:
            gui.text(f"Physics mesh {grid.width} x {grid.height}, cell {grid.cell_size:g} (x{engine.physics_multiplier})")
        gui.text(f"Render {picture.width} x {picture.height} (x{picture.cell})")
        gui.text("Preparing the mesh..." if session.controls.resolution.pending else "")      # always a line: nothing jumps
        if meshed:
            choice(gui, session, [f"physics.x{multiplier}" for multiplier in engine.base_grid.multipliers()])
        choice(gui, session, [f"render.x{multiplier}" for multiplier in RENDER_MULTIPLIERS])


SECTIONS: tuple[Section, ...] = (Run(), Keys(), View(), Force(), Gas(), UniformField(), Brush(), Image(), Resolution())


# ---------------------------------------------------------------------- the panel

WINDOW = "Simulation Controls"


def forget_windows(path: str = "imgui.ini") -> None:
    """Remove the panel from the file in which ImGui remembers its windows between runs. Otherwise the panel could start
    folded up, and every name that it has ever had (gestures.PanelGuard) would stay in there."""
    try:
        with open(path, encoding="utf-8") as file:
            text = file.read()
        kept = re.sub(rf"^\[Window\]\[{WINDOW}[^\n]*(?:\n(?!\[)[^\n]*)*\n?", "", text, flags=re.MULTILINE)
        if kept != text:
            with open(path, "w", encoding="utf-8") as file:
                file.write(kept)
    except (OSError, UnicodeDecodeError):
        pass            # there is none yet, or it cannot be changed: ImGui can do without


class Panel:
    def __init__(self, sections: tuple[Section, ...] = SECTIONS):
        self.sections = sections

    def render(self, gui: ti.ui.Gui, session: Session, number: int = 0) -> None:
        """Draw it for this frame, and do what the user asks for with it. number: another one gives a new window at the
        usual place (gestures.PanelGuard)."""
        gui.begin(f"{WINDOW}##{number}", 0.0, 0.0, session.settings.ui_width, 1.0)
        notice = session.notices.current
        gui.text(notice.text if notice is not None else "")     # always a line: nothing jumps
        for section in self.sections:
            if section.visible(session):
                gui.text("")
                gui.text(f"--- {section.title} ---")
                section.draw(gui, session)
        gui.end()
