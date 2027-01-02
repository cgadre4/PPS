"""
The parameters (params.PARAMS) and the commands (ui.commands) as the widgets of the UI kit want them. Neither holds a value:
they ask the session every time.
"""
import dataclasses
from collections.abc import Callable, Mapping
from types import MappingProxyType

from particle_mesh.params import ParamSpec
from particle_mesh.physics.emitters import SHAPES
from particle_mesh.physics.registry import POTENTIALS
from particle_mesh.physics.scene_table import SCENES
from particle_mesh.ui import brush, commands, keymap
from particle_mesh.ui.session import Session
from particle_mesh.ui.tools import TOOLS


def _heat(session):
    """Where nothing turns, the particles of the brush start with random speeds, for which only the size matters."""
    if session.engine.potential.orbits:
        return None
    spec = session.settings.param("spawn_velocity")
    return dataclasses.replace(spec, label="Heat", low=0.0, high=max(abs(spec.low), abs(spec.high)), default=abs(spec.default),
                               unit="", help="How fast painted particles move, each in a direction of its own. At 0 they rest")


# What a parameter is called, and what its range is, where that depends on the simulation. None: as in the table. If the
# range begins at 0, the sign of the stored number says nothing, and only its size is shown
VARIANTS: Mapping[str, Callable[[Session], ParamSpec | None]] = MappingProxyType({"spawn_velocity": _heat})


def _crystal(session):
    potential = session.engine.potential
    if potential.near:
        return "The spacing of the springs says how dense a blob is"
    return f"{potential.label} particles are laid as a crystal, spaced by the atom size" if potential.lattice else ""


def _no_spray(session):
    """The rate is that of a held brush, and of a nozzle."""
    if session.engine.potential.near:
        return "A held brush adds to the blob at once, wherever it goes"
    controls = session.controls
    once = "Only for a stream" if controls.tool == "throw" and controls.throw == "once" else (
        "Only for a brush that sprays" if controls.tool == "paint" and controls.paint == "stamp" else "")
    return _crystal(session) or once


def _no_turn(session):
    if session.engine.potential.near:
        return "Blobs are laid at rest"
    shape = brush.shape(session)
    return f"A {shape.label.lower()} does not turn" if session.engine.potential.orbits and not shape.turns else ""


def _fixed_spacing(session):
    """It would tear the springs apart that are there, or press them together."""
    engine = session.engine
    return "Clear the world to change the spacing" if engine.potential.near and engine.live_count else ""


def _without_particles(session):
    return "Only for the picture of the particles" if session.view.show_potential else ""


# Why a parameter does nothing at present. "": it does something. Its slider is grey then and says so
IDLE: Mapping[str, Callable[[Session], str]] = MappingProxyType({
    "exposure": _without_particles, "contrast": _without_particles, "dot_size": _without_particles,
    "spawn_density": _crystal, "spawn_rate": _no_spray, "spawn_velocity": _no_turn, "spacing": _fixed_spacing,
    "sound_speed": lambda session: "Only with gas pressure" if session.engine.pressure_model == "none" else "",
})


# Which of them are not even shown, because they belong to a choice that has not been made
HIDDEN: Mapping[str, Callable[[Session], bool]] = MappingProxyType({
    "brush_angle": lambda session: brush.shape(session).half_width == 0.0,
    "spawn_velocity": brush.has_nozzle,         # what it pours flies straight on
    "tool_strength": lambda session: session.controls.tool == "drag" and session.controls.grab == "hold"})


class ParamValue:
    """A kit.model.Value: one row of params.PARAMS."""

    def __init__(self, session: Session, key: str):
        self.key = key
        self._session = session
        self._variant = VARIANTS.get(key, lambda session: None)
        self._idle = IDLE.get(key, lambda session: "")

    @property
    def spec(self) -> ParamSpec:
        return self._variant(self._session) or self._session.settings.param(self.key)

    @property
    def label(self) -> str:
        return self.spec.label

    @property
    def idle(self) -> str:
        """Why it does nothing now. "": it does something."""
        return self._idle(self._session)

    @property
    def help(self) -> str:
        """What it does. If that is nothing now, first why."""
        idle = self.idle
        return f"{idle}. {self.spec.help}" if idle else self.spec.help

    def enabled(self) -> bool:
        return not self.idle

    @property
    def default(self) -> float:
        return self.spec.default

    @property
    def zero(self) -> float | None:
        return self.spec.zero

    def get(self) -> float:
        value = self._session.param(self.key)
        return abs(value) if self.spec.low == 0.0 else value

    def set(self, value: float) -> None:
        self._session.edits.change(self.key, self.spec.clamp(value))

    def grabbed(self) -> None:
        self._session.edits.begin_change(self.key)

    def released(self) -> None:
        self._session.edits.end_change()

    def to_unit(self, value: float) -> float:
        return self.spec.to_unit(value)

    def from_unit(self, t: float) -> float:
        return self.spec.from_unit(t)

    def text(self, value: float) -> str:
        return self.spec.text(value)

    def parse(self, text: str) -> float | None:
        return self.spec.parse(text)


# The icons of commands (ui.kit.icons). Those that are not here have none. The rows of other tables bring their own
ICONS: Mapping[str, str] = MappingProxyType({
    "play_pause": "pause", "single_step": "step", "undo": "undo", "redo": "redo", "clear": "trash", "restart": "restart",
    "start.keep": "pin",
    "view_density": "density", "view_potential": "potential", "arrows": "arrows", "color_by_next": "eye",
    "palette_previous": "palette", "palette_next": "palette", "fit": "fit", "zoom_in": "plus", "zoom_out": "minus",
    "save": "save", "save_as": "save", "open": "open", "picture.scene": "camera", "picture.window": "camera",
    "image.browse": "image", "toggle_panel": "panel", "toggle_settings": "panel", "help": "help", "cancel": "close",
    "quit": "quit",
    "scene.gallery": "galaxies", "scene.surprise": "dice", "scene.again": "restart",
    **{f"potential.{key}": potential.icon for key, potential in POTENTIALS.items()},
    **{f"tool.{key}": tool.icon for key, tool in TOOLS.items()},
    **{f"shape.{key}": shape.icon for key, shape in SHAPES.items()},
    **{f"scene.{key}": scene.icon for key, scene in SCENES.items()},
})


# The icon and the name of a switch whose button shows what the next press does, while it is on
WHILE_ACTIVE: Mapping[str, tuple[str, str]] = MappingProxyType({
    "play_pause": ("play", "Resume"), "toggle_panel": ("panel", "Hide the panels"),
    "toggle_settings": ("panel", "Hide the settings")})


class CommandAction:
    """A kit.model.Action: one row of commands.COMMANDS."""

    def __init__(self, session: Session, id: str, short: bool = False, label: Callable[[], str] | None = None,
                 icon: Callable[[], str] | None = None):
        """short: it stands among others of its kind, and is called what tells it from them. label, icon: what its button says
        and shows now, instead of what the command is called."""
        self.id = id
        self._session = session
        self._command = commands.COMMANDS[id]
        self._look = ICONS.get(id), self._command.short if short and self._command.short else self._command.label
        self._label, self._icon = label, icon

    def _now(self):
        return WHILE_ACTIVE[self.id] if self.id in WHILE_ACTIVE and CommandAction.active(self) else self._look

    @property
    def icon(self) -> str | None:
        return self._icon() if self._icon else self._now()[0]

    @property
    def label(self) -> str:
        return self._label() if self._label else self._now()[1]

    @property
    def help(self) -> str:
        """What it does. If it cannot be run now, first why not."""
        if self.enabled():
            return self._command.help
        reason = self._command.why_not(self._session)
        return reason if self._command.says_it_all else f"{reason}. {self._command.help}"

    @property
    def is_choice(self) -> bool:
        """Whether it can be on or off."""
        return self._command.active is not None

    @property
    def shortcut(self) -> str:
        return keymap.shortcut(self.id)

    def run(self) -> None:
        commands.run(self._session, self.id)

    def enabled(self) -> bool:
        return self._command.enabled(self._session)

    def active(self) -> bool:
        return self._command.active is not None and self._command.active(self._session)


class MenuAction(CommandAction):
    """The same as a row of a menu. One that says what it does next has no tick, which would say the opposite."""

    def active(self) -> bool:
        return self.id not in WHILE_ACTIVE and super().active()
