"""
The settings as something that can be undone, compared with config.json and set back: each has a key, a value and a name.
Part of the ui.session.Session.
"""
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

from particle_mesh.physics.history import Value
from particle_mesh.physics.registry import COMMON_PARAMS, GAS_MODELS
from particle_mesh.render import color_modes
from particle_mesh.ui.state import Controls
from particle_mesh.view_state import ViewState

if TYPE_CHECKING:
    from particle_mesh.ui.session import Session

# Steps of one setting that follow each other within this many seconds are one change: arrow keys, the next palette
ONE_CHANGE = 0.5

# What is no parameter of params.PARAMS, and what it is called
OTHERS = {"gas": "Gas pressure", "even_disks": "Even disks", "brush_charge": "Charge of the brush",
          "shape": "Shape of the brush", "paint": "Held brush", "throw": "Throw", "whirl": "Turn of the swirl",
          "grab": "Grab", "start_turning": "Start turning", "color_by": "Colour by", "palette": "Colours",
          "auto_exposure": "Automatic exposure", "fps_cap": "Frame rate cap",
          "ui_scale": "Size of the interface", "scene_count": "Particles of a scene", "camera": "View", "pins": "Pinned masses"}
# Those of them that belong to the scene: config.json knows nothing of them
_OF_THE_SCENE = "camera", "pins"
# Some parameters have a name that only says enough below the title of their section
_NAMES = {"uniform_gravity_mag": "Uniform field"}
# Those of them whose changes can be undone one by one, with all parameters but those of the brush: all of the inspector. If
# those of the brush were, undo after painting would first go through its sizes
_UNDONE = "gas", "color_by", "palette", "auto_exposure"


class Edits:
    """
    Reads and sets every setting by its key, and records its changes. Those of a slider that is held, or of keys that follow
    each other closely, are one change: it stays open until it is over (end_change, update) or something else is recorded.
    """

    def __init__(self, session: "Session"):
        self._session = session
        params = session.settings.params
        self.keys = (*params, *OTHERS)
        self.undone = frozenset({*(key for key, spec in params.items() if spec.owner != "controls"), *_UNDONE})
        self.changing: str | None = None        # the parameter whose slider is held
        self._open: tuple[str, Value] | None = None     # the setting whose change goes on, and what it was before
        self._until = math.inf                  # when it is over if nothing more comes

    # ------------------------------------------------------------------ values

    def read(self, key: str) -> Value:
        session = self._session
        if key in session.settings.params:
            return session.param(key)
        if key in _ATTRIBUTES:
            owner, attribute = _ATTRIBUTES[key]
            return getattr(getattr(session, owner), attribute)
        if key == "palette":
            return session.palettes.names[session.view.palette]
        return session.engine.pins.items if key == "pins" else session.camera.target()

    def apply(self, key: str, value: Value) -> None:
        """Set it, without a word and without a trace in the history."""
        session = self._session
        if key in session.settings.params:
            session.set_param(key, value)
        elif key == "gas":
            session.engine.set_pressure_model(value)
        elif key in _ATTRIBUTES:
            owner, attribute = _ATTRIBUTES[key]
            setattr(getattr(session, owner), attribute, value)
        elif key == "palette":
            session.view.palette = session.palettes.names.index(value)
        elif key == "pins":
            session.engine.pins.items = value
        else:
            session.sight.go_to(*value)

    def text(self, key: str, value: Value) -> str:
        """The value as the user reads it."""
        if key in self._session.settings.params:
            return self._session.settings.param(key).text(value)
        if key == "gas":
            return GAS_MODELS[value].label
        if key == "color_by":
            return color_modes.MODES[value].label if value in color_modes.MODES else "Automatic"
        if key == "pins":
            return f"{len(value) or 'no'} pin{'s' * (len(value) != 1)}"
        return ("on" if value else "off") if isinstance(value, bool) else str(value)

    def name(self, key: str) -> str:
        return OTHERS.get(key) or _NAMES.get(key) or self._session.settings.param(key).label

    # ------------------------------------------------------------------ changes

    def begin_change(self, key: str) -> None:
        """A hand has taken hold of it: what follows is one change, until end_change()."""
        if key in self.undone:
            self._go_on(key)
        else:
            self.end_change()
        self.changing, self._until = key, math.inf

    def end_change(self) -> None:
        """It has let go, or whatever else has begun needs the change to be over."""
        self.changing = None
        if self._open is not None:
            (key, before), self._open = self._open, None
            now = self.read(key)
            if now != before:
                self._session.history.record_change(self.name(key), {key: before}, {key: now})

    def change(self, key: str, value: Value) -> None:
        """Set it. If its slider is not held, more may follow soon: then all of it is one change."""
        if self.changing != key and key in self.undone:
            self._go_on(key)
            self._until = self._session.clock() + ONE_CHANGE
        self.apply(key, value)

    def _go_on(self, key):
        if self._open is None or self._open[0] != key:
            self._session.finish_change()           # another force that still waits was asked for before
            self.end_change()
            self._open = key, self.read(key)

    def update(self) -> None:
        """Call once per frame."""
        if self._open is not None and self._session.clock() > self._until:
            self.end_change()

    @property
    def pending(self) -> bool:
        """Whether there is a change that the history does not know yet."""
        return self._open is not None and self.read(self._open[0]) != self._open[1]

    @contextmanager
    def one(self, key: str, label: str) -> Iterator[None]:
        """What changes this setting meanwhile is a change of its own, whatever comes next."""
        self._session.finish_change()
        self.end_change()
        before = self.read(key)
        yield
        if self.read(key) != before:
            self._session.history.record_change(label, {key: before}, {key: self.read(key)})

    @contextmanager
    def together(self) -> Iterator[None]:
        """What changes meanwhile belongs to the edit of the particles that has just been recorded."""
        before = {key: self.read(key) for key in self.keys}
        yield
        after = {key: self.read(key) for key in self.keys}
        changed = [key for key in self.keys if before[key] != after[key]]
        self._session.history.amend({key: before[key] for key in changed}, {key: after[key] for key in changed})

    # ------------------------------------------------------------------ back to config.json

    def usual(self) -> Mapping[str, Value]:
        """What config.json says, for the solver in use."""
        session, settings = self._session, self._session.settings
        fresh = {"controls": Controls.from_settings(settings), "view": ViewState.from_settings(settings)}
        values: dict[str, Value] = {key: spec.default for key, spec in settings.params.items()}
        for key, (owner, attribute) in _ATTRIBUTES.items():
            values[key] = getattr(fresh[owner], attribute) if owner in fresh else {"gas": "none", "even_disks": False}[key]
        return values | {"palette": session.palettes.names[fresh["view"].palette]}

    def _different(self, keys):
        usual = self.usual()
        return {key: usual[key] for key in keys if self.read(key) != usual[key]}

    def differs(self, section: str) -> bool:
        """Whether a setting of this section of the inspector (SECTIONS) is not what config.json says."""
        return bool(self._different(SECTIONS[section](self._session)))

    def reset(self) -> bool:
        """All settings back to what config.json says, as one change. Not the force, the scene or the view. Returns whether
        there was anything to do."""
        self._session.finish_change()
        self.end_change()
        usual = self._different(key for key in self.keys if key not in _OF_THE_SCENE)
        if not usual:
            return False
        before = {key: self.read(key) for key in usual}
        for key, value in usual.items():
            self.apply(key, value)
        self._session.history.record_change("all settings", before, usual)
        return True


# Where the session keeps what is no parameter
_ATTRIBUTES: Mapping[str, tuple[str, str]] = {
    "gas": ("engine", "pressure_model"), "even_disks": ("engine", "uniform_spawn"), "brush_charge": ("controls", "brush_charge"),
    **{key: ("controls", key) for key in ("shape", "paint", "throw", "whirl", "grab", "start_turning")},
    "color_by": ("view", "color_by"), "auto_exposure": ("view", "auto_exposure"), "fps_cap": ("controls", "fps_cap"),
    "ui_scale": ("controls", "ui_scale"), "scene_count": ("controls", "scene_count")}

# The settings in each section of the inspector
SECTIONS: Mapping[str, Callable[["Session"], Iterable[str]]] = {
    "force": lambda session: (*session.engine.potential.params, *COMMON_PARAMS),
    "gas": lambda session: ("gas", "sound_speed", "polytropic_gamma"),
    "field": lambda session: ("uniform_gravity_mag", "uniform_gravity_angle"),
    "look": lambda session: ("color_by", "palette", "exposure", "contrast", "auto_exposure"),
}
