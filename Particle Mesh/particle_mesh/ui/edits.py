"""
The settings as something that can be undone, compared with config.json and set back: each has a key, a value and a name.
Part of the ui.session.Session.
"""
import itertools
import math
from collections.abc import Callable, Iterable, Iterator, Mapping
from contextlib import contextmanager
from typing import TYPE_CHECKING

from particle_mesh.number_text import is_number
from particle_mesh.physics.history import Value
from particle_mesh.physics.registry import GAS_MODELS, LATTICES
from particle_mesh.physics.scene_table import COUNTS, SCENES, SceneChoice
from particle_mesh.render import color_modes
from particle_mesh.settings import UI_SCALES
from particle_mesh.ui.state import Controls
from particle_mesh.view_state import ViewState

if TYPE_CHECKING:
    from particle_mesh.ui.session import Session

# Steps of one setting that follow each other within this many seconds are one change: arrow keys, the next palette
ONE_CHANGE = 0.5

# What is no parameter of params.PARAMS, and what it is called
OTHERS = {"gas": "Gas pressure", "even_disks": "Uniform disks", "brush_charge": "Charge of the brush",
          "shape": "Shape of the brush", "paint": "Held brush", "throw": "Throw", "whirl": "Turn of the swirl",
          "grab": "Grab", "let_go": "After release", "start_turning": "Start turning", "color_by": "Colour by",
          "palette": "Colours", "auto_exposure": "Automatic exposure", "fps_cap": "Frame rate cap",
          "ui_scale": "Interface size", "scene_count": "Particles of a scene", "camera": "View", "pins": "Pinned masses",
          "walls": "Reflecting walls", "lattice": "Lattice",
          "file": "File"}
# Those of them that belong to the scene: config.json knows nothing of them
_OF_THE_SCENE = "camera", "pins", "file"
# Some parameters have a name that only says enough below the title of their section
_NAMES = {"uniform_gravity_mag": "Uniform field"}
# Those of them whose changes can be undone one by one, with all parameters but those of the brush: all of the inspector. If
# those of the brush were, undo after painting would first go through its sizes
_UNDONE = "gas", "walls", "color_by", "palette", "auto_exposure"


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
        if key == "file":
            return session.store.file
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
        elif key == "file":
            session.store.file = value
        else:
            session.sight.go_to(*value)

    def text(self, key: str, value: Value) -> str:
        """The value as the user reads it."""
        if key in self._session.settings.params:
            return self._session.settings.param(key).text(value)
        if key == "gas":
            return GAS_MODELS[value].label
        if key == "lattice":
            return LATTICES[value].label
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

    # ------------------------------------------------------------------ files

    def view(self) -> dict[str, float | str | bool]:
        """How the scene is shown, and which one it was: what belongs in its file besides the particles and their force."""
        x, y, zoom = self._session.camera.target()
        scene, engine, view = self._session.engine.scene, self._session.engine, self._session.view
        return {**{key: self.read(key) for key in _SHOWN}, "x": x - engine.universe_w / 2.0, "y": y - engine.universe_h / 2.0,
                "zoom": zoom, **{key: getattr(view, key) for key in _LOOKS}, "scene": scene.key, "scene_count": scene.count,
                "scene_seed": scene.seed}

    def apply_view(self, view: Mapping[str, object]) -> list[str]:
        """Set what is in there and makes sense. It may come from anywhere. The rest stays as it is: returns what it is called.
        What is missing or unknown is no mistake."""
        session, engine, wrong = self._session, self._session.engine, []
        for key in _SHOWN:
            if key in view and not self.apply_if_valid(key, view[key]):
                wrong.append(self.name(key))
        for key in _LOOKS:
            if isinstance(view.get(key, False), bool):
                setattr(session.view, key, view.get(key, False) and engine.shows_field)
            else:
                wrong.append("What the picture shows")
        place = [view.get(key) for key in ("x", "y", "zoom")]
        if place != [None] * 3:
            if all(map(is_number, place)) and place[2] > 0.0 and abs(place[0]) <= engine.universe_w / 2.0 \
                    and abs(place[1]) <= engine.universe_h / 2.0:
                session.sight.go_to(place[0] + engine.universe_w / 2.0, place[1] + engine.universe_h / 2.0, place[2])
            else:
                wrong.append(self.name("camera"))
        key, count, seed = (view.get(name) for name in ("scene", "scene_count", "scene_seed"))
        if isinstance(key, str) and key in SCENES and all(type(n) is int and 0 <= n < 2 ** 31 for n in (count, seed)):
            engine.scene = SceneChoice(key, min(max(count, 1), engine.capacity()), seed)
        return wrong

    def apply_if_valid(self, key: str, value: object) -> bool:
        """Set a setting to what a file says, clamped to its range. False: it makes no sense there, and nothing has changed."""
        if key in self._session.settings.params:
            valid = is_number(value)
        else:
            valid = key in _VALID and _VALID[key](self._session, value)
        if valid:
            self.apply(key, value)
        return valid

    # ------------------------------------------------------------------ back to config.json

    def usual(self) -> Mapping[str, Value]:
        """What config.json says, for the solver in use."""
        session, settings = self._session, self._session.settings
        fresh = {"controls": Controls.from_settings(settings), "view": ViewState.from_settings(settings)}
        values: dict[str, Value] = {key: spec.default for key, spec in settings.params.items()}
        of_the_engine = {"gas": "none", "lattice": "hexagonal"}         # and no walls, no even disks
        for key, (owner, attribute) in _ATTRIBUTES.items():
            values[key] = getattr(fresh[owner], attribute) if owner in fresh else of_the_engine.get(key, False)
        return values | {"palette": session.palettes.names[fresh["view"].palette]}

    def _different(self, keys):
        """Not the spacing of springs that are there: it would tear them apart, or press them together."""
        usual, engine = self.usual(), self._session.engine
        fixed = "spacing" if engine.potential.near and engine.live_count else None
        return {key: usual[key] for key in keys if key != fixed and self.read(key) != usual[key]}

    def differs(self, section: str) -> bool:
        """Whether a setting of this section of the inspector (SECTIONS) is not what config.json says."""
        return bool(self._different(SECTIONS[section](self._session)))

    def usual_texts(self, section: str) -> str:
        """What reset(section) would change, and to what: for the user to read."""
        usual = self._different(SECTIONS[section](self._session))
        return ", ".join(f"{self.name(key)} {self.text(key, value)}" for key, value in usual.items())

    def reset(self, section: str | None = None, label: str = "all settings") -> bool:
        """All settings back to what config.json says, or those of a section, as one change called `label`. Not the force, the
        scene or the view. Returns whether there was anything to do."""
        self._session.finish_change()
        self.end_change()
        usual = self._different([key for key in self.keys if key not in _OF_THE_SCENE] if section is None else
                                SECTIONS[section](self._session))
        if not usual:
            return False
        before = {key: self.read(key) for key in usual}
        for key, value in usual.items():
            self.apply(key, value)
        self._session.history.record_change(label, before, usual)
        return True


# Where the session keeps what is no parameter
_ATTRIBUTES: Mapping[str, tuple[str, str]] = {
    "gas": ("engine", "pressure_model"), "even_disks": ("engine", "uniform_spawn"), "walls": ("engine", "walls"),
    "lattice": ("engine", "lattice"),
    "brush_charge": ("controls", "brush_charge"),
    **{key: ("controls", key) for key in ("shape", "paint", "throw", "whirl", "grab", "let_go", "start_turning")},
    "color_by": ("view", "color_by"), "auto_exposure": ("view", "auto_exposure"), "fps_cap": ("controls", "fps_cap"),
    "ui_scale": ("controls", "ui_scale"), "scene_count": ("controls", "scene_count")}

# What the file of a scene keeps of the settings, by key, and of the view_state.ViewState
_SHOWN = "time_scale", "exposure", "contrast", "dot_size", "auto_exposure", "color_by", "palette"
_LOOKS = "show_potential", "show_field"


# Whether a value from a file makes sense for a setting that is no parameter
_VALID: Mapping[str, Callable[["Session", object], bool]] = {
    "color_by": lambda session, value: isinstance(value, str) and (value == color_modes.AUTO or value in color_modes.MODES),
    "palette": lambda session, value: isinstance(value, str) and value in session.palettes.names,
    "auto_exposure": lambda session, value: isinstance(value, bool),
    "fps_cap": lambda session, value: is_number(value) and value in session.fps_caps,
    "grab": lambda session, value: value in ("hold", "drag", "calm"),
    "let_go": lambda session, value: value in ("on", "rest", "fly"),
    "ui_scale": lambda session, value: is_number(value) and UI_SCALES[0] <= value <= UI_SCALES[1],
    "scene_count": lambda session, value: type(value) is int and value in {0, *itertools.chain(*COUNTS.values())}}

# The settings in each section of the inspector
SECTIONS: Mapping[str, Callable[["Session"], Iterable[str]]] = {
    "force": lambda session: session.engine.potential.all_params + ("lattice",) * session.engine.potential.near,
    "gas": lambda session: ("gas", "sound_speed", "polytropic_gamma"),
    "field": lambda session: ("uniform_gravity_mag", "uniform_gravity_angle"),
    "boundary": lambda session: ("walls", "box_size", "wall_bounce"),
    "look": lambda session: ("color_by", "palette", "exposure", "contrast", "dot_size", "auto_exposure"),
}
