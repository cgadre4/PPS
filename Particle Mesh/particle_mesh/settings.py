"""
The configuration: config.json (next to main.py, so the working directory doesn't matter) as one checked, read-only object.

load_settings() returns a Settings. Every key of the file is declared once, as a field of that class, with its fallback
(the shipped value) and what it may hold. Anything wrong raises one ConfigError that lists every problem.

Per-machine profiles: config.json's top-level "profiles" maps a profile name to section overrides, merged key by key
over the base sections. The profile is $PPS_PROFILE when set ("base" = no overrides), else the installed torch
build's ("cuda", "xpu" or "cpu"), which setup_env.py chose for this machine's GPU.
"""
import difflib
import functools
import importlib.metadata
import json
import math
import os
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass, field, fields, replace
from types import MappingProxyType
from typing import Any, NamedTuple

from particle_mesh import monitor
from particle_mesh.geometry import PHYSICS_MULTIPLIERS, RENDER_MULTIPLIERS, GridSpec, ViewSpec
from particle_mesh.params import PARAMS, ParamSpec

# config.json lives next to main.py, one level above this package
CONFIG_PATH = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'config.json')
PROFILE_ENV = "PPS_PROFILE"
SOLVERS = "pm", "nbody"
SCENE_KEYS = ("two_disks", "rectangle", "spiral", "collapse", "ring", "star_cloud", "charges", "plasma", "crystal", "melt",
              "springs", "rain")
MESH_SCENES = "rain",           # those of physics.scene_table.SCENES that need the mesh. SCENE_KEYS: all of them


class SettingsError(ValueError):
    """Values that a Settings cannot have. problems: (the fields it is about, what is wrong), all of them."""

    def __init__(self, problems: Iterable[tuple[tuple[str, ...], str]]):
        self.problems = list(problems)
        super().__init__("; ".join(f"{names[0]}: {problem}" for names, problem in self.problems))


class ConfigError(ValueError):
    """The configuration asks for something that cannot be. The message lists every problem."""

    def __init__(self, problems: Iterable[str]):
        self.problems = list(problems)
        count = len(self.problems)
        super().__init__(f"config.json has {count} problem{'s' if count > 1 else ''}:" +
                         "".join(f"\n  {problem}" for problem in self.problems))


UI_SCALES = 0.75, 2.0           # the smallest and the largest size of the user interface


# ---------------------------------------------------------------------- the machine's profile

def profile_for_torch_version(version: str) -> str | None:
    """Profile name from a torch wheel's local version tag (2.14.1+cu130 -> "cuda"); None for an untagged build."""
    tag = version.partition("+")[2].lower()
    if tag.startswith("cu"):
        return "cuda"
    if tag.startswith("xpu"):
        return "xpu"
    if tag == "cpu":
        return "cpu"
    return None


def torch_build_profile() -> str | None:
    """The installed torch build's profile, read from package metadata so torch itself isn't imported."""
    try:
        return profile_for_torch_version(importlib.metadata.version("torch"))
    except importlib.metadata.PackageNotFoundError:
        return None


def apply_profile(config: dict, environ: Mapping[str, str] = os.environ) -> tuple[str, dict]:
    """(profile name, merged config). An explicit $PPS_PROFILE must exist in config["profiles"] (or be "base"); a
    detected profile without an entry falls back to the base config."""
    profiles = config.get("profiles", {})
    explicit = environ.get(PROFILE_ENV, "").strip()
    if explicit and explicit != "base" and explicit not in profiles:
        raise ConfigError([f"{PROFILE_ENV}={explicit!r} is not among the profiles: {', '.join(profiles) or 'none'}"])
    name = explicit or torch_build_profile()
    if name not in profiles:
        name = "base"
    return name, _merged(config, profiles.get(name, {}))


def _merged(config, overrides):
    """The sections of a config dict with a profile's over them, key by key; those that are no objects are left out."""
    merged = {section: values for section, values in config.items() if section != "profiles" and isinstance(values, dict)}
    for section, values in overrides.items():
        if isinstance(values, dict):
            merged[section] = {**merged.get(section, {}), **values}
    return merged


# ---------------------------------------------------------------------- checking values

def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class Option(NamedTuple):
    """Where in config.json a Settings field comes from, and what it may be."""
    section: str
    key: str
    kind: type              # bool, int or float: that of the default. Not looked at if there are choices
    choices: tuple | None = None
    low: float | None = None        # inclusive, like high
    high: float | None = None
    cast: Callable | None = None    # applied to the value first
    optional: bool = False          # null is a value, too
    words: tuple[str, ...] = ()     # values beside the numbers

    def parse(self, value: object) -> object:
        """The value as the field stores it, or a ValueError whose message continues "<key>: "."""
        if value is None and self.optional:
            return None
        if self.cast is not None:
            value = self.cast(value)
        if value in self.words:
            return value
        if self.choices is not None:
            if any(type(value) is type(c) and value == c for c in self.choices):    # 1 == True, but 1 is no choice
                return value
            raise ValueError(f"must be one of {', '.join(map(json.dumps, self.choices))}, not {json.dumps(value)}")
        if self.kind is bool:
            if isinstance(value, bool):
                return value
            raise ValueError(f"must be true or false, not {json.dumps(value)}")
        if not _is_number(value):
            others = [*map(json.dumps, self.words), *["null"] * self.optional]
            raise ValueError(f"must be {' or '.join(['a number', *others])}, not {json.dumps(value)}")
        if self.kind is int and value != int(value):
            raise ValueError(f"must be a whole number, not {json.dumps(value)}")
        if self.low is not None and value < self.low:
            raise ValueError(f"must be at least {self.low}, not {json.dumps(value)}")
        if self.high is not None and value > self.high:
            raise ValueError(f"must be at most {self.high}, not {json.dumps(value)}")
        return self.kind(value)


def option(default: object, section: str, key: str, *, choices: tuple | None = None, low: float | None = None,
           high: float | None = None, cast: Callable | None = None, optional: type | None = None,
           words: tuple[str, ...] = ()) -> Any:
    """A Settings field that config.json's section.key sets. optional: the type of a value whose default is None. words:
    what it can be instead of a number."""
    kind = optional or (float if isinstance(default, str) and words else type(default))
    return field(default=default, metadata={"option": Option(section, key, kind, choices, low, high, cast,
                                                             optional is not None, words)})


def _lower(value):
    return value.lower() if isinstance(value, str) else value


def _of_monitor(side):
    """A cast: "auto" is as wide (0) or as high (1) as the main monitor, or as the base profile says if that is not known."""
    def cast(value):
        if _lower(value) != "auto":
            return value
        return (monitor.main_monitor() or (Settings.width, Settings.height))[side]
    return cast


def _whole(value):
    """2.0 -> 2: choices are compared by type as well."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


# Shipped (min, max, default) for every slider, used when config.json lacks one
_SLIDER_DEFAULTS = {spec.key: (spec.low, spec.high, spec.default) for spec in PARAMS.values()}
# Those with a logarithmic scale, and lengths that something is divided by
_POSITIVE_SLIDERS = {spec.key for spec in PARAMS.values() if spec.scale == "log"} | {"softening_length", "sigma"}


# What the few particles of N-body start with instead: with the forces of a million they would hardly move
_NBODY_DEFAULTS = {"gravity": 64.0, "coulomb": 50.0}


def _parse_start_value(value):
    if not _is_number(value):
        raise ValueError(f"must be a number, not {json.dumps(value)}")
    return value


def _parse_slider(name, value):
    """(min, max, default), or a ValueError like Option.parse."""
    if not (isinstance(value, (list, tuple)) and len(value) == 3 and all(map(_is_number, value))):
        raise ValueError(f"must be [min, max, default], three numbers, not {json.dumps(value)}")
    low, high, default = value
    if not low < high:
        raise ValueError(f"min must be below max, not {json.dumps(value)}")
    if not low <= default <= high:
        raise ValueError(f"the default must lie between min and max, not {json.dumps(value)}")
    if name in _POSITIVE_SLIDERS and low <= 0:
        raise ValueError(f"min must be above 0, not {json.dumps(value)}")
    return tuple(value)


@dataclass(frozen=True)
class Settings:
    """Everything the app is started with. For other sizes or start values use dataclasses.replace. However it is made,
    its values have been checked: SettingsError if they cannot be."""
    width: int = option(2880, "display", "WIDTH", low=320, cast=_of_monitor(0), words=("auto",))
    height: int = option(1800, "display", "HEIGHT", low=200, cast=_of_monitor(1), words=("auto",))
    motion: bool = option(True, "display", "MOTION")                # fades and glides; without, everything changes at once
    ui_scale: float = option(1.0, "display", "UI_SCALE", low=UI_SCALES[0], high=UI_SCALES[1])     # beside what fits the window
    fps_target: float = option(120.0, "display", "FPS_TARGET", low=1)               # a frame simulates 1 / FPS_TARGET s
    fps_cap: float | None = option(None, "display", "FPS_CAP", low=0, optional=float)   # 0: none; None: FPS_TARGET
    arrow_length_scale: float = option(1.0, "display", "arrow_length_scale", low=0)
    arrow_head_size: float = option(0.35, "display", "arrow_head_size", low=0)      # of the shaft
    arrow_head_angle: float = option(0.5, "display", "arrow_head_angle")            # radians
    # The radius of the smallest dot that stands for a particle, in screen pixels (render.footprint). 0: a single pixel
    point_size: float | str = option("auto", "display", "POINT_SIZE", low=0, high=10, cast=_lower, words=("auto",))
    overlap_frames: bool | str = option("auto", "display", "OVERLAP_FRAMES", choices=("auto", True, False), cast=_lower)
    indexed_image: bool | str = option("auto", "display", "INDEXED_IMAGE", choices=("auto", True, False), cast=_lower)
    ui_compositor: str = option("auto", "display", "UI_COMPOSITOR", choices=("auto", "shader", "torch"), cast=_lower)
    glass: bool | str = option("auto", "display", "GLASS", choices=("auto", True, False), cast=_lower)
    hold_upload_heap: bool | str = option("auto", "display", "HOLD_UPLOAD_HEAP", choices=("auto", False), cast=_lower)

    solver: str = option("pm", "simulation", "SOLVER", choices=SOLVERS, cast=_lower)
    max_particles: int = option(4000000, "simulation", "MAX_PARTICLES", low=1)
    nbody_max_particles: int = option(25000, "simulation", "NBODY_MAX_PARTICLES", low=1)
    initial_particles: int = option(1000000, "simulation", "initial_particles", low=0)
    nbody_initial_particles: int = option(8000, "simulation", "NBODY_INITIAL_PARTICLES", low=0)     # at most as many as fit
    start_scene: str = option("two_disks", "simulation", "START_SCENE", choices=SCENE_KEYS, cast=_lower)
    # The mesh at multiplier 1. The multipliers make the cells of the mesh and of the picture larger (see grid and view);
    # both can be changed while the app runs
    grid_w: int = option(2048, "simulation", "PHYSICS_GRID_W", low=16)
    grid_h: int = option(2048, "simulation", "PHYSICS_GRID_H", low=16)
    physics_cell_size: float = option(4.0, "simulation", "PHYSICS_CELL_SIZE", low=0.001)
    physics_multiplier: int = option(1, "simulation", "PHYSICS_CELL_MULTIPLIER", choices=PHYSICS_MULTIPLIERS, cast=_whole)
    render_multiplier: int = option(1, "simulation", "RENDER_CELL_MULTIPLIER", choices=RENDER_MULTIPLIERS, cast=_whole)
    taichi_backend: str | None = option(None, "simulation", "TAICHI_BACKEND",
                                        choices=(None, "cuda", "vulkan", "opengl", "cpu"), cast=_lower)
    kernel_backend: str = option("auto", "simulation", "KERNEL_BACKEND", choices=("auto", "torch", "taichi"), cast=_lower)
    nbody_kernel: str = option("auto", "simulation", "NBODY_KERNEL", choices=("auto", "torch", "taichi"), cast=_lower)
    fft_kernel: str = option("auto", "simulation", "FFT_KERNEL", choices=("auto", "torch", "taichi"), cast=_lower)
    sort_interval: int = option(50, "simulation", "SORT_INTERVAL", low=0)           # steps; 0: never
    # Of an isothermal gas of 50 million particles and more (particles.SORT_GAS_FROM), if that is less; 0: no other
    sort_interval_gas: int = option(6, "simulation", "SORT_INTERVAL_GAS", low=0)
    field_interval: int = option(1, "simulation", "FIELD_INTERVAL", low=1)          # steps
    cic_deconvolve: bool = option(True, "simulation", "CIC_DECONVOLVE")
    undo_memory_mb: int = option(4096, "simulation", "UNDO_MEMORY_MB", low=0)       # of the device; 0: no undo

    # Name -> (min, max, default); param() has the rest
    sliders: Mapping[str, tuple] = field(default_factory=lambda: MappingProxyType(_SLIDER_DEFAULTS))
    # Name -> the default with the N-body solver, for some of them. One outside of the slider's range is moved into it
    nbody_sliders: Mapping[str, float] = field(default_factory=lambda: MappingProxyType(_NBODY_DEFAULTS))
    profile: str = "base"           # the per-machine profile these came from

    def __post_init__(self):
        problems = []
        for name, option_ in _OPTIONS.items():
            try:
                object.__setattr__(self, name, option_.parse(getattr(self, name)))      # 60 -> 60.0, "PM" -> "pm"
            except ValueError as error:
                problems.append(((name,), str(error)))
        for name, triple in self.sliders.items():
            try:
                _parse_slider(name, triple)
            except ValueError as error:
                problems.append(((f"sliders.{name}",), str(error)))
        for section, known in (("sliders", PARAMS), ("nbody_sliders", self.sliders)):
            for name in getattr(self, section):
                if name not in known:
                    problems.append(((f"{section}.{name}",), f"there is no such slider{_suggestion(name, known)}"))
        problems = problems or list(self._conflicts())      # those only make sense between valid values
        if problems:
            raise SettingsError(problems)

    def _conflicts(self):
        """What is wrong between values that are fine on their own: (their fields, the message about the first one)."""
        if self.initial_particles > self.max_particles:
            yield (("initial_particles", "max_particles"),
                   f"must be at most MAX_PARTICLES ({self.max_particles}), not {self.initial_particles}")
        if self.solver == "nbody" and self.start_scene in MESH_SCENES:
            yield ("start_scene", "solver"), f"{self.start_scene!r} needs the particle mesh"
        if self.physics_multiplier not in self.base_grid.multipliers():
            yield (("physics_multiplier", "grid_w", "grid_h"),
                   f"a {self.grid_w} x {self.grid_h} mesh cannot be coarsened by {self.physics_multiplier}")

    @classmethod
    def from_config(cls, config: dict) -> "Settings":
        """The settings in a config dict whose profile, if any, has been merged. ConfigError if anything is wrong."""
        problems, values = _read_sections(config)
        problems += _conflicts(_merged(config, {}))
        if problems:
            raise ConfigError(problems)
        return cls(**values)

    # ---- derived values
    @property
    def base_grid(self) -> GridSpec:
        """The finest mesh: the one at multiplier 1."""
        return GridSpec(self.grid_w, self.grid_h, self.physics_cell_size)

    @property
    def grid(self) -> GridSpec:
        """The mesh to start with. It spans the same world as base_grid."""
        return self.base_grid.coarsened(self.physics_multiplier)

    @property
    def view(self) -> ViewSpec:
        """The picture to start with. Its cells are as many screen pixels wide as the multiplier says."""
        return ViewSpec(self.width, self.height, self.render_multiplier)

    @property
    def nbody_capacity(self) -> int:
        return min(self.max_particles, self.nbody_max_particles)

    @property
    def capacity(self) -> int:
        """The most particles with this solver."""
        return self.nbody_capacity if self.solver == "nbody" else self.max_particles

    @property
    def start_count(self) -> int:
        """How many particles there are at the start."""
        return min(self.nbody_initial_particles, self.nbody_capacity) if self.solver == "nbody" else self.initial_particles

    @functools.cached_property
    def params(self) -> Mapping[str, ParamSpec]:
        """The parameter table (params.PARAMS) with the configured ranges and defaults for this solver."""
        table = {key: PARAMS[key].with_range(*triple) for key, triple in self.sliders.items()}
        if self.solver == "nbody":
            table |= {key: replace(table[key], default=table[key].clamp(value)) for key, value in self.nbody_sliders.items()}
        return MappingProxyType(table)

    def param(self, name: str) -> ParamSpec:
        return self.params[name]


# ---------------------------------------------------------------------- reading the file

_OPTIONS = {f.name: f.metadata["option"] for f in fields(Settings) if "option" in f.metadata}
_SECTIONS = {"display": {}, "simulation": {}, "sliders": {name: name for name in _SLIDER_DEFAULTS},
             "nbody_sliders": {name: name for name in _SLIDER_DEFAULTS}}
for _name, _option in _OPTIONS.items():
    _SECTIONS[_option.section][_option.key] = _name         # section -> key -> Settings field (or slider)
# Keys of older versions, and what a local config that still has one is told to do
_REMOVED = {("display", "FONT_SIZE"): "delete the line",
            ("display", "ui_width"): "delete the line: the panels lie over the picture",
            ("simulation", "TORCH_COMPILE"): "delete the line",
            ("simulation", "RENDER_CELL_SIZE"): "use RENDER_CELL_MULTIPLIER",
            ("simulation", "MIN_LOG_DENSITY"): "a single particle is always visible now",
            ("simulation", "MAX_LOG_DENSITY"): "the exposure is automatic now; the slider exposure adds to it",
            ("simulation", "ZOOM_INTENSITY_SCALE"): "zooming does not change the brightness any more",
            ("display", "pixels_per_arrow"): "the distance of the arrows follows from the height of the window now",
            ("display", "arrow_width"): "the width of the arrows follows from the height of the window now",
            ("sliders", "field_min_log"): "the length of the arrows follows what is on the screen now",
            ("sliders", "field_max_log"): "the length of the arrows follows what is on the screen now",
            ("sliders", "potential_min_log"): "the colours of the potential follow what is on the screen now",
            ("sliders", "potential_max_log"): "the colours of the potential follow what is on the screen now",
            ("sliders", "time_scale_log"): "use time_scale, which is the factor itself and not its logarithm",
            ("sliders", "pressure"): "use sound_speed, which is relative to the typical speed of the scene"}


def _suggestion(name, known):
    """"; did you mean X?" if a known name looks like this one, whatever its case."""
    by_lower = {k.lower(): k for k in known}
    match = difflib.get_close_matches(name.lower(), by_lower, n=1)
    return f"; did you mean {by_lower[match[0]]}?" if match else ""


def _read_sections(config, where="", others=()):
    """(problems, the Settings fields that are set) from a config dict. where: prefix for the messages. others: names
    that may stand next to the sections."""
    problems, values, sliders, for_nbody = [], {}, dict(_SLIDER_DEFAULTS), dict(_NBODY_DEFAULTS)
    for section, entries in config.items():
        if section in others:
            continue
        if section not in _SECTIONS:
            problems.append(f"{where}{section}: unknown section{_suggestion(section, (*_SECTIONS, *others))}")
            continue
        if not isinstance(entries, dict):
            problems.append(f"{where}{section}: must be an object, not {json.dumps(entries)}")
            continue
        known = _SECTIONS[section]
        for key, value in entries.items():
            try:
                if (section, key) in _REMOVED:
                    raise ValueError(f"removed; {_REMOVED[section, key]}")
                if key not in known:
                    raise ValueError(f"unknown key{_suggestion(key, known)}")
                if section == "sliders":
                    sliders[key] = _parse_slider(key, value)
                elif section == "nbody_sliders":
                    for_nbody[key] = _parse_start_value(value)
                else:
                    values[known[key]] = _OPTIONS[known[key]].parse(value)
            except ValueError as error:
                problems.append(f"{where}{section}.{key}: {error}")
    return problems, {**values, "sliders": MappingProxyType(sliders), "nbody_sliders": MappingProxyType(for_nbody)}


def _conflicts(config):
    """What is wrong between keys of a merged config that are fine on their own. One is left out if any of its keys is
    not: with the fallback in its place it would complain about a value that nobody wrote."""
    values = _read_sections(config)[1]

    def readable(name):
        return name in values or _OPTIONS[name].key not in config.get(_OPTIONS[name].section, {})
    try:
        Settings(**values)
    except SettingsError as error:
        return [f"{_OPTIONS[names[0]].section}.{_OPTIONS[names[0]].key}: {problem}" for names, problem in error.problems
                if all(map(readable, names))]
    return []


def _file_problems(config):
    """Everything wrong with the file as written, including the profiles that this machine does not use."""
    if not isinstance(config, dict):
        return [f"must be an object with the sections {', '.join(_SECTIONS)}"]
    conflicts = _conflicts(_merged(config, {}))
    problems = _read_sections(config, others=("profiles",))[0] + conflicts
    profiles = config.get("profiles", {})
    if not isinstance(profiles, dict):
        return problems + [f"profiles: must be an object, not {json.dumps(profiles)}"]
    for name, overrides in profiles.items():
        if isinstance(overrides, dict):
            problems += _read_sections(overrides, where=f"profiles.{name}.")[0]
            problems += [f"profiles.{name}.{conflict}" for conflict in _conflicts(_merged(config, overrides))
                         if conflict not in conflicts]          # else the base sections have it, not the profile
        else:
            problems.append(f"profiles.{name}: must be an object, not {json.dumps(overrides)}")
    return problems


def _read_file(path):
    with open(path, encoding='utf-8') as f:
        try:
            return json.load(f)
        except json.JSONDecodeError as error:
            raise ConfigError([f"not valid JSON: {error}"]) from None


def load_settings(path: str | os.PathLike = CONFIG_PATH, environ: Mapping[str, str] = os.environ) -> Settings:
    """This machine's settings: config.json with the profile that environ or the installed torch build picks."""
    config = _read_file(path)
    problems = _file_problems(config)
    if problems:
        raise ConfigError(problems)
    name, merged = apply_profile(config, environ)
    return replace(Settings.from_config(merged), profile=name)
