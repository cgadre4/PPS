"""Settings: config.json as one checked object. Every key is declared once, every problem is reported, and the per-machine
profiles are merged over the base sections."""
import copy
import ctypes
import dataclasses
import json
import sys

import pytest

from particle_mesh import settings as SM
from particle_mesh.geometry import GridSpec, ViewSpec
from particle_mesh.params import PARAMS
from particle_mesh.settings import ConfigError, Settings, SettingsError, load_settings

with open(SM.CONFIG_PATH, encoding="utf-8") as _f:
    SHIPPED = json.load(_f)
PROFILES = ["base", *SHIPPED["profiles"]]
OPTIONS = {f.name: f.metadata["option"] for f in dataclasses.fields(Settings) if "option" in f.metadata}


def _problems(config):
    """The problems from_config reports, one string each."""
    with pytest.raises(ConfigError) as caught:
        Settings.from_config(config)
    return caught.value.problems


@pytest.fixture
def load(tmp_path):
    """load_settings for a config given as a dict (or as text), with the base profile."""
    def _load(config, profile="base"):
        path = tmp_path / "config.json"
        path.write_text(config if isinstance(config, str) else json.dumps(config), encoding="utf-8")
        return load_settings(path, environ={SM.PROFILE_ENV: profile})
    return _load


# ---- the shipped file

@pytest.mark.parametrize("profile", PROFILES)
def test_the_shipped_file_loads(profile):
    settings = load_settings(environ={SM.PROFILE_ENV: profile})
    merged = SM.apply_profile(SHIPPED, {SM.PROFILE_ENV: profile})[1]
    assert settings.profile == profile
    for name, option in OPTIONS.items():
        value = merged[option.section].get(option.key)
        if value is not None and not (value == "auto" and name in ("width", "height")):
            assert getattr(settings, name) == value, name
    assert dict(settings.sliders) == {name: tuple(triple) for name, triple in merged["sliders"].items()}
    assert list(settings.params) == list(PARAMS)
    assert all((p.low, p.high, p.default) == settings.sliders[name] and p.label == PARAMS[name].label
               for name, p in settings.params.items())


def test_every_field_has_a_key_and_every_key_a_field():
    keys = [(option.section, option.key) for option in OPTIONS.values()]
    assert len(set(keys)) == len(keys)
    shipped = {(section, key) for section in ("display", "simulation") for key in SHIPPED[section]}
    assert shipped == set(keys) - {("simulation", "TAICHI_BACKEND")}        # not in the file: null, as by default
    assert {f.name for f in dataclasses.fields(Settings)} - set(OPTIONS) == {"sliders", "nbody_sliders", "profile"}


def test_fallbacks_are_the_shipped_values():
    assert Settings.from_config({}) == Settings() == load_settings(environ={SM.PROFILE_ENV: "base"})


def test_values_have_the_declared_type():
    settings = load_settings()
    for name, option in OPTIONS.items():
        value = getattr(settings, name)
        if option.choices is None and value not in option.words and not (option.optional and value is None):
            assert type(value) is option.kind, name


def test_settings_is_frozen():
    with pytest.raises(dataclasses.FrozenInstanceError):
        Settings().width = 1
    with pytest.raises(TypeError):
        Settings().sliders["gravity"] = (0.0, 1.0, 0.5)


def test_derived_sizes():
    settings = Settings(width=1000, height=600, render_multiplier=2, grid_w=128, grid_h=64, physics_cell_size=2.0,
                        physics_multiplier=4, max_particles=300, nbody_max_particles=400, initial_particles=0)
    assert settings.base_grid == GridSpec(128, 64, 2.0) and settings.grid == GridSpec(32, 16, 8.0)
    assert (settings.grid.world_w, settings.grid.world_h) == (256.0, 128.0)
    assert settings.view == ViewSpec(1000, 600, 2)
    assert settings.nbody_capacity == 300


# ---- however it is made, it is checked

def test_replace_cannot_make_wrong_settings():
    """It used to take anything, because only the file was checked."""
    for wrong, message in (
            ({"solver": "tree"}, 'solver: must be one of "pm", "nbody", not "tree"'),
            ({"width": 3, "sort_interval": -1}, "width: must be at least 320, not 3; sort_interval: must be at least 0, not -1"),
            ({"max_particles": 10}, "initial_particles: must be at most MAX_PARTICLES (10), not 1000000"),
            ({"grid_w": 100, "physics_multiplier": 8}, "physics_multiplier: a 100 x 2048 mesh cannot be coarsened by 8"),
            ({"sliders": {**Settings().sliders, "sigma": (1.0, 2.0, 3.0)}},
             "sliders.sigma: the default must lie between min and max, not [1.0, 2.0, 3.0]"),
            ({"sliders": {**Settings().sliders, "gravty": (0.1, 1.0, 0.5)}, "nbody_sliders": {"zzz": 1.0}},
             "sliders.gravty: there is no such slider; did you mean gravity?; nbody_sliders.zzz: there is no such slider")):
        with pytest.raises(SettingsError) as caught:
            dataclasses.replace(Settings(), **wrong)
        assert str(caught.value) == message
    settings = dataclasses.replace(Settings(), fps_target=60, solver="NBody", grid_w=512.0)
    assert (settings.fps_target, settings.solver, settings.grid_w) == (60.0, "nbody", 512)
    assert type(settings.fps_target) is float and type(settings.grid_w) is int


@pytest.mark.parametrize("section,key", SM._REMOVED)
def test_a_removed_key_says_what_to_do_now(section, key):
    message, = _problems({section: {key: 1}})
    assert message.startswith(f"{section}.{key}: removed; ") and len(message.split("; ")[1]) > 5
    # What it names instead exists
    named = [word for word in message.split("; ")[1].replace(",", " ").split() if word.isupper() or "_" in word]
    assert all(word in SM._SECTIONS["simulation"] or word in SM._SECTIONS["display"] or word in PARAMS for word in named)


# ---- what a value may be

@pytest.mark.parametrize("value,stored", [(1, 1), (1.0, 1), (2.0, 2)])
def test_multipliers_are_ints(value, stored):
    """Tensor sizes follow from them. A whole number with a decimal point will do."""
    settings = Settings.from_config({"display": {"WIDTH": 800.0, "HEIGHT": 600}, "simulation": {
        "RENDER_CELL_MULTIPLIER": value, "PHYSICS_CELL_MULTIPLIER": value}})
    assert (settings.view.width, settings.view.height) == (800 // stored, 600 // stored)
    assert settings.grid == GridSpec(2048 // stored, 2048 // stored, 4.0 * stored)
    assert all(type(size) is int for size in (settings.width, settings.view.width, settings.view.height,
                                              settings.grid.width, settings.grid.height))


def test_the_multiplier_must_divide_the_mesh():
    """Only the chosen one: a mesh that others do not divide is fine."""
    def config(multiplier):
        return {"simulation": {"PHYSICS_GRID_W": 100, "PHYSICS_GRID_H": 200, "PHYSICS_CELL_MULTIPLIER": multiplier}}
    settings = Settings.from_config(config(4))
    assert settings.grid == GridSpec(25, 50, 16.0) and settings.base_grid.multipliers() == (1, 2, 4)
    assert _problems(config(8)) == ["simulation.PHYSICS_CELL_MULTIPLIER: a 100 x 200 mesh cannot be coarsened by 8"]


def test_ints_are_numbers_and_words_have_any_case():
    settings = Settings.from_config({"display": {"FPS_TARGET": 60, "OVERLAP_FRAMES": "AUTO"},
                                     "simulation": {"SOLVER": "NBody", "TAICHI_BACKEND": "Vulkan"}})
    assert settings.fps_target == 60.0 and type(settings.fps_target) is float
    assert (settings.overlap_frames, settings.solver, settings.taichi_backend) == ("auto", "nbody", "vulkan")


@pytest.mark.parametrize("value,stored", [(None, None), (0, 0.0), (240, 240.0)])
def test_the_fps_cap_may_be_null(value, stored):
    cap = Settings.from_config({"display": {"FPS_CAP": value}}).fps_cap
    assert cap == stored and type(cap) is type(stored)


@pytest.mark.parametrize("section,key,value,message", [
    ("display", "FPS_CAP", "off", 'must be a number or null, not "off"'),
    ("display", "FPS_CAP", -1, "must be at least 0, not -1"),
    ("display", "FPS_TARGET", None, "must be a number, not null"),
    ("simulation", "SORT_INTERVAL", 1.5, "must be a whole number, not 1.5"),
    ("simulation", "RENDER_CELL_SIZE", 2, "removed; use RENDER_CELL_MULTIPLIER"),
    ("simulation", "RENDER_CELL_MULTIPLIER", 8, "must be one of 1, 2, 4, not 8"),
    ("simulation", "RENDER_CELL_MULTIPLIER", 1.5, "must be one of 1, 2, 4, not 1.5"),
    ("simulation", "PHYSICS_CELL_MULTIPLIER", 3, "must be one of 1, 2, 4, 8, not 3"),
    ("simulation", "PHYSICS_CELL_MULTIPLIER", True, "must be one of 1, 2, 4, 8, not true"),
    ("simulation", "MAX_PARTICLES", "many", 'must be a number, not "many"'),
    ("simulation", "MAX_PARTICLES", True, "must be a number, not true"),
    ("simulation", "MAX_PARTICLES", None, "must be a number, not null"),
    ("simulation", "PHYSICS_CELL_SIZE", float("nan"), "must be a number, not NaN"),
    ("simulation", "PHYSICS_CELL_SIZE", 10 ** 400, f"must be a number, not {10 ** 400}"),
    ("simulation", "PHYSICS_CELL_SIZE", 0, "must be at least 0.001, not 0"),
    ("simulation", "CIC_DECONVOLVE", 1, "must be true or false, not 1"),
    ("simulation", "SOLVER", "fmm", 'must be one of "pm", "nbody", not "fmm"'),
    ("simulation", "TAICHI_BACKEND", "metal", 'must be one of null, "cuda", "vulkan", "opengl", "cpu", not "metal"'),
    ("display", "OVERLAP_FRAMES", 1, 'must be one of "auto", true, false, not 1'),
    ("display", "HOLD_UPLOAD_HEAP", True, 'must be one of "auto", false, not true'),
    ("display", "ui_width", 0.15, "removed; delete the line: the panels lie over the picture"),
    ("display", "FONT_SIZE", 16, "removed; delete the line"),
    ("simulation", "TORCH_COMPILE", False, "removed; delete the line"),
    ("simulation", "SOLVR", "pm", "unknown key; did you mean SOLVER?"),
    ("display", "width", 800, "unknown key; did you mean WIDTH?"),
    ("simulation", "gizmo", 1, "unknown key"),
    ("sliders", "gravty", [0.1, 1.0, 0.5], "unknown key; did you mean gravity?"),
    ("sliders", "friction", [0.0, 1.0], "must be [min, max, default], three numbers, not [0.0, 1.0]"),
    ("sliders", "friction", [0.0, 1.0, "x"], 'must be [min, max, default], three numbers, not [0.0, 1.0, "x"]'),
    ("sliders", "friction", 0.5, "must be [min, max, default], three numbers, not 0.5"),
    ("sliders", "friction", [1.0, 1.0, 1.0], "min must be below max, not [1.0, 1.0, 1.0]"),
    ("sliders", "friction", [0.0, 1.0, 2.0], "the default must lie between min and max, not [0.0, 1.0, 2.0]"),
    ("sliders", "gravity", [0.0, 1.0, 0.5], "min must be above 0, not [0.0, 1.0, 0.5]"),
])
def test_a_wrong_value_says_what_is_wrong(section, key, value, message):
    assert _problems({section: {key: value}}) == [f"{section}.{key}: {message}"]


def test_wrong_sections():
    assert _problems({"simulatoin": {}, "display": [1]}) == [
        "simulatoin: unknown section; did you mean simulation?", "display: must be an object, not [1]"]


def test_the_startup_count_must_fit():
    assert _problems({"simulation": {"MAX_PARTICLES": 1000}}) == [
        "simulation.initial_particles: must be at most MAX_PARTICLES (1000), not 1000000"]


# ---- the whole file

def test_all_problems_arrive_at_once(load):
    """Those of a profile that this machine does not use included."""
    config = copy.deepcopy(SHIPPED)
    config["display"]["FONT_SIZE"] = 16
    config["simulation"]["SOLVER"] = "tree"
    config["sliders"]["sigma"] = [5, 1, 3]
    config["profiles"]["cuda"]["display"]["HIGHT"] = 100
    config["profiles"]["laptop"] = {"simulation": {"SORT_INTERVAL": -1}, "sound": {}}
    config["profiles"]["tv"] = 4
    with pytest.raises(ConfigError) as caught:
        load(config)
    assert caught.value.problems == [
        "display.FONT_SIZE: removed; delete the line",
        'simulation.SOLVER: must be one of "pm", "nbody", not "tree"',
        "sliders.sigma: min must be below max, not [5, 1, 3]",
        "profiles.cuda.display.HIGHT: unknown key; did you mean HEIGHT?",
        "profiles.laptop.simulation.SORT_INTERVAL: must be at least 0, not -1",
        "profiles.laptop.sound: unknown section",
        "profiles.tv: must be an object, not 4",
    ]
    message = str(caught.value)
    assert message.startswith("config.json has 7 problems:") and all(p in message for p in caught.value.problems)


def test_conflicts_between_keys_are_found_in_every_profile(load):
    """All of them, next to everything else, and each where it was made."""
    config = copy.deepcopy(SHIPPED)
    config["display"]["HIGHT"] = 100
    config["profiles"]["cuda"]["simulation"].update(MAX_PARTICLES=1000, PHYSICS_GRID_W=8190, PHYSICS_CELL_MULTIPLIER=8)
    with pytest.raises(ConfigError) as caught:
        load(config, "xpu")
    assert caught.value.problems == [
        "display.HIGHT: unknown key; did you mean HEIGHT?",
        "profiles.cuda.simulation.initial_particles: must be at most MAX_PARTICLES (1000), not 1000000",
        "profiles.cuda.simulation.PHYSICS_CELL_MULTIPLIER: a 8190 x 8192 mesh cannot be coarsened by 8",
    ]
    # In the base sections it is reported once, not again for every profile that inherits it
    config = copy.deepcopy(SHIPPED)
    config["simulation"]["initial_particles"] = 200000000
    with pytest.raises(ConfigError) as caught:
        load(config)
    assert caught.value.problems == [
        "simulation.initial_particles: must be at most MAX_PARTICLES (4000000), not 200000000",
        "profiles.cuda.simulation.initial_particles: must be at most MAX_PARTICLES (100000000), not 200000000"]


def test_a_wrong_value_is_not_reported_as_a_conflict_too():
    """The start count is compared with the limit in the file, not with a fallback for a limit that cannot be read."""
    assert _problems({"simulation": {"MAX_PARTICLES": 1000, "initial_particles": "all"}}) == [
        'simulation.initial_particles: must be a number, not "all"']


@pytest.mark.parametrize("text,problem", [
    ('{"display": {', "not valid JSON: Expecting property name enclosed in double quotes"),
    ("[]", "must be an object with the sections display, simulation, sliders"),
    ('{"profiles": 3}', "profiles: must be an object, not 3"),
    ('{"profile": {}}', "profile: unknown section; did you mean profiles?"),
])
def test_a_file_that_is_no_config(load, text, problem):
    with pytest.raises(ConfigError) as caught:
        load(text)
    assert len(caught.value.problems) == 1 and caught.value.problems[0].startswith(problem)


# ---- per-machine profiles

PROFILED = {
    "display": {"WIDTH": 500, "HEIGHT": 250},
    "simulation": {"PHYSICS_GRID_W": 64, "SORT_INTERVAL": 5},
    "sliders": {"gravity": [0.1, 1.0, 0.5]},
    "profiles": {"cuda": {"display": {"WIDTH": 900}, "simulation": {"PHYSICS_GRID_W": 256}}, "xpu": {}},
}


@pytest.mark.parametrize("version,profile", [
    ("2.14.1+cu130", "cuda"), ("2.14.1+cu126", "cuda"), ("2.14.1+xpu", "xpu"), ("2.14.1+cpu", "cpu"),
    ("2.14.1", None),
])
def test_profile_from_torch_version(version, profile):
    assert SM.profile_for_torch_version(version) == profile


def test_profile_merges_only_listed_keys(monkeypatch):
    monkeypatch.setattr(SM, "torch_build_profile", lambda: "cuda")
    name, merged = SM.apply_profile(PROFILED, environ={})
    assert name == "cuda"
    assert merged["display"] == {"WIDTH": 900, "HEIGHT": 250}
    assert merged["simulation"] == {"PHYSICS_GRID_W": 256, "SORT_INTERVAL": 5}
    assert merged["sliders"] == PROFILED["sliders"] and "profiles" not in merged
    assert PROFILED["display"]["WIDTH"] == 500          # the base dict isn't modified


@pytest.mark.parametrize("detected", ["xpu", "cpu", None])
def test_profile_without_overrides_is_the_base_config(monkeypatch, detected):
    monkeypatch.setattr(SM, "torch_build_profile", lambda: detected)
    name, merged = SM.apply_profile(PROFILED, environ={})
    assert name == ("xpu" if detected == "xpu" else "base")
    assert merged == {k: v for k, v in PROFILED.items() if k != "profiles"}


def test_env_overrides_the_detected_profile(monkeypatch):
    monkeypatch.setattr(SM, "torch_build_profile", lambda: "cuda")
    assert SM.apply_profile(PROFILED, environ={SM.PROFILE_ENV: "xpu"})[0] == "xpu"
    name, merged = SM.apply_profile(PROFILED, environ={SM.PROFILE_ENV: "base"})
    assert name == "base" and merged["display"]["WIDTH"] == 500


def test_unknown_env_profile_is_an_error():
    with pytest.raises(ConfigError, match="laptop"):
        SM.apply_profile(PROFILED, environ={SM.PROFILE_ENV: "laptop"})


def test_load_settings_applies_the_profile(load):
    base, cuda = load(PROFILED), load(PROFILED, "cuda")
    assert (base.width, base.height, base.grid_w, base.profile) == (500, 250, 64, "base")
    assert cuda == dataclasses.replace(base, width=900, grid_w=256, profile="cuda")
    assert cuda.sliders["gravity"] == (0.1, 1.0, 0.5) and cuda.sort_interval == 5
    assert cuda.param("gravity").default == 0.5


def test_the_size_of_a_dot_is_a_slider_now(load):
    (problem,) = _problems({"display": {"POINT_SIZE": "auto"}})
    assert problem.startswith("display.POINT_SIZE: removed; use the slider dot_size")
    spec = load({"sliders": {"dot_size": [1.0, 12.0, 4.0]}}).param("dot_size")
    assert spec.default == 4.0 and spec.text(4.0) == "4 px" and spec.text(spec.low) == "Automatic"
    spec = Settings().param("dot_size")
    assert spec.parse(" automatic") == spec.low and spec.parse("1.3") == 1.3 > spec.low and spec.text(1.3) == "1.3 px"


def test_nbody_has_start_values_of_its_own(load):
    config = copy.deepcopy(SHIPPED)
    config["nbody_sliders"] = {"gravity": 20, "friction": 100.0}
    for solver, gravity, friction in (("pm", 0.64, 0.0), ("nbody", 20, 5.0)):
        config["simulation"]["SOLVER"] = solver
        settings = load(config)
        assert settings.param("gravity").default == gravity and settings.param("friction").default == friction
        assert settings.param("coulomb").default == (0.5 if solver == "pm" else 50.0)               # not in the file
        assert settings.param("gravity").high == 100.0
    assert _problems({"nbody_sliders": {"gravty": 1.0, "coulomb": "much"}}) == [
        "nbody_sliders.gravty: unknown key; did you mean gravity?", 'nbody_sliders.coulomb: must be a number, not "much"']


def test_the_window_can_be_as_large_as_the_monitor(monkeypatch):
    monkeypatch.setattr(SM.monitor, "main_monitor", lambda: (2560, 1440))
    for profile in ("cuda", "xpu"):
        settings = load_settings(environ={SM.PROFILE_ENV: profile})
        assert (settings.width, settings.height) == (2560, 1440) and type(settings.width) is int
    assert Settings.from_config({"display": {"HEIGHT": "Auto"}}).view == ViewSpec(2880, 1440)
    monkeypatch.setattr(SM.monitor, "main_monitor", lambda: None)
    assert Settings(width="auto", height="auto") == Settings()
    assert _problems({"display": {"WIDTH": "large", "UI_SCALE": 3}}) == [
        'display.WIDTH: must be a number or "auto", not "large"', "display.UI_SCALE: must be at most 2.0, not 3"]


@pytest.mark.skipif(sys.platform != "win32", reason="asks Windows")
def test_the_monitor_has_real_pixels():
    """Without the scaling of the desktop, which Windows takes off for a process that does not know about it."""
    assert ctypes.sizeof(SM.monitor._device_mode()) == 220                  # as in wingdi.h
    size = SM.monitor.main_monitor()
    metric = ctypes.WinDLL("user32").GetSystemMetrics
    assert size is None or size[0] >= metric(0) and size[1] >= metric(1)
