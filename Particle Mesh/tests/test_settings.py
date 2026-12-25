"""Settings: the typed view must agree with config.json (after this machine's profile is merged) and with the module
constants derived from it."""
import pytest

from particle_mesh import settings as SM
from particle_mesh.settings import BASE_CONFIG, CONFIG, SETTINGS, Settings, _SLIDER_DEFAULTS

D, S = CONFIG["display"], CONFIG["simulation"]

FIELDS = [
    ("width", D, "WIDTH"), ("height", D, "HEIGHT"), ("fps_target", D, "FPS_TARGET"), ("ui_width", D, "ui_width"),
    ("pixels_per_arrow", D, "pixels_per_arrow"),
    ("arrow_width", D, "arrow_width"), ("arrow_length_scale", D, "arrow_length_scale"),
    ("arrow_head_size", D, "arrow_head_size"), ("arrow_head_angle", D, "arrow_head_angle"),
    ("overlap_frames", D, "OVERLAP_FRAMES"), ("hold_upload_heap", D, "HOLD_UPLOAD_HEAP"),
    ("max_particles", S, "MAX_PARTICLES"), ("nbody_max_particles", S, "NBODY_MAX_PARTICLES"),
    ("initial_particles", S, "initial_particles"), ("grid_w", S, "PHYSICS_GRID_W"), ("grid_h", S, "PHYSICS_GRID_H"),
    ("physics_cell_size", S, "PHYSICS_CELL_SIZE"), ("render_cell_size", S, "RENDER_CELL_SIZE"),
    ("zoom_intensity_scale", S, "ZOOM_INTENSITY_SCALE"), ("min_log_density", S, "MIN_LOG_DENSITY"),
    ("max_log_density", S, "MAX_LOG_DENSITY"), ("kernel_backend", S, "KERNEL_BACKEND"),
    ("torch_compile", S, "TORCH_COMPILE"), ("sort_interval", S, "SORT_INTERVAL"),
    ("field_interval", S, "FIELD_INTERVAL"), ("cic_deconvolve", S, "CIC_DECONVOLVE"),
    ("fft_kernel", S, "FFT_KERNEL"),
]


@pytest.mark.parametrize("field,section,key", FIELDS, ids=[f for f, _, _ in FIELDS])
def test_fields_match_config(field, section, key):
    if key in section:
        assert getattr(SETTINGS, field) == section[key]


def test_sliders_match_config():
    for name, triple in CONFIG["sliders"].items():
        assert SETTINGS.slider(name) == tuple(triple)


def test_fallbacks_are_the_shipped_values():
    """An empty config gives the shipped config.json base values (one fallback per key; profiles excluded)."""
    empty = Settings.from_config({})
    shipped = Settings.from_config(BASE_CONFIG)
    for field, _, _ in FIELDS:
        assert getattr(empty, field) == getattr(shipped, field), field
    assert dict(empty.sliders) == _SLIDER_DEFAULTS
    assert {k: tuple(v) for k, v in BASE_CONFIG["sliders"].items()} == _SLIDER_DEFAULTS


def test_settings_is_frozen():
    with pytest.raises(Exception):
        SETTINGS.width = 1


def test_module_constants_follow_settings():
    from particle_mesh.physics import engine as E
    from particle_mesh.render import circle_renderer as CR
    from particle_mesh.render import mesh_renderer as MR
    assert (E.UNIVERSE_W, E.UNIVERSE_H) == (int(S["PHYSICS_GRID_W"] * S["PHYSICS_CELL_SIZE"]),
                                            int(S["PHYSICS_GRID_H"] * S["PHYSICS_CELL_SIZE"]))
    assert (MR.VIEW_W, MR.VIEW_H) == (int(D["WIDTH"] / S["RENDER_CELL_SIZE"]), int(D["HEIGHT"] / S["RENDER_CELL_SIZE"]))
    assert CR.MAX_RENDER_PARTICLES == min(290000, S["NBODY_MAX_PARTICLES"])
    assert E.NBODY_MAX_PARTICLES == S["NBODY_MAX_PARTICLES"] and E.MAX_PARTICLES == S["MAX_PARTICLES"]


# ---- per-machine profiles

PROFILED = {
    "display": {"WIDTH": 100, "HEIGHT": 50},
    "simulation": {"PHYSICS_GRID_W": 64, "SORT_INTERVAL": 5},
    "sliders": {"gravity": [0.0, 1.0, 0.5]},
    "profiles": {"cuda": {"display": {"WIDTH": 400}, "simulation": {"PHYSICS_GRID_W": 256}}, "xpu": {}},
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
    assert merged["display"] == {"WIDTH": 400, "HEIGHT": 50}
    assert merged["simulation"] == {"PHYSICS_GRID_W": 256, "SORT_INTERVAL": 5}
    assert merged["sliders"] == PROFILED["sliders"] and "profiles" not in merged
    assert PROFILED["display"]["WIDTH"] == 100          # the base dict isn't modified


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
    assert name == "base" and merged["display"]["WIDTH"] == 100


def test_unknown_env_profile_is_an_error():
    with pytest.raises(ValueError, match="laptop"):
        SM.apply_profile(PROFILED, environ={SM.PROFILE_ENV: "laptop"})


def test_loaded_config_is_the_profile_merge():
    assert SM.apply_profile(BASE_CONFIG)[1] == CONFIG
