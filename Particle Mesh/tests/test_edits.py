"""Settings in the history (ui/edits.py): what is one step, what it brings back, and the way back to config.json."""
import pytest
import torch

from particle_mesh.params import PARAMS
from particle_mesh.physics import snapshots
from particle_mesh.physics.history import MAX_LEVELS, MAX_SNAPSHOTS, History
from particle_mesh.physics.pins import Pin
from particle_mesh.ui import commands
from particle_mesh.ui.adapters import ParamValue
from particle_mesh.ui.edits import ONE_CHANGE, SECTIONS
from particle_mesh.ui.store import SceneFile
from support import WORLD_H, WORLD_W, add_disk, depths, make_session

DT = 1e-3
# Another value for each setting
OTHER = {**{key: spec.from_unit(0.7 if abs(spec.to_unit(spec.default) - 0.7) > 0.1 else 0.3) for key, spec in PARAMS.items()},
         "gas": "polytropic", "lattice": "square", "whirl": "right", "grab": "calm", "let_go": "rest", "shape": "line",
         "paint": "stamp", "throw": "stream",
         "even_disks": True, "walls": True, "brush_charge": "-", "start_turning": True, "color_by": "speed",
         "palette": "Ice", "auto_exposure": False, "fps_cap": 240.0, "ui_scale": 1.2, "scene_count": 4_000_000,
         "camera": (WORLD_W * 0.4, WORLD_H * 0.6, 1.7), "pins": (Pin(WORLD_W * 0.3, WORLD_H * 0.3, 5e4),),
         "file": SceneFile("a.npz")}


@pytest.fixture
def session(make_engine):
    """With a clock that only goes on when told to: session.now[0]."""
    now = [100.0]
    engine = make_engine(1000)
    engine.precompute_kernel()
    session = make_session(engine, clock=lambda: now[0])
    session.now = now
    from particle_mesh.render.palettes import Palettes
    session.palettes = Palettes(engine.device)
    session.camera.glides = False
    return session


def drag(session, key, *values):
    slider = ParamValue(session, key)
    slider.grabbed()
    for value in values:
        slider.set(value)
        session.look_for_answers()
    slider.released()


def settings_of(session):
    """Each as a tuple, the numbers rounded: the camera makes small errors on its way there and back."""
    values = {key: session.edits.read(key) for key in session.edits.keys}
    return {key: tuple(f"{part:.5g}" if isinstance(part, float) else part for part in (value if key == "camera" else (value,)))
            for key, value in values.items()}


def test_every_setting_can_be_read_and_set(session):
    assert set(OTHER) == set(session.edits.keys)
    for key, value in OTHER.items():
        assert session.edits.read(key) != value
        session.edits.apply(key, value)
        assert session.edits.read(key) == (pytest.approx(value) if isinstance(value, float) or key == "camera" else value), key
        assert session.edits.name(key) and session.edits.text(key, value)
    assert depths(session.history) == (0, 0)


def test_undo_of_a_slider_moves_no_particle(session):
    engine = session.engine
    engine.step(DT)
    drag(session, "gravity", 1.0, 50.0, 100.0)
    engine.step(DT)
    pos, vel, time = engine.pos[:1000].clone(), engine.vel[:1000].clone(), engine.sim_time
    session.undo()
    assert engine.G == pytest.approx(0.64) and session.notices.current.text == "Undone: Gravity, back to 0.64"
    assert torch.equal(engine.pos[:1000], pos) and torch.equal(engine.vel[:1000], vel) and engine.sim_time == time
    session.redo()
    assert engine.G == 100.0 and session.notices.current.text == "Redone: Gravity, 100"


def test_a_drag_is_one_step(session):
    drag(session, "softening_length", *(1.6 + i / 10 for i in range(50)))
    drag(session, "softening_length", session.param("softening_length"))        # taken hold of, and let go
    assert depths(session.history) == (1, 0)
    drag(session, "brush_radius", 300.0)                    # of the brush, not of the scene
    assert depths(session.history) == (1, 0)


def test_the_order_is_that_of_the_user(session):
    """Paint, slider, paint in the middle of a drag of the slider, undo until nothing is left."""
    engine = session.engine

    def paint():
        session.record("painting")
        add_disk(engine, WORLD_W / 2, WORLD_H / 2, 100.0, count=100)
    paint()
    slider = ParamValue(session, "friction")
    slider.grabbed()
    slider.set(1.0)
    paint()
    slider.set(2.0)
    slider.released()
    seen = []
    while session.can_undo:
        session.undo()
        seen.append((engine.num_active, engine.friction))
    assert seen == [(1200, 1.0), (1100, 1.0), (1100, 0.0), (1000, 0.0)]


def test_steps_that_follow_closely_are_one(session):
    """Arrow keys on a slider, the next palette. A pause ends it, and so does undo."""
    slider = ParamValue(session, "exposure")
    for i in range(5):
        slider.set(0.1 * (i + 1))
        session.now[0] += 0.8 * ONE_CHANGE
        session.look_for_answers()
    assert session.can_undo and not session.can_redo and depths(session.history) == (0, 0)
    session.now[0] += ONE_CHANGE
    session.look_for_answers()
    assert depths(session.history) == (1, 0)
    commands.run(session, "palette_next")
    commands.run(session, "palette_next")
    names = session.palettes.names
    assert session.view.palette == 2
    session.undo()
    assert session.view.palette == 0 and session.notices.current.text == f"Undone: Colours, back to {names[0]}"
    session.undo()
    assert session.view.exposure == 0.0 and depths(session.history) == (0, 2)
    commands.run(session, "gas.isothermal")
    session.undo()
    assert session.engine.pressure_model == "none" and session.notices.current.text == "Undone: Gas pressure, back to None"


def test_a_scene_comes_back_with_its_view(session):
    session.camera.go_to(WORLD_W * 0.3, WORLD_H * 0.3, 2.0, 0.0)
    states = [settings_of(session)]
    session.load_scene("star_cloud", 1000)
    states.append(settings_of(session))
    commands.run(session, "palette.aurora")
    session.edits.update()
    states.append(settings_of(session))
    for expected in states[1::-1]:
        session.undo()
        assert settings_of(session) == expected
    assert session.engine.scene.key == "rectangle"
    for expected in states[1:]:
        session.redo()
        assert settings_of(session) == expected
    assert session.engine.scene.key == "star_cloud"


def test_painting_does_not_bring_the_view_back(session):
    session.record("painting")
    session.camera.go_to(WORLD_W * 0.3, WORLD_H * 0.3, 2.0, 0.0)
    before = session.camera.target()
    session.undo()
    assert session.camera.target() == before


def test_reset_and_undo_of_the_reset(session):
    usual = settings_of(session)
    assert not any(session.edits.differs(section) for section in SECTIONS)
    commands.run(session, "settings.reset")
    assert depths(session.history) == (0, 0)                # there was nothing to do
    for key, value in OTHER.items():
        session.edits.apply(key, value)
    assert all(session.edits.differs(section) for section in SECTIONS)
    changed = settings_of(session)
    commands.run(session, "settings.reset")
    now = settings_of(session)
    kept = {key: changed[key] for key in ("camera", "pins", "file")}        # they belong to the scene
    assert now == usual | kept
    session.undo()
    assert settings_of(session) == changed and session.notices.current.text == "Undone: all settings"
    session.redo()
    assert settings_of(session) == now


def test_reset_of_one_section(session):
    for key, value in OTHER.items():
        session.edits.apply(key, value)
    changed, usual = settings_of(session), session.edits.usual()
    assert f"Contrast {session.edits.text('contrast', usual['contrast'])}" in session.edits.usual_texts("look")
    session.reset_section("look", "Appearance")
    now = settings_of(session)
    assert {key for key in now if now[key] != changed[key]} == set(SECTIONS["look"](session))
    assert not session.edits.differs("look") and session.edits.usual_texts("look") == "" and session.edits.differs("force")
    assert session.notices.current.text == "Appearance: back to the usual settings" and depths(session.history) == (1, 0)
    session.reset_section("look", "Appearance")
    assert depths(session.history) == (1, 0)                # there was nothing to do
    session.undo()
    assert settings_of(session) == changed and session.notices.current.text == "Undone: Appearance"


def test_every_section_has_the_settings_of_the_inspector(session):
    assert {"exposure", "contrast", "gravity", "sigma", "gas", "palette"} <= session.edits.undone
    assert not {"brush_radius", "time_scale", "spawn_velocity", "fps_cap", "camera"} & session.edits.undone


# ---- the lists

def test_levels_without_particles_cost_nothing(make_engine):
    """They stay within a budget that has no room for a snapshot, there are more of them, and an edit that cannot be undone ends
    the row as before."""
    engine, values = make_engine(100), {}
    past = History(engine, 0, values.__setitem__)
    for i in range(MAX_LEVELS + 20):
        past.record_change("x", {"x": i}, {"x": i + 1})
    assert depths(past) == (MAX_LEVELS, 0)
    assert past.undo().values == {"x": MAX_LEVELS + 19} == values and past.undo_potential is None
    assert not past.record("paint") and depths(past) == (0, 0)
    past.amend({"x": 1}, {"x": 2})
    assert past.undo() is None


def test_old_snapshots_take_what_lies_behind_them_along(make_engine):
    engine = make_engine(100)
    past = History(engine, 2 ** 30, lambda key, value: None)
    for i in range(MAX_SNAPSHOTS + 5):
        assert past.record(str(i))
        past.record_change(f"change {i}", {"x": 1}, {"x": 2})
    assert depths(past) == (2 * MAX_SNAPSHOTS, 0)
    labels = [done.label for done in iter(past.undo, None)]
    assert labels[-1] == "5" and labels[0] == f"change {MAX_SNAPSHOTS + 4}"
    past = History(engine, int(2.5 * snapshots.snapshot_bytes(engine)), lambda key, value: None)
    for i in range(4):
        past.record(str(i))
        past.record_change(f"change {i}", {"x": 1}, {"x": 2})
    # Two snapshots have room, and the change that was made before them is still there: it is nearer than those that went
    assert [level.label for level in past._undo] == ["change 1", "2", "change 2", "3", "change 3"]


def test_the_values_come_before_the_particles(make_engine, monkeypatch):
    """So that the field kernel is made once, for the right ones."""
    engine, order = make_engine(100), []
    past = History(engine, 2 ** 30, lambda key, value: order.append(key))
    past.record("scene")
    past.amend({"x": 1.0}, {"x": 2.0})
    monkeypatch.setattr(snapshots, "restore", lambda *those, restore=snapshots.restore: (order.append("particles"),
                                                                                          restore(*those)))
    past.undo()
    past.redo()
    assert order == ["x", "particles"] * 2
