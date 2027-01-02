"""The tables of menus and readouts (ui/menus.py, ui/readouts.py): what is in them, and when."""
import dataclasses
from types import SimpleNamespace

import pytest

from particle_mesh.number_text import format_number
from particle_mesh.physics.scene_table import SCENES
from particle_mesh.physics.strokes import Stroke, disk_limit
from particle_mesh.ui.commands import COMMANDS
from particle_mesh.ui.image_loader import SourceImage
from particle_mesh.ui.kit.icons import ICONS
from particle_mesh.ui.menus import MORE_MENU, PICTURE_MENU
from particle_mesh.ui.pictures import Pictures
from particle_mesh.ui.readouts import NOTES, READOUTS, brush_count, stamp
from support import TEST_SETTINGS, make_session


def _rows(menu, session):
    """{title: rows}. Every row is a command that there is, or an action that is complete."""
    groups = {group.title: group.rows(session) for group in menu}
    for rows in groups.values():
        for row in rows:
            if isinstance(row, str):
                assert row in COMMANDS
            else:
                assert row.id and row.label and row.help and row.enabled() and (row.icon is None or row.icon in ICONS)
    assert len(groups) == len(menu)
    return groups


def test_the_menu_of_the_pictures(make_engine):
    files, chosen = ["a.png"], []
    session = make_session(make_engine(0), pictures=Pictures(scan=lambda folder: list(files)))
    session.pictures.choose = chosen.append
    session.pictures.image = SourceImage("c.png", "C:/x/c.png", None, 0.5)
    files.append("b.png")                               # it is there when the menu opens the next time
    first, *rows = _rows(PICTURE_MENU, session)["Pictures"]
    assert first == "image.browse" and [row.label for row in rows] == ["c.png", "a.png", "b.png"]
    assert [row.active() for row in rows] == [True, False, False]
    rows[0].run()
    rows[2].run()
    assert chosen[0] == "C:/x/c.png" and chosen[1].endswith("b.png")


def test_every_scene_has_a_picture_of_its_own():
    assert all(scene.label and scene.help and scene.icon in ICONS for scene in SCENES.values())
    assert len({scene.icon for scene in SCENES.values()}) == len(SCENES)


def test_the_other_menu(make_engine):
    session = make_session(make_engine(0))
    groups = _rows(MORE_MENU, session)
    assert [(row.label, row.active()) for row in groups["Frame rate"]] == [
        ("At most 120 FPS", True), ("At most 240 FPS", False), ("No limit", False)]
    groups["Frame rate"][2].run()
    assert session.controls.fps_cap == 0.0
    assert [row.active() for row in _rows(MORE_MENU, session)["Frame rate"]] == [False, False, True]
    assert groups[""] == ["start.keep", "settings.reset", "reset_view", "quit"]
    assert groups["File"] == ["save", "save_as", "open", "picture.scene", "picture.window"]


# ---- readouts

def _session(**state):
    """A session of numbers only. state: those that differ, by the last part of their name."""
    values = {"live_count": 1234567, "sim_time": 12.345, "has_field": True, "sound_speed": (0.0, 0.0), "active": False,
              "crowded": False, "value": 1, "fps": 100.0, "speed": 1.0, "time_scale": 1.0, "fps_cap": 120.0,
              "label": "Particle mesh", "sigma": 40.0, "cell": TEST_SETTINGS.grid.cell_size, "too_large": "", "left": 0,
              "measured": True, "step_dt": 1.0 / 120.0, "walls": False, "least": 0.0, **state}
    engine = SimpleNamespace(
        live_count=values["live_count"], capacity=lambda: 10 ** 8, sim_time=values["sim_time"], physics_multiplier=2,
        solver=SimpleNamespace(has_field=values["has_field"], has_gas=values["has_field"], label=values["label"],
                               sound_speed=values["sound_speed"]),
        grid=dataclasses.replace(TEST_SETTINGS.grid, cell_size=values["cell"]), sigma=values["sigma"],
        pressure=SimpleNamespace(active=values["active"]),
        shows_field=values["has_field"], has_gas=values["has_field"],
        potential=SimpleNamespace(crowded=values["crowded"], lattice=values["crowded"], near=False, label="Atoms"),
        crowding=SimpleNamespace(value=values["value"]),
        walls=values["walls"], box_size=500.0, box=SimpleNamespace(least=lambda engine: values["least"]),
        editor=SimpleNamespace(crystal_spacing=45.0, lays_squares=False))
    return SimpleNamespace(engine=engine, fps=values["fps"], speed=values["speed"], settings=TEST_SETTINGS,
                           step_dt=values["step_dt"],
                           step_guard=SimpleNamespace(too_large=values["too_large"]),
                           conservation=SimpleNamespace(energy_text="+0.12 %", momentum_text="friction changes it",
                                                        left=values["left"], latest=values["measured"]),
                           controls=SimpleNamespace(fps_cap=values["fps_cap"], radius=150.0, shape="disk"),
                           param=lambda key: values[key],
                           renderer=SimpleNamespace(picture=TEST_SETTINGS.view), camera=SimpleNamespace(zoom=1.0))


# (readout, state in which it speaks, what it says, state in which it does not: None if it always does)
CASES = [
    ("particles", {}, "1,234,567 of 100,000,000", None),
    ("count", {}, "1.23 M", None),
    ("room", {}, "of 100 M", None),
    ("solver", {}, "Particle mesh", None),
    ("solver", {"label": "Exact forces"}, "Exact forces", None),
    ("frame_rate", {}, "100.0 FPS (at most 120)", {"fps": 0.0}),
    ("frame_rate", {"fps_cap": 0.0}, "100.0 FPS (no limit)", {"fps": 0.0}),
    ("frame_time", {}, "10.0 ms", {"fps": 0.0}),
    ("time_step", {}, "1/120 s", None),
    ("time_step", {"time_scale": 2.0}, "1/120 s x 2", None),
    ("time_scale", {"speed": 0.96}, "1x", None),
    ("time_scale", {"speed": 0.0}, "1x", None),
    ("time_scale", {"time_scale": 2.0, "speed": 1.0}, "2x, 1x at this frame rate", None),
    ("sim_time", {}, "12.35 s", None),
    ("mesh", {}, "2048 x 2048, cell 4 (x2)", {"has_field": False}),
    ("picture", {}, "2880 x 1800 (x1)", None),
    ("energy", {}, "+0.12 %", {"live_count": 0}),
    ("momentum", {}, "friction changes it", {"live_count": 0}),
    ("left", {"left": 12345}, "12,345", {"measured": None}),
    ("crowding", {"crowded": True, "value": 190}, "Too crowded: force divided by 190. Erase some", {"crowded": True}),
    ("springs", {"time_scale": 10.0, "step_dt": 5.7 / 120.0}, "Time runs at most 5.7x with these springs",
     {"time_scale": 2.0, "step_dt": 2.0 / 120.0}),
    ("box", {"walls": True, "least": 864.4}, "Full: it gets no smaller than 864 units", {"walls": True, "least": 499.0}),
    ("box", {"walls": True, "least": 864.4}, None, {"least": 864.4}),
    ("crowding", {"crowded": True, "value": 190}, None, {"crowded": True, "value": 190, "live_count": 0}),
    ("sound_speed", {"active": True, "sound_speed": (30.0, 80.0)}, "Limited by the time step: 30 of 80 units/s",
     {"sound_speed": (30.0, 80.0)}),
    ("sound_speed", {"active": True, "sound_speed": (30.0, 80.0)}, None, {"has_field": False, "active": True}),
    ("atoms", {"crowded": True, "sigma": 40.0}, "Coarse mesh heats atoms: size 80 or more", {"crowded": True, "sigma": 80.0}),
    ("atoms", {"crowded": True, "cell": 16.0}, "Coarse mesh heats atoms: use smaller cells", {"cell": 16.0}),
    ("atoms", {"crowded": True, "cell": 0.5, "sigma": 9.0}, "Coarse mesh heats atoms: size 10 or more",
     {"crowded": True, "has_field": False}),
    ("step", {"too_large": "Too long"}, "Too long", {}),
    ("stamp", {"has_field": False}, None, {}),
    ("stamp", {"crowded": True}, None, {}),
]


@pytest.mark.parametrize("key,shown,text,hidden", CASES)
def test_a_readout(key, shown, text, hidden, monkeypatch):
    monkeypatch.setattr("particle_mesh.ui.readouts.disk_limit", lambda engine: None if engine.solver.has_field else 5000)
    readout, = [readout for readout in READOUTS if readout.key == key]
    said = readout.text(_session(**shown))
    assert said and (text is None or said == text)
    assert hidden is None or readout.text(_session(**hidden)) == ""


def test_the_brush_says_what_nbody_takes(make_engine):
    """The slider for the density goes far beyond it."""
    engine = make_engine(100, "nbody")
    limit, session = disk_limit(engine), make_session(engine)
    session.controls.radius, session.controls.spawn_density = 1000.0, 2.0
    assert limit == engine.capacity() // 20 and Stroke(engine, 100.0, 10 ** 6).count_per_disk == limit
    assert stamp(session) == f"N-body: a stamp has at most {limit:,} particles"
    assert brush_count(session) == f"{format_number(limit)} particles"
    engine = make_engine(100)
    session = make_session(engine)
    session.controls.radius, session.controls.spawn_density = 1000.0, 2.0
    assert disk_limit(engine) is None and Stroke(engine, 100.0, 10 ** 6).count_per_disk == 10 ** 6
    assert stamp(session) == "" and brush_count(session) == "6.28 M particles"
    session.controls.radius = 0.1
    assert brush_count(session) == "1 particle"


def test_the_table_of_readouts_is_complete():
    keys = [readout.key for readout in READOUTS]
    assert len(set(keys)) == len(keys) and set(keys) == {case[0] for case in CASES}
    for readout in READOUTS:
        assert readout.label and readout.help and readout.group in ("Now", "Limits") and 0.0 < readout.every <= 1.0
        assert readout.level(_session()) in ("info", "warning")
    assert {key for keys_ in NOTES.values() for key in keys_} <= set(keys)
