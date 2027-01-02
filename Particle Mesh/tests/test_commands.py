"""The tables of commands and keys: complete, without clashes, and every command works in both solvers."""
import copy
import dataclasses
import pathlib

import pytest

from fakes import FakeEngine
from particle_mesh.params import PARAMS
from particle_mesh.render import color_modes
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.ui import commands, keymap, tools
from particle_mesh.ui.adapters import CommandAction
from particle_mesh.ui.commands import COMMANDS
from particle_mesh.ui.input import GGUI_KEYS
from particle_mesh.ui.keymap import GESTURES, KEYMAP, Chord
from particle_mesh.ui.kit.events import KeyPress
from particle_mesh.ui.scale import fitting_scale
from particle_mesh.ui.win32 import KEY_NAMES
from support import TEST_SETTINGS, make_session


@pytest.fixture
def session(request, make_engine):
    """A real session, with the solver that the test is parametrised with."""
    engine = make_engine(500, request.param)
    engine.precompute_kernel()
    return make_session(engine, palettes=Palettes(engine.device),
                        renderer=MeshRenderer(engine.kernels, TEST_SETTINGS))


BOTH = pytest.mark.parametrize("session", ["pm", "nbody"], indirect=True)


# ---- the tables

# Commands whose keys GGUI does not know. Without the window hook they have their widgets
HOOK_ONLY = {*(f"tool.{key}" for key in tools.TOOLS), "ui_scale.larger", "ui_scale.smaller", "ui_scale.reset",
             "picture.scene", "picture.window"}


def test_every_command_is_complete():
    for id_, command in COMMANDS.items():
        assert command.id == id_ and command.label and command.group and command.help and command.refusal, id_
    labels = [command.label for command in COMMANDS.values()]
    assert len(set(labels)) == len(labels)              # what a message or a tooltip says has to be clear


def test_every_key_means_one_thing():
    chords = [chord for chord, _ in KEYMAP]
    assert len(set(chords)) == len(chords)
    assert {id_ for _, id_ in KEYMAP} <= set(COMMANDS)
    names = {*KEY_NAMES.values(), "?"}
    assert all(chord.key in names for chord in chords)
    assert all(id_.startswith("tool.") for chord, id_ in KEYMAP if chord.key.isdigit() and not chord.ctrl)


def test_every_command_has_a_key_that_ggui_reports():
    """Without the window hook the others do nothing."""
    reachable = {id_ for chord, id_ in KEYMAP if chord.key in GGUI_KEYS.values()}
    assert reachable == {id_ for _, id_ in KEYMAP} - HOOK_ONLY


def test_keys_that_are_held_run_a_command_once():
    assert keymap.command_for(KeyPress("f")) == "arrows"
    assert keymap.command_for(KeyPress("f", repeat=True)) is None
    assert keymap.command_for(KeyPress("f", shift=True)) is None


def test_the_help_lists_everything_once():
    groups = keymap.help_groups()
    assert list(groups) == ["Mouse", "Time", "Tools", "Edit", "File", "View", "Program"] and groups["Mouse"] == list(GESTURES)
    assert ("Esc", "Cancel or close") in groups["Program"] and ("Ctrl+Q", "Quit") in groups["Program"]
    assert ("F1, H, ?", "Keys and mouse") in groups["Program"] and ("1", "Paint") in groups["Tools"]
    lines = [line for rows in groups.values() for line in rows]
    assert len(set(lines)) == len(lines) == len(GESTURES) + len({id_ for _, id_ in KEYMAP})
    assert keymap.chord_text(Chord("z", ctrl=True, shift=True)) == "Ctrl+Shift+Z"
    assert keymap.chord_text(Chord("plus", shift=True)) == "+" and keymap.shortcut("zoom_in") == ""


def test_the_readme_lists_the_same_keys():
    readme = (pathlib.Path(__file__).parents[2] / "README.md").read_text(encoding="utf-8")
    for rows in keymap.help_groups().values():
        for keys, what in rows:
            assert f"| {keys} | **{what}**" in readme


# ---- running them

def _state(session):
    """Everything a command may change, except on the screen."""
    engine = session.engine
    return copy.deepcopy((
        session.controls, session.view, session.playback, session.quit, engine.potential_type, engine.pressure_model,
        engine.uniform_spawn, (session.camera.cam_x, session.camera.cam_y, session.camera.zoom), session.notices.current,
        engine.num_active))


@BOTH
def test_every_command_does_or_says_something(session):
    for id_, command in COMMANDS.items():
        was_on = command.active is not None and command.active(session)
        before = _state(session)
        commands.run(session, id_)
        if session.sight._extent is not None:                 # of "fit", which speaks up once it knows where to go
            session.sight._extent.wait()
            session.sight.move(0.0)
        assert was_on or _state(session) != before, id_
        assert command.active is None or type(command.active(session)) is bool, id_
        session.notices._kept.clear()


@pytest.mark.parametrize("session", ["nbody"], indirect=True)
def test_what_cannot_be_run_says_why(session):
    commands.run(session, "view_potential")
    assert not session.view.show_potential
    assert session.notices.current.text == "Potential: only with the mesh solver"
    commands.run(session, "charge.minus")
    assert session.notices.current.text == "Charge: -: only with charges (Coulomb)"
    assert session.controls.brush_charge == "+"


@pytest.mark.parametrize("session", ["pm"], indirect=True)
def test_another_force_does_not_close_the_potential_view(session):
    """Not even if the colours, which are not to be seen, stood for charges that are gone."""
    def run(id_):
        commands.run(session, id_)
        session.finish_change()             # without the frames in which the field of a force is made
    for id_ in ("potential.coulomb", "color.charge", "view_potential", "potential.gravity"):
        run(id_)
    assert session.view.show_potential and session.view.color_by == "auto"
    assert not any("density" in notice.text for notice in session.notices.showing)
    for id_ in ("undo", "color.charge", "view_potential", "redo"):
        run(id_)
    assert session.view.show_potential and session.view.color_by == "auto"
    for id_ in ("undo", "color.charge", "potential.gravity"):       # with the particles to be seen it says so
        run(id_)
    assert session.notices.current.text == "Colours show the density (automatic)"


@pytest.mark.parametrize("session", ["pm"], indirect=True)
def test_the_table_of_colours_says_which_mode_is_possible(session, monkeypatch):
    """Whatever the reason is that a force has one or not: color_modes.in_use knows it, and nobody else."""
    usual = color_modes.in_use
    session.sight.color_by("spread")
    session.sight.check()
    assert session.view.color_by == "spread"
    monkeypatch.setattr(color_modes, "in_use", lambda choice, *rest: usual("auto" if choice == "spread" else choice, *rest))
    assert not COMMANDS["color.spread"].enabled(session) and COMMANDS["color.speed"].enabled(session)
    session.sight.check()
    assert session.view.color_by == "auto" and session.notices.current.text == "Colours show the density (automatic)"
    seen = set()
    for _ in range(2 * len(color_modes.MODES)):
        commands.run(session, "color_by_next")
        seen.add(session.view.color_by)
    assert seen == {"auto", *color_modes.MODES} - {"spread", "charge", "body"}


@BOTH
def test_the_session_reaches_every_parameter(session):
    for key, spec in PARAMS.items():
        session.set_param(key, spec.from_unit(0.3))
        assert session.param(key) == spec.from_unit(0.3), key
        session.set_param(key, spec.high + 1.0)
        assert session.param(key) == spec.high, key


def test_the_size_of_the_interface_goes_in_steps_of_ten_percent():
    session = make_session(FakeEngine(), settings=dataclasses.replace(TEST_SETTINGS, width=3840, height=2160, ui_scale=0.96))
    controls = session.controls
    assert controls.ui_scale == 0.96
    for id_, scale in (("larger", 1.0), ("larger", 1.1), ("smaller", 1.0), ("smaller", 0.9), ("smaller", 0.8), ("smaller", 0.75)):
        commands.run(session, f"ui_scale.{id_}")
        assert controls.ui_scale == pytest.approx(scale)
        assert session.notices.current.text == f"Interface size: {scale:.0%}"
    commands.run(session, "ui_scale.smaller")
    assert session.notices.current.text.endswith("it is as small as it can be") and controls.ui_scale == 0.75
    commands.run(session, "ui_scale.reset")
    assert controls.ui_scale == 0.96 and "config" not in session.notices.current.text
    for _ in range(20):
        commands.run(session, "ui_scale.larger")
    assert controls.ui_scale == 2.0
    small = make_session(FakeEngine(), settings=dataclasses.replace(TEST_SETTINGS, width=1280, height=720))
    for _ in range(4):
        commands.run(small, "ui_scale.larger")
    assert small.controls.ui_scale == pytest.approx(1.2) and "no room" in small.notices.current.text


def test_a_smaller_size_is_seen_at_once():
    """config.json may ask for more than the window has room for. The next step begins with what is on the screen."""
    def window(width, height, scale):
        return make_session(FakeEngine(), settings=dataclasses.replace(TEST_SETTINGS, width=width, height=height, ui_scale=scale))
    session = window(1920, 1080, 2.0)
    assert fitting_scale(1920, 1080, 1.8) == fitting_scale(1920, 1080, 2.0) > fitting_scale(1920, 1080, 1.7)
    commands.run(session, "ui_scale.smaller")
    assert session.controls.ui_scale == pytest.approx(1.7) and "170%" in session.notices.current.text
    commands.run(session, "ui_scale.larger")
    assert session.controls.ui_scale == pytest.approx(1.8)
    tiny = window(548, 480, 1.0)
    commands.run(tiny, "ui_scale.smaller")
    assert tiny.controls.ui_scale == 1.0 and "too small" in tiny.notices.current.text


def test_undo_says_if_it_is_turned_off():
    for memory, why in ((100.0, "nothing to undo"), (0.0, "turned off in the configuration file")):
        session = make_session(FakeEngine(), settings=dataclasses.replace(TEST_SETTINGS, undo_memory_mb=memory))
        commands.run(session, "undo")
        assert why in session.notices.current.text and why in CommandAction(session, "undo").help.replace("Nothing", "nothing")
