"""The tables of commands and keys: complete, without clashes, and every command works in both solvers."""
import ast
import copy
import inspect
import pathlib
import re

import pytest

from fakes import FakeImGui
from particle_mesh.params import PARAMS
from particle_mesh.physics import registry
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.ui import commands, keymap, panel, tools
from particle_mesh.ui.commands import COMMANDS
from particle_mesh.ui.input import GGUI_KEYS
from particle_mesh.ui.keymap import GESTURES, KEYMAP, Chord
from particle_mesh.ui.kit.events import KeyPress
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
HOOK_ONLY = {f"tool.{key}" for key in tools.TOOLS}


def test_every_command_is_complete():
    for id_, command in COMMANDS.items():
        assert command.id == id_ and command.label and command.group and command.help and command.refusal, id_
    labels = [command.label for command in COMMANDS.values()]
    assert len(set(labels)) == len(labels)              # ImGui tells its widgets apart by them
    assert not any("#" in label for label in labels)


def test_every_key_means_one_thing():
    chords = [chord for chord, _ in KEYMAP]
    assert len(set(chords)) == len(chords)
    assert {id_ for _, id_ in KEYMAP} <= set(COMMANDS)
    names = {*KEY_NAMES.values(), "?"}
    assert all(chord.key in names for chord in chords)
    assert all(id_.startswith("tool.") for chord, id_ in KEYMAP if chord.key.isdigit())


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
    assert list(groups) == ["Mouse", "Tools", "Time", "Edit", "View", "Program"] and groups["Mouse"] == list(GESTURES)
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
        if session._extent is not None:                 # of "fit", which speaks up once it knows where to go
            session._extent.wait()
            session.move_camera(0.0)
        assert was_on or _state(session) != before, id_
        assert command.active is None or type(command.active(session)) is bool, id_
        session.notices._kept.clear()


@pytest.mark.parametrize("session", ["nbody"], indirect=True)
def test_what_cannot_be_run_says_why(session):
    commands.run(session, "view_potential")
    assert not session.view.show_potential
    assert session.notices.current.text == "Potential: only with the mesh solver"
    commands.run(session, "charge.minus")
    assert session.notices.current.text == "Paint: -: only with charges (Coulomb)"
    assert session.controls.brush_charge == "+"


@pytest.mark.parametrize("session", ["pm"], indirect=True)
def test_another_force_does_not_close_the_potential_view(session):
    """Not even if the colours, which are not to be seen, stood for charges that are gone."""
    for id_ in ("potential.coulomb", "color.charge", "view_potential", "potential.gravity"):
        commands.run(session, id_)
    assert session.view.show_potential and session.view.color_by == "auto"
    assert "density" not in session.notices.current.text
    commands.run(session, "undo")
    commands.run(session, "color.charge")
    commands.run(session, "view_potential")
    commands.run(session, "redo")
    assert session.view.show_potential and session.view.color_by == "auto"
    commands.run(session, "undo")
    commands.run(session, "color.charge")
    commands.run(session, "potential.gravity")          # with the particles to be seen it says so
    assert session.notices.current.text == "Colours show the density (automatic)"


@BOTH
def test_the_session_reaches_every_parameter(session):
    for key, spec in PARAMS.items():
        session.set_param(key, spec.from_unit(0.3))
        assert session.param(key) == spec.from_unit(0.3), key
        session.set_param(key, spec.high + 1.0)
        assert session.param(key) == spec.high, key


# ---- the panel

class RecordingGui(FakeImGui):
    """Counts widgets, and notes every label that is used twice in a frame."""

    def __init__(self):
        super().__init__({})
        self.labels = []

    def button(self, label):
        self.labels.append(label)
        return False

    def checkbox(self, label, value):
        self.labels.append(label)
        assert type(value) is bool
        return value

    def slider_float(self, label, value, lo, hi):
        self.labels.append(label.split("###")[-1])
        return super().slider_float(label, value, lo, hi)


@BOTH
def test_every_section_draws_and_everything_is_somewhere(session):
    """In some state of the panel there is a widget for every parameter of the engine and every choice."""
    engine, seen = session.engine, set()
    for potential in registry.POTENTIALS:
        for model in registry.GAS_MODELS:
            engine.potential_type, engine.pressure_model = potential, model
            gui = RecordingGui()
            panel.Panel().render(gui, session)
            assert len(set(gui.labels)) == len(gui.labels)
            seen |= set(gui.labels)
    if engine.solver.has_field:
        assert set(PARAMS) <= seen
        assert {command.label for command in COMMANDS.values()} - seen == {
            "Show the panels", "Cancel or close", "Previous colours", "Next colours", "Next colour mode"}
    for section in panel.SECTIONS:
        gui = RecordingGui()
        if section.visible(session):
            section.draw(gui, session)
            assert gui.labels or gui.texts, section.title


# What the panel may call on the parts of a session, because it changes nothing
READING = {"engine.capacity"}


def test_the_panel_holds_no_logic():
    """It sets nothing itself, not even through the images, and knows no potential by its name; its sections stay small."""
    tree = ast.parse(inspect.getsource(panel))
    for node in ast.walk(tree):
        if isinstance(node, ast.Attribute | ast.Subscript) and isinstance(node.ctx, ast.Store):
            assert ast.unparse(node) == "self.sections"
        if isinstance(node, ast.Call):
            called = ast.unparse(node.func)
            assert not re.search(r"\b(engine|controls|view|camera|images|playback|history)\.\w+$", called) or called in READING
        if isinstance(node, ast.Constant):
            assert node.value not in registry.POTENTIALS and node.value not in registry.GAS_MODELS, node.value
        if isinstance(node, ast.ClassDef):
            assert node.end_lineno - node.lineno < 40, node.name
