"""What the app remembers of its settings (ui/user_file.py)."""
import builtins
import dataclasses
import json
import os

import pytest

from particle_mesh.app import build_app
from particle_mesh.ui import commands
from particle_mesh.ui.user_file import WRITE_AFTER, Entry, UserFile
from test_injection import SMALL, FakeWindow

CHOSEN = {"ui_scale": 1.3, "palette": "Ice", "color_by": "speed", "fps_cap": 0.0, "brush_radius": 77.0, "tool_strength": 2.0,
          "scene_count": 4_000_000, "grab": "calm", "let_go": "rest"}


@pytest.fixture
def start(tmp_path):
    """Starts the app with the file in the folder of the test, and a clock that only moves when told to."""
    def start(name="settings.json", **settings):
        app = build_app(dataclasses.replace(SMALL, **settings), window_factory=FakeWindow, warm_up=False,
                        user_file=UserFile(str(tmp_path / name)) if name else None)
        app.time = 0.0
        app.session.clock = lambda: app.time
        return app
    return start


def choose(app):
    for key, value in CHOSEN.items():
        app.session.edits.apply(key, value)


def leave(app):
    """As App.run ends."""
    app.memory.update(app.app_ui.inspector)
    app.memory.write()
    app.session.store.finish(app.session)


def values(app):
    return {key: app.session.edits.read(key) for key in CHOSEN}


def entries(tmp_path):
    return json.loads((tmp_path / "settings.json").read_text())["settings"]


def kept(tmp_path):
    return {key: entry["value"] for key, entry in entries(tmp_path).items()}


def test_the_next_start_has_what_was_chosen(start, tmp_path):
    first = start()
    folded = set(first.app_ui.inspector.folded)
    choose(first)
    first.app_ui.inspector.toggle("look")
    leave(first)
    assert set(kept(tmp_path)) == {*CHOSEN, "folded"} and os.listdir(tmp_path) == ["settings.json"]
    second = start()
    assert values(second) == CHOSEN and second.app_ui.inspector.folded == folded ^ {"look"}
    assert not second.session.can_undo and "last time" not in second.session.notices.current.text
    leave(second)
    assert set(kept(tmp_path)) == {*CHOSEN, "folded"}


def test_sections_that_an_older_version_did_not_have_stay_as_they_are(start, tmp_path):
    usual = set(start(None).app_ui.inspector.folded)
    assert "boundary" in usual
    old = sorted(usual - {"boundary"})
    (tmp_path / "settings.json").write_text(json.dumps({"version": 1, "settings": {
        "folded": {"value": sorted({*old, "look"}), "replaces": old}}}))
    assert start().app_ui.inspector.folded == usual | {"look"}


def test_without_a_file_nothing_is_read_or_written(start, tmp_path, monkeypatch):
    def nobody(*args):
        raise AssertionError("somebody uses the file of the user")
    monkeypatch.setattr(UserFile, "load", nobody)
    monkeypatch.setattr(UserFile, "save", nobody)
    monkeypatch.setenv("PPS_USER_FILE", str(tmp_path / "x.json"))
    real, opened = builtins.open, []
    monkeypatch.setattr(builtins, "open", lambda path, *args, **more: opened.append(str(path)) or real(path, *args, **more))
    app = start(name=None)
    app.window.running = True
    app.reader.read = None
    frames = []

    def frame():
        frames.append(1)
        app.session.edits.apply("palette", "Ice")
        app.session.look_for_answers()
        app.window.running = len(frames) < 5
    app.frame = frame
    app.run()
    assert app.memory is None and len(frames) == 5 and not os.listdir(tmp_path)
    assert not [path for path in opened if "json" in path]


def test_an_edited_configuration_wins(start, tmp_path):
    first = start()
    choose(first)
    leave(first)
    second = start(ui_scale=0.9, fps_cap=60.0)
    assert values(second) == {**CHOSEN, "ui_scale": 0.9, "fps_cap": 60.0}
    second.session.edits.apply("tool_strength", 3.0)
    leave(second)
    assert set(kept(tmp_path)) == {*CHOSEN} - {"ui_scale", "fps_cap"}


def test_it_is_written_a_little_after_the_last_change(start, tmp_path):
    app = start()

    def frame(seconds):
        app.time += seconds
        app.memory.update(app.app_ui.inspector)
        app.session.store.finish(app.session)
        return (tmp_path / "settings.json").exists() and kept(tmp_path)
    assert frame(10.0) is False                 # nothing has changed
    app.session.set_param("tool_strength", 2.0)
    assert frame(0.1) is False
    app.session.set_param("tool_strength", 3.0)
    assert frame(WRITE_AFTER - 0.1) is False and frame(WRITE_AFTER - 0.1) is False
    assert frame(0.2) == {"tool_strength": 3.0}
    assert app.session.edits.reset()
    frame(0.0)
    assert frame(WRITE_AFTER) == {}
    app.session.undo()
    frame(0.0)
    assert frame(WRITE_AFTER) == {"tool_strength": 3.0}


def test_the_colours_of_a_scene_are_not_those_of_the_user(start, tmp_path):
    app = start(max_particles=20_000)
    app.session.edits.apply("color_by", "spread")
    app.memory.update(app.app_ui.inspector)
    app.session.load_scene("rain", 3000)        # it has its own
    assert app.session.edits.read("palette") == "Ice" and app.view.color_by == "speed"
    leave(app)
    assert kept(tmp_path) == {"color_by": "spread"}
    app.session.edits.apply("palette", next(name for name in app.palettes.names
                                            if name not in ("Ice", app.session.edits.usual()["palette"])))
    leave(app)
    assert set(kept(tmp_path)) == {"color_by", "palette"}


@pytest.mark.parametrize("text", ["", "{", "[]", '{"settings": 3}', '{"settings": {"palette": 1}}', "[" * 60_000, "\x00" * 99,
                                  '{"settings": {"palette": {"value": "Ice"}}}'], ids=range(8))
def test_a_damaged_file_is_said_once_and_replaced(start, tmp_path, text):
    (tmp_path / "settings.json").write_text(text)
    app = start()
    assert "cannot be read, so they are the usual ones" in " ".join(n.text for n in app.session.notices.showing)
    assert values(app)["ui_scale"] == SMALL.ui_scale
    app.session.edits.apply("ui_scale", 1.2)
    leave(app)
    assert entries(tmp_path) == {"ui_scale": {"value": 1.2, "replaces": 1.0}}


WRONG = {"ui_scale": (99.0, "1", None, True, float("nan")), "palette": ("?", 3, ["x"]), "color_by": ("?", 1.0),
         "fps_cap": (0.001, "x", -1.0), "brush_radius": ("x", 10 ** 400, float("inf")), "scene_count": (17, 4e6, "x"),
         "grab": ("?", 1), "let_go": ("?", [1]),
         "folded": ("look", 3, [1])}


def test_values_that_make_no_sense_are_named(start, tmp_path):
    first = start()
    usual, file = values(first), UserFile(str(tmp_path / "settings.json"))
    for k in range(5):
        file.save({key: Entry(wrong[k % len(wrong)], first.memory._usual[key]) for key, wrong in WRONG.items()} | {
            "of the future": Entry(1, 2), "tool_strength": Entry(1e9, first.memory._usual["tool_strength"])})
        app = start()
        said = [notice.text for notice in app.session.notices.showing if "make no sense" in notice.text]
        assert len(said) == 1 and said[0].count(",") == len(WRONG), said
        assert values(app) == {**usual, "tool_strength": app.session.settings.param("tool_strength").high}


def test_a_folder_that_cannot_be_written_to(start, tmp_path):
    (tmp_path / "file").write_text("")
    app = start(name="file/settings.json")
    app.session.edits.apply("ui_scale", 1.2)
    leave(app)
    assert "The settings are not kept for the next time" in app.session.notices.current.text


def test_two_copies_of_the_program_keep_what_either_has_changed(start, tmp_path):
    one, two = start(), start()
    one.session.edits.apply("palette", "Ice")
    leave(one)
    two.session.set_param("brush_radius", 77.0)
    leave(two)
    assert kept(tmp_path) == {"palette": "Ice", "brush_radius": 77.0}
    one.session.edits.apply("palette", one.session.edits.usual()["palette"])
    leave(one)
    assert kept(tmp_path) == {"brush_radius": 77.0}


def test_what_makes_no_sense_is_only_said_once(start, tmp_path):
    usual = start().memory._usual
    for text in (None, "{"):
        UserFile(str(tmp_path / "settings.json")).save({"fps_cap": Entry(333.0, usual["fps_cap"]),
                                                        "tool_strength": Entry(2.0, usual["tool_strength"])})
        if text:
            (tmp_path / "settings.json").write_text(text)
        app = start()
        said = app.session.notices.showing[0].text
        assert "make no sense" in said or "cannot be read" in said
        app.memory.update(app.app_ui.inspector)             # one frame
        app.session.store.finish(app.session)
        assert kept(tmp_path) == ({} if text else {"tool_strength": 2.0})
        assert not any("last time" in notice.text for notice in start().session.notices.showing)


def test_a_file_that_is_in_use_is_tried_again_and_never_replaced(start, tmp_path, monkeypatch):
    first = start()
    choose(first)
    leave(first)
    real = builtins.open

    def refuse(path, *args, **options):
        if str(path).endswith("settings.json"):
            raise PermissionError("in use")
        return real(path, *args, **options)
    monkeypatch.setattr(builtins, "open", refuse)
    app = start()
    assert "cannot be read" in app.session.notices.showing[0].text
    app.session.edits.apply("ui_scale", 0.8)
    leave(app)
    assert "not kept for the next time" in app.session.notices.current.text
    monkeypatch.setattr(builtins, "open", real)
    assert kept(tmp_path) == CHOSEN
    leave(app)
    assert kept(tmp_path) == {**CHOSEN, "ui_scale": 0.8}


def test_colours_that_the_start_scene_does_not_have(start, tmp_path):
    """"Blob" was chosen with springs, and the next start has gravity. V ended the program then."""
    first = start()
    first.session.edits.apply("color_by", "body")
    leave(first)
    assert kept(tmp_path) == {"color_by": "body"}
    session = start().session
    assert session.view.color_by == "auto" and not any("Colours" in notice.text for notice in session.notices.showing)
    session.view.color_by = "body"              # however it may come to that
    commands.run(session, "color_by_next")
    assert session.view.color_by not in ("auto", "body")
