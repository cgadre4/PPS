"""Saving, opening and pictures as the app does them (ui/store.py): in a thread, while the frames go on. What a file holds and
what is done with a broken one: test_state_io."""
import json
import os
import re
import shutil
import threading
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from PIL import Image

from particle_mesh import app as A
from particle_mesh.app import build_app
from particle_mesh.physics import state_io
from particle_mesh.physics.pins import Pin
from particle_mesh.physics.state_io import StateError
from particle_mesh.render.palettes import Palettes
from particle_mesh.render.screenshot import Shot, write_png
from particle_mesh.ui import commands, store
from particle_mesh.ui.dialogs import Dialogs
from particle_mesh.ui.kit.events import PointerState
from particle_mesh.ui.router import Input
from support import DEVICE, WORLD_H, WORLD_W, add_disk, make_session
from test_injection import SMALL, FakeWindow

DT = 1.0 / 120.0
CX, CY = WORLD_W / 2, WORLD_H / 2


@pytest.fixture(scope="module")
def palettes():
    return Palettes(DEVICE)


@pytest.fixture
def session(make_engine, palettes):
    def make(n=3000, solver="pm", most=25_000, **options):
        return make_session(make_engine(n, solver, nbody_max_particles=most), palettes=palettes, **options)
    return make


def frame(session, steps=True):
    session.look_for_answers()
    if steps and not session.playback.paused:
        session.engine.step(DT)
    else:
        session.engine.refresh(DT)
    change, session.controls.resolution.solver = session.controls.resolution.solver, None
    if change:                                  # as App._change_resolution does in the next frame
        change()


def frames(session, until=None, steps=True, most=30.0):
    """Frames until nothing is left to do."""
    until = until or (lambda: not session.store.busy and not session.pending.waits and not session.store._waits)
    end = time.perf_counter() + most
    while not until():
        assert time.perf_counter() < end, session.store.busy
        frame(session, steps)


def said(session):
    return " | ".join(notice.text for notice in session.notices.showing)


def particles(engine):
    engine.settle()
    return [t[:engine.num_active].cpu().numpy() for t in (engine.pos, engine.vel, engine.masses)]


def save(session, path, **options):
    session.store.save(session, str(path))
    frames(session, **options)
    assert "Saved as" in said(session), said(session)


def test_a_scene_comes_back_as_it_was(session, tmp_path):
    path, one = str(tmp_path / "scene.npz"), session()
    engine, view = one.engine, one.view
    engine.set_pressure_model("polytropic")
    for key, value in (("gravity", 1.25), ("gravity_range", 700.0), ("polytropic_gamma", 1.4), ("friction", 0.2),
                       ("exposure", 1.5), ("contrast", 0.75), ("dot_size", 7.0), ("time_scale", 0.5)):
        one.set_param(key, value)
    one.pin(CX + 50.0, CY - 20.0, 1234.0)
    view.palette, view.color_by, view.auto_exposure, view.show_field = 3, "speed", False, True
    one.sight.go_to(CX + 200.0, CY + 100.0, 2.5)
    one.playback.toggle()
    one.record("painting")
    add_disk(engine, CX, CY, 100.0, 500)
    save(one, path)
    assert not one.edited and one.store.path == path and os.listdir(tmp_path) == ["scene.npz"]

    other = session(50)
    other.store.open(other, path)
    frames(other, steps=False)
    assert other.store.path == path and not other.edited and "scene.npz: 3500 particles" in said(other), said(other)
    for mine, theirs in zip(particles(engine), particles(other.engine), strict=True):
        assert np.array_equal(mine, theirs)
    assert other.engine.force_params == engine.force_params and other.engine.pressure == engine.pressure
    assert other.engine.pins.items == (Pin(CX + 50.0, CY - 20.0, 1234.0),) and other.engine.scene == engine.scene
    for key in ("palette", "color_by", "auto_exposure", "exposure", "contrast", "dot_size", "time_scale", "friction"):
        assert other.edits.read(key) == one.edits.read(key), key
    assert other.view.show_field and other.edits.read("camera") == pytest.approx(one.edits.read("camera"))


def test_the_simulation_goes_on_and_the_file_has_the_moment_of_its_beginning(session, tmp_path, monkeypatch):
    """Some particles leave the mesh meanwhile, and those that have done so before are not in the file."""
    monkeypatch.setattr(store, "PIECE", 700)
    one, began, steps = session(), [], []
    one.engine.pos[5, 0], one.engine.vel[5, 0] = 1.0, -1e5
    for _ in range(3):
        one.engine.step(DT)
    begin = one.store._begin

    def watched(*args):
        begin(*args)
        if one.store._pieces and not began:
            began.append([t[:one.engine.num_active].cpu().numpy() for t in (one.engine.pos, one.engine.vel, one.engine.masses)])
            steps.append(one.engine.step_count)
    monkeypatch.setattr(one.store, "_begin", watched)
    save(one, tmp_path / "a.npz")
    assert one.engine.step_count >= steps[0] + 5, "one piece per frame"
    there = (began[0][0] >= 0.0).all(1)
    saved = state_io.read(str(tmp_path / "a.npz"))
    assert len(saved.pos) == there.sum() == 2999
    for mine, theirs in zip(began[0], (saved.pos, saved.vel, saved.masses), strict=True):
        assert np.array_equal(mine[there], theirs)


@pytest.mark.parametrize("paused", [False, True])
def test_a_disk_that_was_painted_in_the_same_frame_turns(session, tmp_path, paused):
    one, other = session(0), session(0)
    if paused:
        one.playback.toggle()
    frame(one)
    add_disk(one.engine, CX, CY, 200.0, 20_000, vel_mult=1.0)
    assert one.engine.orbits.due
    save(one, tmp_path / "a.npz")
    other.store.open(other, str(tmp_path / "a.npz"))
    frames(other, steps=False)
    assert (np.linalg.norm(particles(other.engine)[1], axis=1) > 1.0).mean() > 0.99


def test_a_save_that_the_device_has_no_room_for(session, tmp_path, monkeypatch):
    """It takes one frame, without a copy there."""
    monkeypatch.setattr(store, "PIECE", 700)
    one = session()

    def full():
        raise torch.OutOfMemoryError("no")
    monkeypatch.setattr(one.engine.particles, "save", full)
    one.playback.toggle()
    save(one, tmp_path / "a.npz")
    assert np.array_equal(state_io.read(str(tmp_path / "a.npz")).pos, particles(one.engine)[0])


def test_what_goes_wrong_is_said_and_the_scene_stays_unsaved(session, tmp_path, monkeypatch):
    one = session()
    one.record("painting")
    one.store.save(one, str(tmp_path / "no such folder" / "a.npz"))
    frames(one)
    assert "cannot be saved" in said(one) and one.edited and one.store.path is None
    monkeypatch.setattr(shutil, "disk_usage", lambda folder: SimpleNamespace(free=1.1 * 17 * one.engine.num_active))
    one.store.save(one, str(tmp_path / "a.npz"))
    frames(one)
    assert "Not saved: the file needs 51 kB, and 56 kB are free there" in said(one) and not os.listdir(tmp_path)
    monkeypatch.undo()

    def broken(state, path):
        raise state_io.StateError("It cannot be saved: the disk is gone")
    monkeypatch.setattr(state_io, "write", broken)
    one.store.save(one, str(tmp_path / "a.npz"))
    frames(one)
    assert "the disk is gone" in said(one) and one.edited
    (tmp_path / "b.npz").write_bytes(b"nothing")
    before = particles(one.engine)
    one.playback.toggle()
    one.store.open(one, str(tmp_path / "b.npz"))
    frames(one)
    assert "not a saved simulation" in said(one) and one.edited
    assert all(np.array_equal(a, b) for a, b in zip(before, particles(one.engine), strict=True))


def test_an_edit_during_a_save_is_not_saved(session, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "PIECE", 700)
    one = session()
    one.store.save(one, str(tmp_path / "a.npz"))
    frames(one, lambda: one.store._pieces)
    assert not one.edited
    one.store.save(one)
    assert "Still busy: saving a.npz, " in said(one) and re.search(r"\d %|\d%", said(one))
    one.clear()
    frames(one)
    assert one.edited and len(state_io.read(str(tmp_path / "a.npz")).pos) == 3000


def test_the_program_ends_after_the_file(session, tmp_path, monkeypatch):
    """No frame comes any more that could go on with it."""
    monkeypatch.setattr(store, "PIECE", 700)
    one = session(0)
    add_disk(one.engine, CX, CY, 200.0, 5000, vel_mult=1.0)
    one.store.save(one, str(tmp_path / "a.npz"))
    one.store.finish(one)
    assert len(state_io.read(str(tmp_path / "a.npz")).pos) == 5000
    one.store.finish(one)


def test_the_user_is_asked_for_the_name(session, tmp_path):
    asked, answers = [], [None, str(tmp_path / "mine")]
    one = session(dialogs=Dialogs(open=lambda *request: asked.append(request) or str(tmp_path / "mine.npz"),
                                  save=lambda *request: asked.append(request) or answers.pop(0)))
    one.store.owner = 77
    commands.run(one, "save")
    frames(one)
    assert asked == [(77, "Save the scene", "Scenes", ("*.npz",), "Scene.npz")] and not said(one) and not os.listdir(tmp_path)
    commands.run(one, "save")
    frames(one)
    assert os.listdir(tmp_path) == ["mine.npz"]
    count = len(asked)
    commands.run(one, "save")                           # the same file again, without a question
    frames(one)
    assert len(asked) == count
    commands.run(one, "open")
    frames(one)
    assert asked[-1] == (77, "Open a scene", "Scenes", ("*.npz",)) and one.edits.read("gas") == "none"
    answers.append(None)
    commands.run(one, "save_as")
    frames(one)
    assert asked[-1][-1] == "mine.npz"


def test_no_frame_waits_for_an_answer(session):
    answer = threading.Event()
    one = session(dialogs=Dialogs(open=lambda *_: answer.wait(20.0) and None, save=lambda *_: None))
    one.store.open(one)
    began = time.perf_counter()
    for _ in range(5):
        frame(one)
    assert time.perf_counter() - began < 5.0 and one.store.busy == store.ASKS
    one.store.save(one)
    assert "Still busy: a window asks" in said(one)
    one.store.finish(one)                               # nor does the end of the program
    answer.set()
    frames(one)


# ---- a file is not trusted

def changed(path, **values):
    """The same file with another description."""
    state = state_io.read(path)
    return state._replace(**values)


@pytest.mark.parametrize("key,values,name", [
    ("palette", (99, 1.5, "x", True), "Colours"), ("color_by", ("x", 1.0, "charge2"), "Colour by"),
    ("exposure", ("x", True), "Exposure"), ("auto_exposure", (1.0, "x"), "Automatic exposure"),
    ("zoom", (0.0, -1.0, "x"), "View"), ("x", (1e12, "x", True), "View"), ("y", (-1e12,), "View"),
    ("show_field", (1.0, "x"), "What the picture shows")])
def test_a_view_that_makes_no_sense(session, tmp_path, key, values, name):
    """It is said once, and the present value stays. The rest of the file is used."""
    path, one = str(tmp_path / "a.npz"), session(300)
    save(one, path)
    one.view.palette, one.view.auto_exposure = 2, False
    one.set_param("exposure", 1.0)
    for value in values:
        before = one.view.palette, one.view.color_by, one.edits.read("camera"), one.view.show_field
        place = {"x": 0.0, "y": 0.0, "zoom": 1.0} if key in "xy" else {}
        state_io.write(changed(path, view={**place, key: value}), path)
        one.store.open(one, path)
        frames(one)
        assert f"stay as they were: {name}" in said(one), value
        assert one.view.exposure == 1.0 and one.view.auto_exposure is False
        assert (one.view.palette, one.view.color_by, one.edits.read("camera"), one.view.show_field) == before
        for _ in range(3):
            frame(one)
        one.notices._kept.clear()


def test_values_beyond_their_range_are_cut(session, tmp_path):
    path, one = str(tmp_path / "a.npz"), session(300)
    save(one, path)
    wide = {"exposure": 1e9, "contrast": -5.0, "time_scale": 1e12, "zoom": 1e11, "x": 0.0, "y": 0.0, "scene": "spiral",
            "scene_count": 2_000_000_000, "scene_seed": 4, "of_the_future": "?"}
    state_io.write(changed(path, view=wide, pins=((CX, CY, 1e12), (1e12, 5.0, 1.0), (-1.0, 5.0, 1.0), (CX, 9.0, -3.0))), path)
    one.store.open(one, path)
    frames(one)
    params, engine = one.settings.params, one.engine
    assert one.view.exposure == params["exposure"].high and one.view.contrast == params["contrast"].low
    assert one.controls.time_scale == params["time_scale"].high and one.camera.target()[2] == one.camera.max_zoom
    assert engine.scene == ("spiral", engine.capacity(), 4, 0)
    assert engine.pins.items == (Pin(CX, CY, 0.1 * engine.capacity()), Pin(CX, 9.0, 3.0)) and "no sense" not in said(one)


@pytest.mark.parametrize("pins", [[[1.0, 2.0, 3.0]] * 17, [[1.0, 2.0]], [[1.0, 2.0, "x"]], [[1.0, 2.0, 1e13]], {"x": 1}, [None]])
def test_pins_that_make_no_sense(pins):
    meta = {"version": 1, "potential": "gravity", "gas": "none", "params": {}, "solver": "pm", "world": [10.0, 10.0],
            "sim_time": 0.0, "view": {}}
    assert state_io._read_meta(json.dumps(meta).encode())["pins"] == ()
    with pytest.raises(state_io.StateError, match="pinned masses"):
        state_io._read_meta(json.dumps({**meta, "pins": pins}).encode())


# ---- the solver of the file

def test_it_comes_back_with_its_solver_in_one_undo(session, tmp_path):
    path, one = str(tmp_path / "mesh.npz"), session(20_000, most=8000)
    one.engine.set_param("gravity", 2.0)
    save(one, path)
    mine = particles(one.engine)
    commands.run(one, "solver.nbody")
    one.finish_change()
    few, strength = particles(one.engine), one.engine.G
    assert one.settings.solver == "nbody" and one.engine.num_active == 8000
    one.playback.toggle()
    one.store.open(one, path)
    frames(one)
    assert one.settings.solver == "pm" and one.engine.G == 2.0 and not one.edited
    # It was saved while the simulation went on, and these are of some steps later
    assert one.engine.num_active == len(mine[0]) and abs(np.median(particles(one.engine)[0] - mine[0])) < 1.0
    one.undo()
    one.finish_change()
    assert one.settings.solver == "nbody" and one.engine.G == strength
    assert all(np.array_equal(a, b) for a, b in zip(few, particles(one.engine), strict=True))


def test_fewer_particles_pull_as_much_together_and_atoms_are_refused(make_engine):
    engine, rng = make_engine(0, "nbody", nbody_max_particles=1000), np.random.default_rng(0)
    count = 4000
    saved = state_io.SavedState(
        version=1, potential="gravity", gas="isothermal", params={"gravity": 2.0}, solver="nbody", world=(WORLD_W, WORLD_H),
        sim_time=0.0, crowding=None, pos=(rng.random((count, 2)) * 100.0 + CX).astype(np.float32),
        vel=np.ones((count, 2), np.float32), masses=np.ones(count, np.int8), view={}, pins=((CX, CY, 80.0),))
    assert state_io.refusal(saved, engine.settings) == ""
    outcome = state_io.restore(engine, saved)
    assert outcome.done == 1000 and engine.G == pytest.approx(8.0) and engine.pins.items == (Pin(CX, CY, 20.0),)
    assert "only the mesh has it" in outcome.reason and float(engine.vel[0, 0]) == 1.0
    before = engine.num_active, engine.potential_type
    outcome = state_io.restore(engine, saved._replace(potential="lennard_jones"))
    assert outcome.done == 0 and "part of a crystal" in outcome.reason and (engine.num_active, engine.potential_type) == before


def test_a_crystal_that_does_not_fit_changes_nothing(session, tmp_path, monkeypatch):
    path, one = str(tmp_path / "a.npz"), session(300)
    save(one, path)
    state_io.write(changed(path, potential="lennard_jones"), path)
    monkeypatch.setattr(store, "settings_for", lambda settings, kind: SimpleNamespace(capacity=299))
    one.store.open(one, path)
    frames(one)
    assert "a.npz is not opened. It has 300 atoms, and there is room for 299" in said(one) and not one.can_undo
    assert one.engine.potential_type == "gravity"


# ---- pictures

def test_a_picture_has_the_lines_and_the_right_way_up(tmp_path):
    picture = torch.full((60, 40), 0xFF000000 - (1 << 32), dtype=torch.int32)
    picture[:10, 30:] = 0xFF0000FF - (1 << 32)          # red, in the upper left corner
    lines = torch.zeros((4, 12))
    lines[:2, :2] = torch.tensor([[0.5, 0.25], [1.0, 0.25]])
    path = write_png(Shot(picture, lines, [SimpleNamespace(width=0.05, color=(0.0, 1.0, 0.0))]), str(tmp_path / "a.png"))
    with Image.open(path) as image:
        seen = np.asarray(image)
    assert seen.shape == (40, 60, 3) and (seen[:10, :10] == (255, 0, 0)).all() and not seen[10:25].any()
    assert (seen[30, 32:58] == (0, 255, 0)).all() and not seen[34:].any() and not seen[26:, :28].any()


def test_pictures_get_names_of_their_own_and_mistakes_are_said(session, tmp_path):
    folder, shots = tmp_path / "Pictures", []
    one = session(10, pictures_folder=str(folder))
    one.renderer.take_shot = lambda panels, then: shots.append((panels, then))
    commands.run(one, "picture.scene")
    commands.run(one, "picture.window")
    assert [panels for panels, _ in shots] == [False, True] and not folder.exists() and not one.store._waits
    for _, then in shots:
        then(Shot(torch.zeros((8, 6), dtype=torch.int32), None, ()))
    one.store.finish(one)
    frames(one)
    names = os.listdir(folder)
    assert len(names) == 2 and all(re.fullmatch(r"Particle Mesh [-. \d]+( \(2\))?\.png", name) for name in names)
    assert said(one) == f"Picture saved in {tmp_path.name}/Pictures"
    one.store.pictures_folder = str(tmp_path / "Pictures" / os.listdir(folder)[0])      # a file is there
    commands.run(one, "picture.scene")
    shots[-1][1](Shot(torch.zeros((8, 6), dtype=torch.int32), None, ()))
    frames(one)
    assert "No picture" in said(one)
    one.store.pictures_folder = None
    commands.run(one, "picture.scene")
    assert "no folder for pictures" in said(one) and len(shots) == 3


def asks(session, **options):
    """(a session, the names that it was asked for: each answer is the next one of `answers`)"""
    asked, answers = [], []
    one = session(dialogs=Dialogs(open=None, save=lambda *request: asked.append(request[-1]) or answers.pop(0)), **options)
    return one, asked, answers


def test_another_scene_is_never_saved_over_the_file_of_the_last_one(session, tmp_path):
    one, asked, answers = asks(session)
    mine, other = str(tmp_path / "mine.npz"), str(tmp_path / "other.npz")
    save(one, mine)
    for change in (lambda: one.load_scene("crystal", 500), one.restart):
        change()
        answers.append(None)
        commands.run(one, "save")
        frames(one)
        assert asked.pop() == "Scene.npz" and len(state_io.read(mine).pos) == 3000
        one.undo()
        frames(one)
        assert one.store.path == mine, "undo brings the scene back, and with it its file"
        one.redo()
        frames(one)
        assert one.store.path is None
        one.undo()
        frames(one)
    one.load_scene("crystal", 500)
    save(one, other)
    one.undo()
    frames(one)
    assert one.store.path == mine and one.edited
    one.redo()
    frames(one)
    assert one.store.path == other and one.edited


def test_undoing_an_open_does_not_keep_its_file(session, tmp_path):
    path, one = str(tmp_path / "mine.npz"), session(700)
    save(one, path)
    two, asked, answers = asks(session, n=300)
    two.store.open(two, path)
    frames(two)
    assert two.store.path == path and two.engine.num_active == 700
    two.undo()
    frames(two)
    assert two.engine.num_active == 300 and two.store.path is None
    answers.append(None)
    commands.run(two, "save")
    frames(two)
    assert asked == ["Scene.npz"] and len(state_io.read(path).pos) == 700
    two.redo()
    frames(two)
    assert two.engine.num_active == 700 and two.store.path == path


def test_a_scene_that_comes_during_a_save_is_not_in_that_file(session, tmp_path, monkeypatch):
    monkeypatch.setattr(store, "PIECE", 700)
    one = session()
    one.store.save(one, str(tmp_path / "a.npz"))
    frames(one, lambda: one.store._pieces)
    one.load_scene("crystal", 500)
    frames(one)
    assert os.listdir(tmp_path) == ["a.npz"] and one.store.path is None
    one.undo()
    frames(one)
    assert one.store.path == str(tmp_path / "a.npz")


def test_what_has_changed_since_the_save(session, tmp_path):
    """An undo, a redo and the pins are changes of the scene like any other."""
    one, path = session(), str(tmp_path / "a.npz")
    one.pin(CX, CY, 10.0)
    assert one.edited
    for change in (one.undo, one.redo, lambda: one.unpin(CX, CY, 1.0), one.undo):
        save(one, path)
        assert not one.edited
        change()
        assert one.edited
    one.record("painting")
    add_disk(one.engine, CX, CY, 100.0, 500)
    for change in (one.undo, one.redo):
        save(one, path)
        change()
        assert one.edited
    save(one, path)
    assert one.unpin(0.0, 0.0, 1.0) == 0 and not one.edited
    one.clear()
    one.pin(CX, CY, 10.0)
    one.ask_to_quit()
    assert not one.quit, "a pin in an empty world is something, too"


@pytest.mark.parametrize("works", [True, False])
def test_the_end_of_the_program_during_a_save(tmp_path, monkeypatch, works):
    """It waits for the file. If that fails it goes on, or the scene would be lost without a word."""
    app = build_app(SMALL, window_factory=FakeWindow, warm_up=False)
    one, target, shown = app.session, str(tmp_path / "a.npz"), []
    monkeypatch.setattr(A, "FrameLimiter", lambda: SimpleNamespace(wait=lambda cap: None))
    real = state_io.write
    if not works:
        def refuse(state, path):
            raise StateError("Access is denied")
        monkeypatch.setattr(state_io, "write", refuse)
    one.edited = app.window.running = True
    app.reader.read = lambda: Input(PointerState(300.0, 200.0), seconds=0.01)

    def frame(draw=app.frame):
        draw()
        shown.append(one.notices.current.text)
        if len(shown) == 1:
            one.store.save(one, target)
        elif not one.edited and not one.quit:       # the copy is made, and now it is written
            one.ask_to_quit()
            assert one.quit
        elif "denied" in shown[-1]:
            assert one.edited and not one.quit
            monkeypatch.setattr(state_io, "write", real)
            one.ask_to_quit()
            assert not one.quit and "not saved" in one.notices.current.text
            one.ask_to_quit()
        assert len(shown) < 2000
    app.frame = frame
    app.run()
    assert os.path.exists(target) == works and ("Access is denied" in " ".join(shown)) != works
