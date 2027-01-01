"""The box that the walls stand in (physics.box): how they come in and go out, and what keeps, changes or puts them back."""
import dataclasses

import pytest
import torch

from particle_mesh.physics import snapshots
from particle_mesh.physics.box import GLIDE, GLIDE_LATTICE
from particle_mesh.physics.emitters import Stream
from particle_mesh.physics.scene_table import SceneChoice, fill_scene, load_scene
from particle_mesh.physics.state_io import StateError, collect, read, restore, write
from particle_mesh.physics.strokes import pour
from particle_mesh.render.colormap import Indexed
from particle_mesh.render.mesh_renderer import EDGE_WIDTH, MeshRenderer
from particle_mesh.render.viewport import EDGE, WALL
from particle_mesh.ui import commands
from particle_mesh.view_state import ViewState
from support import DEVICE, TEST_SETTINGS, WORLD_H, WORLD_W, add_all, add_disk, let_it_arrive, make_session

DT = 1.0 / 120.0
VIEW = {"x": 0.0, "y": 0.0, "zoom": 1.0}
BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])
WHOLE = float(max(WORLD_W, WORLD_H))


def steps(engine, count):
    for _ in range(count):
        engine.step(DT)
        let_it_arrive()


def inside(engine):
    """Whether all of them are in the box."""
    return bool(engine.particles.inside(engine.pos[:engine.num_active]).all())


def even(make_engine, n=3000, solver="pm", margin=5.0):
    """Particles all over the world, without a force."""
    engine = make_engine(0, solver)
    engine.set_param("gravity", 0.01)
    size = torch.tensor([WORLD_W, WORLD_H], dtype=torch.float32)
    add_all(engine, margin + torch.rand((n, 2), generator=torch.Generator().manual_seed(1)) * (size - 2.0 * margin))
    return engine


@BOTH
def test_walls_glide_in_and_lose_nobody(make_engine, solver):
    engine = even(make_engine, solver=solver)
    count = engine.num_active
    steps(engine, 1)
    assert engine.box.side == 0.0 and engine.particles.box is None
    engine.walls = True
    engine.set_param("box_size", WHOLE / 2.0)
    sides = []
    while not sides or sides[-1] > WHOLE / 2.0:
        steps(engine, 1)
        sides.append(engine.box.side)
        assert len(sides) < 200 and inside(engine)
    ways = [before - after for before, after in zip(sides[3:-1], sides[4:-1], strict=False)]
    assert ways and all(way == pytest.approx(2.0 * GLIDE * DT) for way in ways)
    steps(engine, 3)
    assert engine.live_count == count == int((engine.pos[:engine.num_active, 0] >= 0.0).sum())
    x, y, half = WORLD_W / 2, WORLD_H / 2, WHOLE / 4
    assert engine.particles.bounds == (x - half, y - half, x + half, y + half)
    engine.set_param("box_size", WHOLE)         # out at once
    steps(engine, 1)
    assert engine.box.side == WHOLE and engine.particles.bounds == (0.0, 0.0, WORLD_W, WORLD_H)
    engine.walls = False
    steps(engine, 1)
    assert engine.box.side == 0.0 and engine.particles.box is None


@BOTH
def test_atoms_in_the_middle_have_their_walls_soon(make_engine, solver):
    """Coming from the edge of the world at the speed for atoms would take seconds."""
    engine = make_engine(0, solver)
    engine.set_potential("lennard_jones")
    engine.precompute_kernel()
    add_disk(engine, WORLD_W / 2, WORLD_H / 2, 300.0)
    assert (WHOLE - 1000.0) / 2 / GLIDE_LATTICE > 1.0
    engine.set_param("box_size", 1000.0)
    engine.walls = True
    for _ in range(10):
        engine.step(DT)
        let_it_arrive()
    assert engine.box.side == 1000.0 and inside(engine)
    # Further in than the atoms are, they come slowly
    engine.set_param("box_size", 500.0)
    steps(engine, 2)
    before = engine.box.side
    assert 500.0 < before < 700.0
    steps(engine, 1)
    assert before - engine.box.side == pytest.approx(2.0 * GLIDE_LATTICE * DT)


def test_an_empty_world_has_them_at_once_and_a_pause_stops_them(make_engine):
    engine = make_engine(0)
    engine.walls = True
    engine.set_param("box_size", 700.0)
    engine.refresh(DT)
    assert engine.box.side == 700.0
    engine = even(make_engine)
    engine.walls = True
    engine.set_param("box_size", 700.0)
    steps(engine, 5)
    side, pos = engine.box.side, engine.pos[:engine.num_active].clone()
    for _ in range(5):
        engine.refresh(DT)
    assert engine.box.side == side > 700.0 and torch.equal(engine.pos[:engine.num_active], pos)


def test_a_snapshot_has_them_where_they_were(make_engine):
    engine = even(make_engine)
    engine.walls = True
    engine.set_param("box_size", 700.0)
    steps(engine, 6)
    saved, side = snapshots.snapshot(engine), engine.box.side
    steps(engine, 10)
    assert engine.box.side < side
    snapshots.restore(engine, saved)
    assert engine.box.side == side and inside(engine)
    steps(engine, 1)
    assert engine.box.side == pytest.approx(side - 2.0 * GLIDE * DT)


@BOTH
def test_a_file_has_them_too(make_engine, tmp_path, solver):
    engine, path = even(make_engine, solver=solver), str(tmp_path / "scene.npz")
    engine.walls = True
    engine.set_param("box_size", 900.0)
    engine.set_param("wall_bounce", 0.4)
    steps(engine, 6)
    write(collect(engine, VIEW), path)
    saved = read(path)
    assert saved.walls == engine.box.side > 900.0
    other = make_engine(10, solver)
    assert restore(other, saved).done == engine.num_active
    assert other.walls and other.box.side == engine.box.side and (other.box_size, other.wall_bounce) == (900.0, 0.4)
    # One from before, or without walls
    restore(other, saved._replace(walls=0.0))
    assert not other.walls and other.box.side == 0.0 and other.particles.box is None
    engine.walls = False
    write(collect(engine, VIEW), path)
    assert read(path).walls == 0.0


@pytest.mark.parametrize("value", [-1.0, "wide", True, None, float("nan")])
def test_a_file_with_walls_that_make_no_sense(make_engine, tmp_path, value):
    path = str(tmp_path / "scene.npz")
    state = collect(make_engine(10), VIEW)._replace(walls=value)
    with pytest.raises(StateError):
        write(state, path)
        read(path)


def test_they_stay_with_another_solver_and_another_mesh(make_engine):
    engine = make_engine(500)
    engine.walls = True
    engine.set_param("box_size", 1000.0)
    steps(engine, 200)
    bounds = engine.particles.bounds
    assert engine.use_solver("nbody") == "" and engine.particles.bounds == bounds
    assert engine.use_solver("pm") == "" and engine.particles.bounds == bounds
    engine.set_physics_multiplier(2)
    assert engine.particles.bounds == bounds


def test_a_scene_sets_them_and_a_restart_keeps_them(make_engine):
    engine = make_engine(1000)
    load_scene(engine, SceneChoice("melt", 2000))
    assert engine.walls and engine.box.side == min(4096.0, WHOLE) and inside(engine)
    engine.restart()
    assert engine.walls and engine.box.side == min(4096.0, WHOLE)
    engine.set_param("box_size", 600.0)
    fill_scene(engine, SceneChoice("rectangle", 2000))
    assert engine.walls and engine.box.side > 600.0 and inside(engine)          # around it, and they come in
    engine.clear()
    engine.refresh(DT)
    assert engine.walls and engine.box.side == 600.0
    load_scene(engine, SceneChoice("rectangle", 2000))
    assert not engine.walls and engine.box.side == 0.0
    assert engine.box_size == engine.settings.param("box_size").default


@pytest.mark.parametrize("potential", ["gravity", "lennard_jones"])
def test_nothing_is_added_outside(make_engine, potential):
    """By the brush and by a stream. What is there can still be erased from outside."""
    engine = make_engine(0)
    engine.set_potential(potential)
    engine.walls = True
    engine.set_param("box_size", 600.0)
    engine.refresh(DT)
    left, bottom, right, top = engine.particles.bounds
    assert add_disk(engine, left - 200.0, bottom, 100.0).reason == "Outside the box"
    assert pour(engine, Stream(2e4, 0.0, 0.0, 0.2, 50.0), (left - 200.0, bottom), 0.1).reason == "Outside the box"
    assert engine.num_active == 0
    add_disk(engine, left, bottom + 300.0, 100.0)
    if potential == "gravity":
        pour(engine, Stream(2e5, 0.0, 0.0, 0.2, 100.0), (right, top), 0.1)

    def places():
        there = engine.pos[:engine.num_active]
        return there[there[:, 0] >= 0.0]                # the others are parked
    before = places()
    assert len(before) > 10 and bool(engine.particles.inside(before).all())
    assert float(before[:, 0].min()) < left + 50.0
    engine.editor.remove_particles(left - 20.0, bottom + 300.0, 90.0)
    assert 0 < len(places()) < len(before)


@pytest.mark.parametrize("drawn", ["colours", "numbers", "empty"])
def test_the_picture_shows_them_and_where_they_are_going(make_engine, drawn):
    settings = dataclasses.replace(TEST_SETTINGS, point_size=1)
    engine = make_engine(0) if drawn == "empty" else even(make_engine, 2000)
    camera = make_session(engine).camera
    renderer = MeshRenderer(engine.kernels, settings, shader=drawn != "colours", indexed=drawn != "colours")
    shown, palette = [], torch.zeros((256, 3), device=DEVICE)
    renderer._show = lambda canvas, image, *_: shown.append(image)

    def cells():
        """How many render cells have the colour of the walls, and how many that of the edge of the mesh."""
        if engine.num_active:
            renderer.render_particles(None, engine, camera, palette, ViewState.from_settings(settings))
        else:
            renderer.render_empty(None, engine, camera)
        image = shown.pop()
        if isinstance(image, Indexed):
            marks = int((image.index == image.mark).sum()) if image.marks is not None else 0
            return tuple(marks * (marks > 0 and int(image.marks) == color) for color in (WALL, EDGE))
        return tuple(int((image == color).sum()) for color in (WALL, EDGE))
    camera.zoom_around_mouse(0.0, 0.0, 1e-9)            # all of the world
    walls, edge = cells()
    assert walls == 0 and (edge > 0) == (drawn != "empty")
    engine.walls = True
    engine.set_param("box_size", 500.0)
    engine.refresh(DT)
    if drawn != "empty":
        steps(engine, 8)
        assert engine.box.side > 500.0
    going, edge = cells()
    assert going > 0 and edge == 0
    steps(engine, 300)
    assert engine.box.side == 500.0
    there, _ = cells()
    picture = renderer.picture
    wide = max(round(EDGE_WIDTH * picture.screen_h / 2160 / picture.cell), 1)
    assert there == pytest.approx(4 * wide * 500.0 * camera.zoom / picture.cell, rel=0.1)
    assert (going > 1.5 * there) == (drawn != "empty")


def test_undo_and_redo(make_engine):
    now = [100.0]
    session = make_session(make_engine(1000), clock=lambda: now[0])
    engine = session.engine
    commands.run(session, "walls")
    assert engine.walls and commands.COMMANDS["walls"].active(session)
    now[0] += 10.0
    session.edits.change("box_size", 800.0)
    steps(engine, 200)
    assert engine.box.side == 800.0
    now[0] += 10.0
    session.edits.update()
    session.undo()
    steps(engine, 1)
    assert engine.walls and engine.box.side == engine.box_size == min(4096.0, WHOLE)
    session.undo()
    assert not engine.walls
    session.redo()
    session.redo()
    assert engine.walls and engine.box_size == 800.0
    steps(engine, 200)
    session.load_scene("rectangle", 500)
    assert not engine.walls and engine.box.side == 0.0
    session.undo()
    assert engine.walls and engine.box.side == engine.box_size == 800.0
    session.redo()
    assert not engine.walls and engine.box.side == 0.0
