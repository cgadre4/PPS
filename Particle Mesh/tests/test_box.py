"""The box that the walls stand in (physics.box): how they come in and go out, and what keeps, changes or puts them back."""

import pytest
import torch

from fakes import LMB
from particle_mesh.physics import snapshots
from particle_mesh.physics.box import GLIDE, GLIDE_LATTICE
from particle_mesh.physics.emitters import Stream
from particle_mesh.physics.scene_table import SceneChoice, fill_scene, load_scene
from particle_mesh.physics.state_io import StateError, collect, read, restore, write
from particle_mesh.physics.strokes import pour
from particle_mesh.render.colormap import Indexed
from particle_mesh.render.mesh_renderer import EDGE_WIDTH, MeshRenderer
from particle_mesh.render.viewport import EDGE, FLASH, WALL
from particle_mesh.ui import commands
from particle_mesh.ui.app_ui import AppUi
from particle_mesh.view_state import ViewState
from support import DEVICE, TEST_SETTINGS, WORLD_H, WORLD_W, add_all, add_disk, choose_force, let_it_arrive, make_session
from test_tool_uses import Hand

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
    settings, view = TEST_SETTINGS, ViewState(dot_size=3.0)
    engine = make_engine(0) if drawn == "empty" else even(make_engine, 2000)
    camera = make_session(engine).camera
    renderer = MeshRenderer(engine.kernels, settings, shader=drawn != "colours", indexed=drawn != "colours")
    shown, palette = [], torch.zeros((256, 3), device=DEVICE)
    renderer._show = lambda canvas, image, *_: shown.append(image)

    def cells(*colors):
        """How many render cells have each of these colours: of the walls and of the edge of the mesh."""
        colors = colors or (WALL, EDGE)
        if engine.num_active:
            renderer.render_particles(None, engine, camera, palette, view)
        else:
            renderer.render_empty(None, engine, camera)
        image = shown.pop()
        if isinstance(image, Indexed):
            marks = int((image.index == image.mark).sum()) if image.marks is not None else 0
            return tuple(marks * (marks > 0 and int(image.marks) == color) for color in colors)
        return tuple(int((image == color).sum()) for color in colors)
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
    renderer.flashing = True
    shining, others = cells(FLASH, WALL)
    assert shining == pytest.approx(2 * there, rel=0.1) and others == 0


def in_view(session, bounds):
    """Whether all of this part of the world is in what the cards leave free."""
    camera, (left, bottom, right, top) = session.camera, session.free_area()
    (x0, y0), (x1, y1) = camera.screen_to_world(left, bottom), camera.screen_to_world(right, top)
    return x0 <= bounds[0] and y0 <= bounds[1] and bounds[2] <= x1 and bounds[3] <= y1


def place(camera):
    return camera.cam_x, camera.cam_y, camera.zoom


@pytest.mark.parametrize("size", [(1920, 1080), (3840, 2160)])
def test_new_walls_come_into_view_and_shine(make_engine, size):
    """In the picture of the start at 1920 x 1080 they were all out of view, and nothing said that there were any."""
    now = [100.0]
    engine = make_engine(1000, width=size[0], height=size[1])
    session = make_session(engine, settings=engine.settings, clock=lambda: now[0])
    AppUi(session)
    session.sight.reset(seconds=0.0)
    start, wide = place(session.camera), engine.settings.param("box_size").default
    half = wide / 2
    box = WORLD_W / 2 - half, WORLD_H / 2 - half, WORLD_W / 2 + half, WORLD_H / 2 + half
    assert session.free_area()[0] > 50.0 and not in_view(session, box) and not session.sight.flashing
    commands.run(session, "walls")
    assert session.sight.flashing and session.notices.current.text == "Reflecting walls, 4096 units wide. W removes them"
    for _ in range(30):
        now[0] += 1.0 / 60.0
        engine.step(DT)
        session.sight.move(1.0 / 60.0)
    now[0] += 0.01
    assert place(session.camera) != start and not session.camera.gliding and not session.sight.flashing
    assert in_view(session, box) and engine.box.side == wide
    # They go and come again: all of it is in view already
    before = place(session.camera)
    commands.run(session, "walls")
    assert not session.notices.showing and place(session.camera) == before      # the cards say that they are gone
    commands.run(session, "walls")
    session.sight.move(1.0)
    assert session.sight.flashing and place(session.camera) == before


@pytest.mark.parametrize("tool", ["hold", "throw", "paint"])
def test_walls_do_not_move_the_scene_under_a_tool(make_engine, tool):
    """The tools take their place in the world from the pointer, so what was held was dragged away with the view. The camera goes
    to the walls once the button is up."""
    h = Hand(make_engine(1000), tool)
    session, canvas, middle = h.session, h.hands.canvas, (0.5, 0.5)
    session.free_area = lambda: (0.0, 0.0, float(session.camera.width), float(session.camera.height))
    session.sight.go_to(WORLD_W / 2, WORLD_H / 2, 4.0)
    h.frame((), middle, frames=90)
    before = place(session.camera)
    h.frame({LMB}, middle, frames=2)
    at, aim = h.engine.hand.at, getattr(canvas._use, "aim", None)
    h.frame(key="w")
    assert h.engine.walls and session.sight.flashing and canvas._use is not None
    h.frame(frames=60)
    assert place(session.camera) == before and h.engine.hand.at == at and getattr(canvas._use, "aim", None) == aim
    h.frame((), frames=90)
    middle, half = (WORLD_W / 2, WORLD_H / 2), h.engine.box_size / 2
    assert in_view(session, (middle[0] - half, middle[1] - half, middle[0] + half, middle[1] + half))


def test_what_is_said_about_walls(make_engine):
    session = make_session(make_engine(0))
    session.set_param("box_size", 1e9)
    session.controls.ui_open = False
    commands.run(session, "walls")
    assert session.notices.current.text == "Reflecting walls around the whole world. W removes them"
    commands.run(session, "walls")
    assert [notice.text for notice in session.notices.showing] == ["No walls"]


@pytest.mark.parametrize("count", [0, 2000])
def test_fit_shows_the_box_first_and_then_the_particles(make_engine, count):
    """And a third time the box again. Walls of another size are another box, and without particles there is only the box."""
    engine = make_engine(0)
    session = make_session(engine)
    sight, camera = session.sight, session.camera
    if count:
        add_disk(engine, WORLD_W / 2, WORLD_H / 2, 100.0, count=count)
    engine.walls = True
    engine.set_param("box_size", 1000.0)
    steps(engine, 5)

    def fit():
        commands.run(session, "fit")
        if sight._extent is not None:
            sight._extent.wait()
        sight.move(1.0)
        sight.move(1.0)
        return session.notices.current.text, 1000.0 * camera.zoom / camera.height
    said, high = fit()
    assert said == "View fits the box" and high == pytest.approx(1.0 / 1.2) and in_view(session, engine.particles.box)
    said, high = fit()
    assert said == ("View fits the particles" if count else "View fits the box") and (high > 3.0) == (count > 0)
    assert fit()[0] == "View fits the box"
    engine.set_param("box_size", 700.0)
    steps(engine, 300)
    said, high = fit()
    assert said == "View fits the box" and 0.7 * high == pytest.approx(1.0 / 1.2)
    engine.walls = False
    assert fit()[0] == ("View fits the particles" if count else "There are no particles to show")


def test_fit_takes_in_what_the_walls_have_yet_to_gather(make_engine):
    engine = even(make_engine)
    session = make_session(engine)
    session.camera.glides = False
    engine.walls = True
    engine.set_param("box_size", 500.0)
    session.sight.fit()
    session.sight._extent.wait()
    session.sight.move(0.0)
    assert in_view(session, (200.0, 200.0, WORLD_W - 200.0, WORLD_H - 200.0))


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
    session.load_scene("crystal", 500)
    assert not engine.walls and engine.box.side == 0.0
    session.undo()
    session.finish_change()             # the field of the other force
    assert engine.walls and engine.box.side == engine.box_size == 800.0
    session.redo()
    session.finish_change()
    assert not engine.walls and engine.box.side == 0.0


def test_a_scene_that_goes_with_the_force_keeps_the_walls_of_the_user(make_engine):
    """He put them up, chose atoms, and took the scene that the app offered for them: they were gone."""
    session = make_session(make_engine(1000))
    engine = session.engine
    commands.run(session, "walls")
    session.edits.change("box_size", 3800.0)
    session.edits.change("wall_bounce", 0.5)
    choose_force(session, "lennard_jones")
    offer, = (notice for notice in session.notices.showing if notice.action)
    commands.run(session, offer.action[1])
    assert engine.scene.key == "crystal" and engine.walls and (engine.box_size, engine.wall_bounce) == (3800.0, 0.5)
    assert inside(engine) and engine.box.side == 3800.0 and not any("no walls" in n.text for n in session.notices.showing)
    steps(engine, 60)
    assert engine.box.side == 3800.0 and inside(engine) and engine.live_count == engine.scene.count
    # Another force: they go, and the user hears of it. A scene that has its own takes them along to no other
    session.load_scene("ring", 500)
    assert not engine.walls and session.notices.current.text == "This scene has no walls. W puts some up"
    session.load_scene("melt")
    assert engine.walls
    session.notices.withdraw("This scene has no walls. W puts some up")
    session.load_scene("crystal")
    assert not engine.walls and not any("no walls" in notice.text for notice in session.notices.showing)
    # In a scene of his own they are his, even if the scene before had some
    session.load_scene("melt")
    session.clear()
    commands.run(session, "walls")
    commands.run(session, "walls")
    session.edits.change("box_size", 3000.0)
    session.record("paint")
    add_disk(engine, WORLD_W / 2, WORLD_H / 2, 400.0)
    session.own.look(busy=False)
    assert engine.scene.own and engine.scene.key == "melt"
    session.load_scene("crystal")
    assert engine.walls and engine.box_size == 3000.0
