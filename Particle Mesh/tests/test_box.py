"""The box that the walls stand in (physics.box): how they come in and go out, and what keeps, changes or puts them back."""
import pytest
import torch

from particle_mesh.physics import snapshots
from particle_mesh.physics.box import GLIDE, GLIDE_LATTICE
from particle_mesh.physics.scene_table import SceneChoice, fill_scene, load_scene
from particle_mesh.physics.state_io import StateError, collect, read, restore, write
from particle_mesh.ui import commands
from support import WORLD_H, WORLD_W, add_all, add_disk, let_it_arrive, make_session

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
