"""The hand of the tool Grab that holds particles: from the press of the button to its release, in the app. What the kernels do is
in test_hold.py."""
import math

import pytest
import torch

from fakes import LMB, PANEL
from particle_mesh.kernels.interface import HELD
from particle_mesh.physics import state_io
from particle_mesh.physics.force_tools import FASTEST_DRAG
from particle_mesh.ui import commands
from support import add_disk, choose_force, make_session
from test_tool_uses import ASIDE, BOTH, SCENE, hand, same

__all__ = ["hand"]                          # the fixture


def far(h, place):
    """The place of the world that is there on the screen."""
    camera = h.session.camera
    return camera.screen_to_world(place[0] * camera.width, place[1] * camera.height)


def held(engine):
    return engine.vel[:engine.num_active, 0].abs() >= HELD


def flies(h, speed=30.0):
    """Everybody to the right, so that a speed that is lost shows."""
    h.engine.vel[:h.engine.num_active] = torch.tensor([speed, 0.0], device=h.engine.device)
    return h


@BOTH
@pytest.mark.parametrize("let_go", ["on", "rest"])
@pytest.mark.parametrize("paused", [False, True])
def test_what_is_in_the_circle_moves_with_the_hand(hand, solver, let_go, paused):
    h = flies(hand("hold", solver))
    engine, session, n = h.engine, h.session, h.engine.num_active
    commands.run(session, f"let_go.{let_go}")
    if paused:
        session.playback.toggle()
    level, before, speeds = h.levels, engine.pos[:n].clone(), engine.vel[:n].clone()
    h.frame({LMB}, SCENE)
    taken, radius = held(engine), session.controls.radius / session.camera.zoom
    assert torch.equal(taken, (before - torch.tensor(far(h, SCENE), device=engine.device)).norm(dim=1) <= radius)
    assert 20 < int(taken.sum()) < n and h.levels == level + 1
    h.drag()
    way = torch.tensor(far(h, ASIDE), device=engine.device) - torch.tensor(far(h, SCENE), device=engine.device)
    moved = engine.pos[:n] - before
    assert (moved[taken] - way).abs().max() < 2e-3
    assert bool((moved[~taken] == 0.0).all()) == paused
    h.frame(())
    after = engine.vel[:n][taken]
    if paused:
        assert (after - speeds[taken] * (let_go == "on")).abs().max() < 1e-4
    else:                       # a step has gone by since
        assert abs(float(after[:, 0].mean()) - 30.0 * (let_go == "on")) < 2.0
    assert h.levels == level + 1
    session.undo()
    assert same([engine.pos[:n], engine.vel[:n]], [before, speeds])


def thrower(hand, force, solver="pm"):
    """A hand that throws, over a body of this force at rest, which lies all within the brush. And how fast things are there."""
    h = hand("hold", solver, count=0)
    session, engine = h.session, h.engine
    commands.run(session, "let_go.fly")
    choose_force(session, force)
    radius = session.controls.radius / session.camera.zoom
    add_disk(engine, *far(h, SCENE), 0.8 * radius, count=400)
    engine.near.changed()
    return h, engine.potential.speed_scale(engine.force_params, engine.live_count)


def sweep(h, speed, frames=30):
    """Hold and carry to the right, at this speed in the time of the simulation. Returns who was held."""
    x, y = SCENE
    h.frame({LMB}, SCENE)
    taken = h.engine.particles.track(held(h.engine).nonzero().squeeze(1))
    for _ in range(frames):
        x += speed * h.session.step_dt * h.session.camera.zoom / h.session.camera.width
        h.frame({LMB}, (x, y))
    return taken


def velocity_of(h, taken):
    return h.engine.vel[taken.index].mean(dim=0).tolist()


@BOTH
@pytest.mark.parametrize("force", ["gravity", "lennard_jones", "springs"])
def test_what_is_thrown_flies_on_with_the_speed_of_the_hand(hand, force, solver):
    h, typical = thrower(hand, force, solver)
    before, level = h.state(), h.levels
    speed = 0.8 * typical
    taken = sweep(h, speed)
    assert len(taken.index) == h.engine.num_active > 20
    h.frame(())                         # lets go, and a step goes by
    vx, vy = velocity_of(h, taken)
    assert vx == pytest.approx(speed, rel=0.1) and abs(vy) < 0.1 * speed
    start = h.engine.pos[taken.index].mean(dim=0)
    t = h.engine.sim_time
    for _ in range(10):
        h.frame()
    way = (h.engine.pos[taken.index].mean(dim=0) - start).tolist()
    assert way[0] == pytest.approx(speed * (h.engine.sim_time - t), rel=0.1)
    assert h.levels == level + 1
    h.session.undo()
    assert same(h.state(), before)


@pytest.mark.parametrize("force", ["gravity", "springs"])
def test_nothing_is_thrown_faster_than_a_hand_can_drag(hand, force):
    h, typical = thrower(hand, force)
    taken = sweep(h, 20.0 * typical, frames=8)
    h.hands.canvas._use.end()
    assert velocity_of(h, taken)[0] == pytest.approx(FASTEST_DRAG * typical, rel=1e-3)


@pytest.mark.parametrize("end", ["rests", "pause", "Esc"])
def test_who_does_not_throw_gives_no_speed(hand, end):
    """A hand that has rested for a tenth of a second, one while the time stands still, and one that nobody has opened."""
    h, typical = thrower(hand, "gravity")
    if end == "pause":
        h.session.playback.toggle()
    taken = sweep(h, 0.8 * typical)
    if end == "rests":
        h.frame(frames=5)
        assert h.hands.canvas._use._velocity()[0] > 0.1 * typical, "not yet"
        h.frame(frames=8)
    if end == "Esc":
        h.hands.canvas.cancel()
    else:
        h.hands.canvas._use.end()
    assert not h.engine.hand.holds(h.engine)
    assert math.hypot(*velocity_of(h, taken)) < 1e-3 * typical


def test_while_the_time_stands_still_the_field_follows(hand):
    """It is worked out again at each place, as after any other edit."""
    h = hand("hold")
    solver, particles = h.engine.solver, h.engine.particles
    h.session.playback.toggle()
    h.frame({LMB}, SCENE)
    solver.stamp_density(particles)
    assert solver.density_is_current(particles)
    h.frame({LMB}, SCENE)
    assert solver.density_is_current(particles), "a hand that rests changes nothing"
    h.frame({LMB}, ASIDE)
    assert not solver.density_is_current(particles)
    h.session.playback.toggle()
    h.engine.step(1e-3)
    fused = h.engine.kernels.fused                  # the others add up the density when they need it
    assert solver.density_is_current(particles) == fused
    h.frame({LMB}, SCENE)
    assert solver.density_is_current(particles) == fused, "the next step adds it up anyway"


def test_it_takes_nobody_on_its_way(hand):
    h = hand("hold")
    h.frame({LMB}, SCENE)
    taken = held(h.engine)
    h.drag(20, SCENE, (0.58, 0.5))
    assert torch.equal(held(h.engine), taken)


def test_the_ring_stays_around_what_is_held(hand):
    """Whatever becomes of the brush and of the pointer meanwhile."""
    h = hand("hold")
    canvas, camera = h.hands.canvas, h.session.camera
    h.frame({LMB}, SCENE)
    radius = h.session.controls.radius
    h.session.set_param("brush_radius", 0.5 * radius)
    for place in (ASIDE, PANEL):
        h.frame({LMB}, place)
        assert canvas.ring.radius == pytest.approx(radius) and canvas.tag is None
        assert math.dist(canvas.ring.centre, (ASIDE[0] * camera.width, (1.0 - ASIDE[1]) * camera.height)) < 0.01
    h.frame((), ASIDE)
    assert canvas.ring.radius == pytest.approx(0.5 * radius)


@pytest.mark.parametrize("end", ["release", "Esc", "focus", "scene", "force", "undo", "solver", "clear", "restart", "save"])
def test_whatever_ends_it_lets_go(hand, end, tmp_path):
    h = flies(hand("hold"))
    h.drag()
    session, engine = h.session, h.engine
    assert engine.hand.holds(engine) and bool(held(engine).any())
    if end == "release":
        h.frame(())
    elif end == "Esc":
        h.frame(key="escape")
    elif end == "focus":
        h.hook.lost_focus = True
        h.frame()
    elif end == "scene":
        session.load_scene("ring", 1000)
    elif end == "force":
        session.set_potential("coulomb")
        session.finish_change()
    elif end == "undo":
        session.undo()
    elif end == "solver":
        session.set_solver("nbody")
        session.finish_change()
        assert h.engine.solver.key == "nbody"
    elif end == "save":
        path = tmp_path / "held.npz"
        session.store.save(session, str(path))
        for _ in range(1000):
            h.frame({LMB})
            if path.exists() and not session.store.busy:
                break
        assert abs(state_io.read(str(path)).vel).max() < 1e4
    else:
        commands.run(session, end)
    assert not engine.hand.holds(engine) and not bool(held(engine).any())
    h.frame(() if end == "focus" else None, frames=2)           # the button is still down, but it needs another press
    assert not engine.hand.holds(engine)


def test_over_a_card_they_wait_for_the_hand(hand):
    h = hand("hold")
    h.frame({LMB}, SCENE)
    h.frame({LMB}, PANEL, frames=3)
    assert h.engine.hand.holds(h.engine) and math.dist(h.engine.hand.at, far(h, SCENE)) < 2e-3
    h.frame({LMB}, ASIDE)
    assert math.dist(h.engine.hand.at, far(h, ASIDE)) < 2e-3


def test_another_way_to_grab_counts_from_the_next_press(hand):
    h = hand("hold")
    h.frame({LMB}, SCENE)
    commands.run(h.session, "grab.drag")
    h.frame({LMB}, ASIDE)
    assert h.engine.hand.holds(h.engine) and h.engine.tool_force.radius == 0.0
    h.frame(())
    h.frame({LMB}, frames=2)
    assert not h.engine.hand.holds(h.engine) and h.engine.tool_force.drag > 0.0


def test_atoms_go_no_further_in_a_step_than_half_of_their_size(make_engine):
    """The rest of the way comes with the steps after it."""
    engine = make_engine(0)
    engine.set_potential("lennard_jones")
    sigma, (x, y) = engine.sigma, (engine.universe_w / 2, engine.universe_h / 2)
    engine.hand.take(engine, x, y, 5.0 * sigma)
    for step in range(1, 9):
        engine.hand.carry(engine, x + 3.0 * sigma, y)
        assert engine.hand.at[0] - x == pytest.approx(min(step * 0.5, 3.0) * sigma, abs=3e-3)


@pytest.mark.parametrize("walls", [False, True])
def test_nobody_is_carried_out_of_the_world(make_engine, walls):
    engine = make_engine(3000)
    engine.walls = walls
    left, bottom, right, top = engine.particles.bounds
    x, y = (left + right) / 2, (bottom + top) / 2
    engine.hand.take(engine, x, y, 200.0)
    taken = held(engine)
    low, high = (torch.tensor(corner, device=engine.device) for corner in ((left, bottom), (right, top)))
    for place in ((right * 3, y), (right * 3, -top * 9), (-right, -top)):
        engine.hand.carry(engine, *place)
        at = engine.pos[:3000][taken]
        assert len(at) > 50 and bool(((at > low) & (at < high)).all())
    engine.step(1e-3)
    engine.hand.let_go(engine)
    assert engine.live_count == 3000
    # What is taken at an edge does not go over it, but comes away from it
    engine.hand.take(engine, left + 10.0, y, 200.0)
    for x, wanted in ((left - 500.0, left + 10.0), (left + 300.0, left + 300.0)):
        engine.hand.carry(engine, x, y)
        assert engine.hand.at == (wanted, y)


def test_an_empty_place_holds_nobody(hand):
    h = hand("hold", count=0)
    h.frame({LMB}, SCENE)
    assert not h.engine.hand.holds(h.engine) and h.levels == 0


def test_what_the_card_offers(make_engine):
    """What a release does only to the hand that holds, which needs neither a strength nor a running time."""
    from particle_mesh.ui.tools import TOOLS
    session = make_session(make_engine(100))
    session.controls.tool, grab = "drag", TOOLS["drag"]
    session.playback.toggle()
    assert session.controls.grab == "hold" and session.controls.let_go == "on"
    for way in ("hold", "drag", "calm"):
        commands.run(session, f"grab.{way}")
        for key in ("on", "rest", "fly"):
            assert commands.COMMANDS[f"let_go.{key}"].enabled(session) == (way == "hold") == (not grab.note(session))
