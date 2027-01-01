"""What the tools of the scene do to real particles, from the press of the button to its release, and what undo makes of it."""
import math
from types import SimpleNamespace

import pytest
import torch

from fakes import CTRL, LMB, PANEL, RMB, SHIFT, FakeClock, FakeHook, Hands
from particle_mesh.kernels.interface import NO_FORCE
from particle_mesh.physics import emitters, state_io
from particle_mesh.physics.force_tools import FORCE_TOOLS
from particle_mesh.physics.pins import Pins
from particle_mesh.ui import brush, commands
from particle_mesh.ui.dialogs import Dialogs
from particle_mesh.ui.image_loader import ImageLoader
from particle_mesh.ui.kit.events import KeyPress, Wheel
from particle_mesh.ui.pending import take_state
from particle_mesh.ui.pictures import Pictures
from particle_mesh.ui.state import ResolutionRequest
from particle_mesh.ui.store import SceneFile
from support import add_disk, depths, let_it_arrive, make_session

BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])
PUSHERS = "attract", "repel", "stir", "drag"
GRABS = "hold", "drag", "calm"          # what the one tool Grab can do
SCENE, ASIDE = (0.5, 0.5), (0.53, 0.52)


class Hand:
    """A session with an engine, and a hand on the mouse and the keys. tool: a key of TOOLS, or one of GRABS. frame() is a
    frame of the app without a picture."""

    def __init__(self, engine, tool):
        self.engine = engine
        self.clock, self.hook = FakeClock(), FakeHook()
        self.session = make_session(engine, clock=self.clock)
        self.hands = Hands(self.session, self.hook, clock=self.clock)
        self.session.controls.tool = "drag" if tool in GRABS else tool
        self.session.controls.grab = tool if tool in GRABS else "hold"
        self.frame((), SCENE)

    def frame(self, held=None, cursor=None, key=None, frames=1):
        for _ in range(frames):
            self.hook.keys = [KeyPress(key)] if key else []
            self.hands.frame(held, cursor)
            if self.session.playback.steps_this_frame():
                self.engine.step(self.session.step_dt)

    def drag(self, frames=6, start=SCENE, end=ASIDE):
        for i in range(frames):
            t = i / max(frames - 1, 1)
            self.frame({LMB}, tuple(a + (b - a) * t for a, b in zip(start, end, strict=True)))

    def state(self):
        n = self.engine.num_active
        return [self.engine.pos[:n].clone(), self.engine.vel[:n].clone(), self.engine.masses[:n].clone()]

    @property
    def levels(self):
        return depths(self.session.history)[0]


def same(a, b):
    return all(map(torch.equal, a, b))


@pytest.fixture
def hand(make_engine):
    def make(tool, solver="pm", count=2000):
        engine = make_engine(count, solver)
        engine.set_param("gravity", engine.settings.param("gravity").low)
        return Hand(engine, tool)
    return make


def grant(h):
    """What the app does at the beginning of a frame (App._change_resolution), when a frame has said so."""
    request, h.session.controls.resolution = h.session.controls.resolution, ResolutionRequest()
    if request.solver:
        request.solver()


@pytest.mark.parametrize("waits", ["solver", "file", "force", "undo"])
@pytest.mark.parametrize("tool", ["paint", "erase", "attract", "repel", "stir", "hold", "drag", "throw", "stream", "pin"])
def test_a_press_while_something_else_is_on_its_way(hand, tool, waits, tmp_path):
    """What was asked for first happens first, and the tool neither fails nor leaves its force behind."""
    h = hand("throw" if tool == "stream" else tool)
    session = h.session
    session.controls.throw = "stream" if tool == "stream" else session.controls.throw
    if waits == "file":
        path = str(tmp_path / "scene.npz")
        state_io.write(state_io.collect(h.engine, {}), path)
        session.store.open(session, path)
        while not session.pending.waits:            # the thread reads it, and a frame takes it
            h.frame((), SCENE)
    elif waits == "solver":
        session.set_solver("nbody")
    else:
        session.set_potential("coulomb")
        if waits == "undo":
            session.finish_change()
            h.frame(())
            session.undo()
    assert session.pending.waits
    h.frame({LMB}, SCENE)
    assert not session.pending.waits
    h.drag(3)
    session.playback.toggle()
    h.frame({LMB})
    session.playback.toggle()
    h.drag(3)
    grant(h)
    h.frame((), ASIDE, frames=3)
    assert h.engine.tool_force == NO_FORCE and not h.engine.hand.holds(h.engine) and not h.engine.orbits.due
    assert h.engine.settings.solver == ("nbody" if waits == "solver" else "pm")
    assert h.engine.potential_type == ("coulomb" if waits == "force" else "gravity")
    if waits in ("force", "undo") and tool == "paint":
        assert h.engine.num_active > 2000, "the press still counts"


@pytest.mark.parametrize("tool", ["paint", "hold", "drag", "stir"])
def test_what_begins_to_wait_ends_the_use(hand, tool):
    """One that has not recorded yet, because the time stands still, would do so after the change."""
    h = hand(tool)
    h.session.playback.toggle()
    h.frame({LMB}, frames=2)
    h.session.set_solver("nbody")
    h.session.playback.toggle()
    h.drag(4)
    grant(h)
    h.frame({LMB}, frames=2)
    assert h.engine.solver.key == "nbody" and h.engine.tool_force == NO_FORCE and not h.engine.orbits.due
    assert not h.engine.hand.holds(h.engine)


def test_a_stream_knows_the_force_that_was_chosen_before(hand):
    """Atoms cannot be poured: they would lie on top of each other."""
    h = hand("throw", count=0)
    h.session.controls.throw = "stream"
    h.session.set_potential("lennard_jones")
    h.drag(8)
    assert h.engine.potential_type == "lennard_jones" and h.engine.num_active == 0
    h.frame(())
    h.engine.step(h.session.step_dt)
    let_it_arrive()
    assert h.engine.num_active > 0 and h.engine.crowding.value == pytest.approx(1.0), "one crystal flies off"


def test_another_program_is_no_release(hand):
    """Who changes to another window in the middle of a drag has not let go: nothing flies off, and no dialog opens there."""
    h = hand("throw")
    h.drag()
    h.hook.lost_focus = True
    h.frame()
    h.frame((), frames=2)
    assert h.engine.num_active == 2000 and h.levels == 0
    asked = []
    h.session.pictures = Pictures(ImageLoader(Dialogs(open=lambda *_: asked.append(1), save=None)), scan=lambda folder: [])
    h.session.controls.tool = "picture"
    h.frame({LMB})
    h.hook.lost_focus = True
    h.frame()
    h.frame((), frames=2)
    assert h.session.pictures.loader.opening is None and not asked


def test_a_pin_that_is_erased_after_a_key_comes_back(hand):
    """The change of a setting in the middle of a stroke is a level of its own, above that of the stroke."""
    h = hand("pin")
    place = h.session.camera.screen_to_world(*(a * b for a, b in zip(ASIDE, (h.session.camera.width, h.session.camera.height),
                                                                     strict=True)))
    h.session.pin(*place, 100.0)
    pins, levels = h.engine.pins.items, h.levels
    h.session.set_param("brush_radius", 10.0)
    h.frame({RMB}, SCENE, frames=2)
    h.session.edits.change("exposure", 2.0)
    h.session.edits.end_change()
    assert h.engine.pins.items == pins
    h.frame({RMB}, ASIDE, frames=2)
    assert not h.engine.pins
    h.frame(())
    while h.levels > levels:
        h.session.undo()
    assert h.engine.pins.items == pins
    while h.session.history.can_redo:
        h.session.redo()
    assert not h.engine.pins


def test_a_picture_waits_for_a_file(hand, tmp_path):
    """The file takes the place of the scene that it was meant for."""
    h, state = hand("attract"), None
    state = state_io.collect(h.engine, {})
    pictures = h.session.pictures
    pictures._placed = SimpleNamespace(name="a.png", placement=SimpleNamespace(lattice=None, turning=False, centre=(0, 0)))
    pictures._points = h.engine.pos[:50].cpu().numpy()
    h.session.pending.later("pm", lambda: take_state(h.session, state, SceneFile("a.npz")), "Opening")
    h.frame(())
    assert h.engine.num_active == 2000
    grant(h)
    h.frame(())
    assert h.engine.num_active == 2000 and not pictures.status.startswith("Placing")


@BOTH
@pytest.mark.parametrize("tool", PUSHERS)
def test_one_use_of_a_force_is_one_edit(hand, tool, solver):
    h = hand(tool, solver)
    before, level = h.state(), h.levels
    h.drag()
    assert h.engine.tool_force != NO_FORCE and h.levels == level + 1
    pushed = (h.state()[1] - before[1]).norm(dim=1).max()
    assert float(pushed) > 0.0
    h.frame(())
    assert h.engine.tool_force == NO_FORCE and h.levels == level + 1
    h.session.undo()
    assert h.session.notices.current.text.startswith(f"Undone: {FORCE_TOOLS[tool].label.lower()} (")
    # A frame of the scene alone lay before the first one of the force
    assert h.levels == level and h.engine.num_active == len(before[0])
    h.session.redo()
    assert h.levels == level + 1


def test_undo_brings_back_what_was_there_when_the_force_began(hand):
    h = hand("repel")
    before = h.state()
    h.hands.frame({LMB}, SCENE)                         # the frame of the press, up to its step
    assert same(h.state(), before) and h.engine.tool_force != NO_FORCE
    h.engine.step(h.session.step_dt)
    h.frame({LMB}, frames=3)
    h.frame(())
    assert not same(h.state(), before)
    h.session.undo()
    assert same(h.state(), before)


@pytest.mark.parametrize("end", ["release", "Esc", "focus", "scene", "force", "undo", "solver", "clear"])
def test_whatever_ends_it_lets_go(hand, end):
    h = hand("attract")
    h.drag()
    assert h.engine.tool_force != NO_FORCE
    session = h.session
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
    elif end == "undo":
        session.undo()
    elif end == "solver":
        session.set_solver("nbody")
        session.finish_change()
        assert h.engine.solver.key == "nbody"
    else:
        session.clear()
    assert h.engine.tool_force == NO_FORCE
    h.frame(() if end == "focus" else None, frames=2)   # the button is still down, but it needs another press
    assert h.engine.tool_force == NO_FORCE


def test_over_a_card_it_rests(hand):
    h = hand("attract")
    h.drag()
    h.frame({LMB}, PANEL)
    assert h.engine.tool_force == NO_FORCE
    h.frame({LMB}, SCENE)
    assert h.engine.tool_force != NO_FORCE and h.levels == 1


@pytest.mark.parametrize("scale", [0.1, 1.0, 4.0])
def test_a_grabbed_clump_follows_the_hand_at_any_speed_of_the_time(make_engine, scale):
    """The hand goes one radius per second of the clock. The clump stays within half a radius of it."""
    engine = make_engine(0)
    h = Hand(engine, "drag")
    session, camera = h.session, h.session.camera
    session.set_param("time_scale", scale)
    session.set_param("brush_radius", 120.0)
    add_disk(engine, *camera.screen_to_world(0.4 * camera.width, 0.5 * camera.height), 30.0 / camera.zoom, count=2000)
    engine.set_param("gravity", 100.0)                  # which makes the speeds of this scene high enough
    session.controls.ui_open = False
    seconds, step = 1.5, 120.0 / camera.width * h.clock.step
    apart = []
    for i in range(round(seconds / h.clock.step)):
        x = 0.4 + i * step
        h.frame({LMB}, (x, 0.5))
        if i % 20 == 19:
            middle = engine.pos[:engine.num_active].mean(dim=0).tolist()
            apart.append(math.dist(middle, camera.screen_to_world(x * camera.width, 0.5 * camera.height)) * camera.zoom)
    assert max(apart) < 60.0 and x > 0.4 + 170.0 / camera.width


def test_a_hand_that_rests_holds(hand):
    h = hand("drag")
    h.frame({LMB}, SCENE, frames=4)
    force = h.engine.tool_force
    assert force.drag > 0.0 and (force.vx, force.vy) == (0.0, 0.0)
    h.frame(())
    commands.run(h.session, "grab.calm")
    h.engine.vel[:h.engine.num_active] = 50.0
    h.frame({LMB}, SCENE, frames=60)
    camera = h.session.camera
    middle = torch.tensor(camera.screen_to_world(0.5 * camera.width, 0.5 * camera.height), device=h.engine.device)
    n = h.engine.num_active
    near = (h.engine.pos[:n] - middle).norm(dim=1) < 0.3 * h.engine.tool_force.radius
    speeds = h.engine.vel[:n].norm(dim=1)
    assert near.any() and float(speeds[near].max()) < 5.0 < 50.0 < float(speeds.max())


def test_a_swirl_turns_either_way(hand):
    h = hand("stir")
    h.frame((), ASIDE)                                  # there is no ring until the mouse has moved
    turns = []
    for side in "left", "right":
        commands.run(h.session, f"whirl.{side}")
        h.frame({LMB}, SCENE, frames=2)
        assert h.hands.canvas.ring.mark == side
        turns.append(h.engine.tool_force.turn)
        assert h.engine.tool_force.pull > 0.0
        h.frame(())
    assert turns[0] > 0.0 > turns[1]


@pytest.mark.parametrize("tool", PUSHERS)
def test_while_the_time_stands_still_nothing_happens(hand, tool):
    """Not to the particles and not to the history, until a single step comes: that one is an edit."""
    h = hand(tool)
    h.session.playback.toggle()
    before = h.state()
    h.drag()
    assert h.levels == 0 and h.engine.tool_force == NO_FORCE and same(h.state(), before)
    assert "N goes on by one step" in h.hands.canvas.tools[tool].note(h.session)
    h.hook.keys = [KeyPress("n")]
    h.hands.frame({LMB}, (0.54, 0.53))
    assert h.levels == 1 and h.engine.tool_force != NO_FORCE and same(h.state(), before)        # it is recorded first
    assert h.session.playback.steps_this_frame() == 1
    h.engine.step(h.session.step_dt)
    assert not same(h.state(), before)
    after = h.state()
    h.frame({LMB}, frames=3)
    assert same(h.state(), after) and h.engine.tool_force == NO_FORCE
    h.session.undo()
    assert same(h.state(), before)


def test_the_strength_and_an_empty_world(hand):
    h = hand("attract")
    h.frame({LMB}, SCENE, frames=2)
    usual = h.engine.tool_force.pull
    h.session.set_param("tool_strength", 3.0)
    h.frame({LMB})
    assert h.engine.tool_force.pull == pytest.approx(3.0 * usual, rel=1e-3)
    h.session.clear()
    level = h.levels
    h.frame(())
    h.drag()
    assert h.levels == level and h.engine.tool_force == NO_FORCE


# ---- throwing and pouring

def world(h, place):
    camera = h.session.camera
    return camera.screen_to_world(place[0] * camera.width, place[1] * camera.height)


@pytest.fixture
def thrower(hand):
    """Nothing in the world, and a brush that adds a few hundred particles."""
    def make(solver="pm", potential="gravity", **controls):
        h = hand("throw", solver, count=0)
        h.engine.set_potential(potential)
        for key, value in {"radius": 60.0, "spawn_density": 0.05, **controls}.items():
            setattr(h.session.controls, key, value)
        return h
    return make


@BOTH
@pytest.mark.parametrize("shape", emitters.SHAPES)
def test_a_throw_flies_the_way_it_was_dragged(thrower, solver, shape):
    h = thrower(solver, shape=shape)
    count = brush.count(h.session)
    h.drag(4, SCENE, ASIDE)
    assert h.engine.num_active == 0 and h.levels == 0           # nothing before the release
    ring, camera = h.hands.canvas.ring, h.session.camera
    assert ring.centre == pytest.approx((SCENE[0] * camera.width, (1.0 - SCENE[1]) * camera.height), abs=0.6)
    assert ring.arrow == pytest.approx(((ASIDE[0] - SCENE[0]) * camera.width, (SCENE[1] - ASIDE[1]) * camera.height), abs=0.6)
    h.frame(())
    engine = h.engine
    assert engine.num_active == count and h.levels == 1 and h.hands.canvas.ring.arrow is None
    middle = torch.tensor(world(h, SCENE), device=engine.device)
    assert float((engine.pos[:count] - middle).norm(dim=1).max()) < 1.2 * 60.0 / camera.zoom
    mean = engine.vel[:count].mean(dim=0)
    wanted = [(b - a) / (60.0 / camera.zoom) * engine.potential.speed_scale(engine.force_params, count)
              for a, b in zip(world(h, SCENE), world(h, ASIDE), strict=True)]
    assert mean.tolist() == pytest.approx(wanted, abs=0.1 * math.hypot(*wanted))
    # What is round turns besides, clockwise. A bar does not
    off, own = engine.pos[:count] - engine.pos[:count].mean(dim=0), engine.vel[:count] - mean
    spin = float((off[:, 0] * own[:, 1] - off[:, 1] * own[:, 0]).mean())
    if emitters.SHAPES[shape].turns:
        assert spin < 0.0
    else:
        assert float(own.norm(dim=1).mean()) < 0.1 * math.hypot(*wanted)
    h.session.undo()
    assert engine.num_active == 0


@pytest.mark.parametrize("mode", ["once", "stream"])
def test_a_drag_without_a_direction_throws_nothing_and_says_how(thrower, mode):
    h = thrower(throw=mode)
    h.frame({LMB}, SCENE, frames=5)
    h.frame(())
    assert h.engine.num_active == 0 and h.levels == 0 and "drag" in h.session.notices.current.text.lower()


def test_a_throw_that_is_cancelled_or_ends_over_a_card(thrower):
    h = thrower()
    h.drag(4)
    h.frame(key="escape")
    h.frame(())
    assert h.engine.num_active == 0 and h.levels == 0
    h.drag(4)
    h.frame({LMB}, PANEL)
    h.frame(())
    assert h.engine.num_active > 0 and h.levels == 1            # as it was aimed when it left the scene


def test_atoms_fly_as_a_crystal_and_cannot_be_poured(thrower):
    h = thrower(potential="lennard_jones", radius=150.0, throw="stream", shape="ring")
    is_on, can = (lambda key: commands.COMMANDS[key].active(h.session)), (lambda key: commands.COMMANDS[key].enabled(h.session))
    assert not can("throw.stream") and is_on("throw.once") and not can("shape.ring") and is_on("shape.disk")
    h.session.controls.spawn_vel = 0.0
    h.drag(4)
    h.frame(())
    there = h.engine.pos[:h.engine.num_active, 0] > 0.0
    vel = h.engine.vel[:h.engine.num_active][there]
    assert len(vel) > 5 and float(vel.mean(dim=0)[0]) > 0.0
    assert float(vel.std(dim=0).max()) < 0.2 * float(vel.norm(dim=1).mean())


@BOTH
def test_a_stream_pours_while_it_is_held(thrower, solver):
    h = thrower(solver, throw="stream", spawn_rate=20.0, spawn_density=0.02)
    rate, frames = 20.0 * brush.count(h.session), 40
    h.frame({LMB}, SCENE)
    h.frame({LMB}, ASIDE, frames=frames)
    dt, engine = h.session.step_dt, h.engine
    assert engine.num_active == pytest.approx(rate * dt * frames, abs=2) and h.levels == 1
    direction = [b - a for a, b in zip(world(h, SCENE), world(h, ASIDE), strict=True)]
    vel = engine.vel[:engine.num_active].mean(dim=0).tolist()
    across = vel[0] * direction[1] - vel[1] * direction[0]
    assert h.hands.canvas.ring.radius == pytest.approx(brush.MOUTH * 60.0)
    assert not any(commands.COMMANDS[f"shape.{key}"].enabled(h.session) for key in emitters.SHAPES)
    assert abs(across) < 0.2 * math.hypot(*vel) * math.hypot(*direction) and vel[0] > 0.0
    # Paused it is dry, and one step gives what belongs to one
    h.session.playback.toggle()
    n = engine.num_active
    h.frame({LMB}, frames=5)
    assert engine.num_active == n
    h.frame({LMB}, key="n")
    assert engine.num_active == pytest.approx(n + rate * dt, abs=1.01)
    h.frame(())
    assert h.levels == 1
    h.session.undo()
    assert engine.num_active == 0


@pytest.mark.parametrize("key,param", [(CTRL, "spawn_density"), (SHIFT, "brush_radius")])
def test_a_wheel_in_a_stroke_counts_at_once(hand, key, param):
    """More come from then on, whatever the press began with."""
    def spray(notches):
        h = hand("paint", count=0)
        h.session.set_param("spawn_density", 0.01)
        h.session.set_param("spawn_rate", h.session.settings.param("spawn_rate").high)
        h.frame({LMB}, SCENE, frames=2)
        before = h.engine.num_active
        h.hook.wheel = Wheel(**{"ctrl" if key == CTRL else "shift": notches})
        h.frame({LMB}, SCENE, frames=30)
        return h.engine.num_active - before
    usual, more = spray(0.0), spray(2.0)
    factor = 1.3 ** 2 if param == "spawn_density" else 1.2 ** 4
    assert usual > 0 and more == pytest.approx(factor * usual, rel=0.05)


def test_a_stream_runs_dry_when_the_world_is_full(make_engine):
    engine = make_engine(0, "nbody", nbody_max_particles=300)
    h = Hand(engine, "throw")
    for key, value in {"radius": 60.0, "throw": "stream", "spawn_rate": 1000.0}.items():
        setattr(h.session.controls, key, value)
    h.frame({LMB}, SCENE)
    h.frame({LMB}, ASIDE, frames=30)
    assert engine.num_active == engine.capacity() == 300
    assert h.session.notices.current.level == "warning" and h.levels == 1
    h.session.engine.editor.remove_particles(*world(h, ASIDE), 1000.0)
    h.frame({LMB}, frames=5)
    h.frame(())                                         # it has ended with that, and nothing is thrown instead
    assert engine.num_active < 300


def test_a_stamp_is_one_however_long_it_is_held(hand):
    h = hand("paint", count=0)
    commands.run(h.session, "paint.stamp")
    h.session.controls.spawn_density = 0.05
    h.drag(20)
    count = brush.count(h.session)
    assert h.engine.num_active == count and h.levels == 1
    commands.run(h.session, "paint.spray")
    h.frame(())
    h.drag(20)
    assert h.engine.num_active > 2 * count and h.levels == 2


def test_a_line_lies_as_its_angle_says(hand):
    h = hand("paint", count=0)
    commands.run(h.session, "shape.line")
    h.session.set_param("brush_angle", 30.0)
    h.session.playback.toggle()
    h.frame((), ASIDE)
    h.frame({LMB}, SCENE)
    off = h.engine.pos[:h.engine.num_active] - h.engine.pos[:h.engine.num_active].mean(dim=0)
    along = torch.atan2((2.0 * off[:, 0] * off[:, 1]).mean(), (off[:, 0] ** 2 - off[:, 1] ** 2).mean()) / 2.0
    assert math.degrees(float(along)) == pytest.approx(30.0, abs=1.0)
    ring = h.hands.canvas.ring
    assert math.degrees(ring.angle) == pytest.approx(30.0) and ring.radius > 10.0 * ring.half_height > 0.0


# ---- pins

@BOTH
def test_a_click_pins_a_mass_and_a_click_on_it_removes_it(hand, solver):
    h = hand("pin", solver, count=5000)
    level = h.levels
    h.frame({LMB}, frames=3)
    h.frame(())
    (pin,) = h.engine.pins.items
    assert pin.mass == pytest.approx(50.0) and h.levels == level + 1 and h.engine.num_active == 5000
    assert (pin.x, pin.y) == pytest.approx(world(h, SCENE))
    h.session.set_param("pin_mass", 10.0)               # of the next one: this one keeps what it has
    h.frame({LMB}, ASIDE)
    h.frame(())
    assert [pin.mass for pin in h.engine.pins.items] == pytest.approx([50.0, 500.0]) and h.levels == level + 2
    near = SCENE[0] + 5.0 / h.session.camera.width, SCENE[1]
    h.frame({LMB}, near)
    h.frame(())
    assert [pin.mass for pin in h.engine.pins.items] == pytest.approx([500.0]) and h.levels == level + 3
    for count in 2, 1, 0:
        h.session.undo()
        assert len(h.engine.pins) == count
    assert h.engine.num_active == 5000
    h.session.redo()
    assert len(h.engine.pins) == 1


def test_pins_have_the_charge_of_the_brush(hand):
    h = hand("pin")
    h.session.set_potential("coulomb")
    signs = []
    for charge in "+", "-", "mixed", "mixed":
        h.session.controls.brush_charge = charge
        h.frame((), ASIDE)
        signs.append(h.hands.canvas.ring.mark)
        h.frame({LMB}, (0.4 + 0.05 * len(signs), 0.5))
    assert [pin.mass > 0.0 for pin in h.engine.pins.items] == [True, False, True, False]
    assert signs == ["plus", "minus", "plus", "minus"]
    h.session.set_potential("gravity")
    h.session.finish_change()
    assert all(pin.mass > 0.0 for pin in h.engine.pins.items)


def test_where_and_how_many_pins_there_can_be(hand):
    h = hand("pin")
    camera = h.session.camera
    before, camera.cam_x = camera.cam_x, -camera.width / camera.zoom
    h.frame({LMB})
    assert not h.engine.pins and h.session.notices.current.text == "Outside the world"
    camera.cam_x = before
    for i in range(Pins.MOST + 1):
        h.frame(())
        h.frame({LMB}, (0.35 + 0.02 * i, 0.5))
    assert len(h.engine.pins) == Pins.MOST and "16 pins" in h.session.notices.current.text
    assert commands.COMMANDS["tool.pin"].enabled(h.session)
    h.session.set_potential("lennard_jones")
    h.session.finish_change()
    assert not h.engine.pins and not commands.COMMANDS["tool.pin"].enabled(h.session)
    h.frame(())
    h.frame({LMB})
    assert not h.engine.pins and "long range" in h.session.notices.current.text


@pytest.mark.parametrize("empty", [False, True])
def test_the_eraser_takes_pins_too_as_one_edit(hand, empty):
    h = hand("pin", count=20_000)
    for at in SCENE, ASIDE:
        h.frame({LMB}, at)
        h.frame(())
    if empty:
        h.engine.editor.remove_particles(h.engine.universe_w / 2, h.engine.universe_h / 2, 1e6)
    pins, count, level = h.engine.pins.items, h.engine.live_count, h.levels
    h.session.controls.tool = "erase"
    h.session.controls.radius = 0.02 * h.session.camera.width        # one after the other
    h.drag(frames=8)
    h.frame(())
    assert not h.engine.pins and h.levels == level + 1
    h.session.undo()
    assert h.engine.pins.items == pins and h.engine.live_count == count
    h.session.redo()
    assert not h.engine.pins


def test_a_pin_in_an_empty_scene_weighs_as_if_it_were_full(hand):
    h = hand("pin")
    h.session.clear()
    h.frame({LMB})
    assert h.engine.pins.items[0].mass == pytest.approx(max(1.0, 0.01 * h.engine.scene.count))
