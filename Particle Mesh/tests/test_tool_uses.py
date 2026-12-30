"""What the tools of the scene do to real particles, from the press of the button to its release, and what undo makes of it."""
import math

import pytest
import torch

from fakes import LMB, PANEL, FakeClock, FakeHook, Hands
from particle_mesh.kernels.interface import NO_FORCE
from particle_mesh.ui import commands
from particle_mesh.ui.kit.events import KeyPress
from support import add_disk, depths, make_session

BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])
PUSHERS = "attract", "repel", "stir", "drag"
SCENE, ASIDE = (0.5, 0.5), (0.53, 0.52)


class Hand:
    """A session with an engine, and a hand on the mouse and the keys. frame() is a frame of the app without a picture."""

    def __init__(self, engine, tool):
        self.engine = engine
        self.clock, self.hook = FakeClock(), FakeHook()
        self.session = make_session(engine, clock=self.clock)
        self.hands = Hands(self.session, self.hook, clock=self.clock)
        self.session.controls.tool = tool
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
    assert h.session.notices.current.text.startswith(f"Undone: {h.hands.canvas.tools[tool].label.lower()} (")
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
