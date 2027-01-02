"""Bodies of springs in the hand: what the brush, a throw and a picture lay, in both lattices, and what the program says about it.
The law of the springs is in test_near, a scene that becomes a blob in test_springs."""
import json
import math
import os

import numpy as np
import pytest
import torch

from fakes import CTRL, LMB, SHIFT
from particle_mesh.physics.emitters import LINE_WIDTH, RING_HOLE, SHAPES, half_length
from particle_mesh.physics.lattice import BODY_JITTER, ORIGIN, BodyLattice, place_count
from particle_mesh.physics.registry import LATTICES
from particle_mesh.physics.strokes import Stroke
from particle_mesh.ui import brush, commands, readouts
from particle_mesh.ui.adapters import ParamValue
from particle_mesh.ui.image_loader import Placement, SourceImage, places_of
from particle_mesh.ui.tools import TOOLS
from support import DEVICE, WORLD_H, WORLD_W, Beside, add_disk, let_it_arrive, make_session
from test_tool_uses import ASIDE, SCENE, Hand, world

DT = 1.0 / 120.0
CX, CY = WORLD_W / 2.0, WORLD_H / 2.0
MIDDLE = torch.tensor((CX, CY), device=DEVICE)
BOTH_LATTICES = pytest.mark.parametrize("lattice", LATTICES)
JOINED = {"disk", "ring", "block", "line"}


@pytest.fixture
def springs(make_engine):
    """An empty world with the force between neighbours."""
    def make(lattice="hexagonal", solver="pm", **settings):
        engine = make_engine(0, solver, **settings)
        engine.set_potential("springs")
        engine.lattice = lattice
        return engine
    return make


def laid(engine):
    """(positions, bodies) of those in the world."""
    n = engine.num_active
    there = engine.pos[:n, 0] >= 0.0
    return engine.pos[:n][there], engine.particles.ties[:n, 0][there] >> 1


def brush_over(engine, path, radius=150.0, **options):
    """One press, held along this way of (x, y) from the middle of the world."""
    stroke = Stroke(engine, radius, 100, **options)
    stroke.begin(CX + path[0][0], CY + path[0][1])
    for x, y in path[1:]:
        stroke.spray(CX + x, CY + y, DT)
    stroke.end()


def nearest(pos):
    """How far each is from its nearest neighbour. Not by the quick way of cdist, which is off by 0.2 units here."""
    return torch.cdist(pos, pos, compute_mode="donot_use_mm_for_euclid_dist").fill_diagonal_(math.inf).min(1).values


def turned_back(pos, angle):
    """From the middle of the world, in the frame of a shape that is turned."""
    (x, y), c, s = (pos - MIDDLE).unbind(1), math.cos(angle), math.sin(angle)
    return x * c + y * s, y * c - x * s


# ---- what a shape covers

@pytest.mark.parametrize("key", SHAPES)
@pytest.mark.parametrize("way", [(0.0, 0.0), (0.7, 0.0), (0.0, -1.3), (1.1, 0.4)])
def test_what_a_shape_sweeps(key, way):
    """Against a stamp at each of very many places along the way."""
    shape, rng = SHAPES[key], np.random.default_rng(3)
    x, y = rng.uniform(-1.5, 2.5, 4000), rng.uniform(-2.5, 1.7, 4000)
    expected = np.zeros(4000, dtype=bool)
    for t in np.linspace(0.0, 1.0, 2001):
        u, v = x - t * way[0], y - t * way[1]
        if shape.half_width:
            expected |= (np.abs(u) <= half_length(shape.half_width)) & (np.abs(v) <= shape.half_width)
        else:
            expected |= (np.hypot(u, v) <= 1.0) & (np.hypot(u, v) >= shape.hole)
    assert 0 < expected.sum() < 4000
    assert (shape.covers(x, y, *way) != expected).sum() <= 2            # at the very edge, between two of those places


# ---- a stamp

@BOTH_LATTICES
@pytest.mark.parametrize("key", sorted(JOINED))
def test_a_stamp_is_one_body_at_rest(springs, lattice, key):
    """It has the shape, is turned with it, and every neighbour is where the springs want it."""
    engine, angle = springs(lattice), 0.4
    brush_over(engine, [(0.0, 0.0)], shape=SHAPES[key], angle=angle)
    pos, body = laid(engine)
    assert len(body.unique()) == 1 and int(body[0]) > 0
    count = place_count(SHAPES[key], 150.0, engine.spacing, lattice == "square")
    assert len(pos) == pytest.approx(count, rel=0.03, abs=6)
    x, y = (t / 150.0 for t in turned_back(pos, angle))
    r, slack = torch.hypot(x, y), 0.002
    assert float(r.max()) <= 1.0 + slack
    if key == "ring":
        assert float(r.min()) >= RING_HOLE - slack
    if key == "line":
        assert float(y.abs().max()) <= LINE_WIDTH + slack and float(x.max()) > 0.9
    if key == "block":
        # Its rows lie along its edges
        row = y * 150.0 / (engine.spacing * (1.0 if lattice == "square" else math.sqrt(0.75)))
        assert float((row - row.round()).abs().max()) < 0.03 and float(x.abs().max()) < math.sqrt(0.5) + slack
    shaken = 2.0 * math.sqrt(2.0) * BODY_JITTER             # two neighbours, each to its corner
    assert float((nearest(pos) / engine.spacing - 1.0).abs().max()) < shaken + 1e-3
    before = engine.pos[:engine.num_active].clone()
    for _ in range(60):
        engine.step(DT)
    assert float((engine.pos[:len(before)] - before).abs().max()) < shaken * engine.spacing      # into their places


def test_each_press_is_a_body_of_its_own(springs):
    """The second takes only the places that are free, and neither throws the other off."""
    engine = springs()
    brush_over(engine, [(0.0, 0.0)])
    brush_over(engine, [(200.0, 7.0)])
    pos, body = laid(engine)
    first, second = body.unique(return_counts=True)[1].tolist()
    assert second < 0.9 * first
    assert float(nearest(pos).min()) > (0.8 - 2.0 * BODY_JITTER) * engine.spacing
    for _ in range(120):
        engine.step(DT)
    assert len(laid(engine)[0]) == first + second
    assert float(engine.vel[:engine.num_active].norm(dim=1).max()) < 100.0
    brush_over(engine, [(0.0, 0.0)], radius=40.0)
    assert len(laid(engine)[0]) == first + second                       # no room there


@BOTH_LATTICES
def test_a_fast_stroke_leaves_no_gap(springs, lattice):
    counts = []
    for frames in (1, 2, 30):
        engine = springs(lattice)
        brush_over(engine, [(600.0 * i / frames, 250.0 * i / frames) for i in range(frames + 1)], shape=SHAPES["block"],
                   angle=0.3)
        pos, body = laid(engine)
        assert len(body.unique()) == 1
        counts.append(len(pos))
    assert counts[0] == counts[1] == counts[2] > 1000


def test_while_the_button_is_down_the_blob_stands_still(springs):
    """Whatever hits it. On release it is as free as any other."""
    engine = springs()
    brush_over(engine, [(-320.0, 0.0)], radius=100.0, drift=(900.0, 0.0))
    stroke = Stroke(engine, 150.0, 100)
    stroke.begin(CX, CY)
    mine = engine.particles.ties[:engine.num_active, 0] >> 1 == engine.near.still
    before = engine.pos[:engine.num_active].clone()
    assert engine.near.still > 0 and mine.any() and not mine.all()
    for _ in range(40):
        stroke.spray(CX, CY, DT)
        engine.step(DT)
    went = (engine.pos[:len(before)] - before).norm(dim=1)
    assert float(went[mine].max()) == 0.0 and float(went[~mine].min()) > 30.0 and not engine.vel[:len(before)][mine].any()
    stroke.end()
    assert engine.near.still == 0
    for _ in range(40):
        engine.step(DT)
    assert float((engine.pos[:len(before)] - before)[mine][:, 0].mean()) > 5.0


@BOTH_LATTICES
def test_at_an_edge_and_from_far_away(springs, lattice):
    """Nobody lands outside the world or the walls, and the numbers of a place fit into its tie."""
    engine = springs(lattice)
    brush_over(engine, [(-CX, -CY)], shape=SHAPES["block"], angle=0.7)
    pos, _ = laid(engine)
    assert bool(engine.particles.on_mesh(pos).all()) and 50 < len(pos)
    engine.clear()
    engine.set_param("spacing", engine.settings.param("spacing").high)
    brush_over(engine, [(-1e5, 0.0)], radius=1e5)
    ties = engine.particles.ties[:engine.num_active].long()
    row, column = (ties[:, 1] >> 16) - ORIGIN, (ties[:, 1] & 0xffff) - ORIGIN
    assert engine.num_active > 1000 and max(int(row.abs().max()), int(column.abs().max())) < 1000
    engine.clear()
    engine.set_param("box_size", 1000.0)
    engine.walls = True
    engine.step(DT)
    brush_over(engine, [(500.0, 0.0)])
    pos, _ = laid(engine)
    assert bool(engine.particles.inside(pos).all()) and 10 < len(pos) < place_count(SHAPES["disk"], 150.0, engine.spacing)


def test_the_lattice_that_is_chosen_is_for_a_whole_scene_too(make_engine):
    engine = make_engine(0)
    add_disk(engine, CX, CY, 300.0, count=20_000)
    engine.lattice = "square"
    engine.set_potential("springs")
    n = engine.num_active
    assert bool((engine.particles.ties[:n, 0] & 1 == 1).all())
    assert n == pytest.approx(math.pi * 300.0 ** 2 / engine.spacing ** 2, rel=0.15)
    near = nearest(engine.pos[:n]) / engine.spacing                     # at the edge some have a diagonal one only
    assert float((near - 1.0).abs().median()) < 1e-3 and 0.999 < float(near.min()) and float(near.max()) < 1.415


def test_a_picture_is_one_body(springs):
    """Places within its frame, more of them where it is brighter."""
    brightness = np.ones((40, 60), np.float32)
    brightness[:, :30] = 0.0
    lattice = BodyLattice((WORLD_W, WORLD_H), 12.0, (CX, CY), 7, square=True)
    placement = Placement((CX, CY), (600, 400), 1.0, 1.0, (0.0, 0.0, WORLD_W, WORLD_H), 0, lattice=lattice)
    sites = places_of(SourceImage("half", "half", brightness, 0.5), placement)
    x, y = lattice.middles(sites.T)
    assert len(sites) == pytest.approx(300.0 * 400.0 / 144.0, rel=0.08)
    assert x.min() >= CX - 7.0 and x.max() < CX + 300.0 and np.abs(y - CY).max() <= 200.0
    engine = springs()
    for piece in np.array_split(sites, 3):
        engine.editor.add_places(lattice, piece.T)
    pos, body = laid(engine)
    assert len(pos) == len(sites) and body.unique().tolist() == [7]


# ---- with the mouse

@pytest.fixture
def hand(springs):
    def make(tool="paint", lattice="hexagonal", solver="pm", **controls):
        h = Hand(springs(lattice, solver), tool)
        for key, value in {"radius": 60.0, **controls}.items():
            setattr(h.session.controls, key, value)
        return h
    return make


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_two_blobs_and_back(hand, solver):
    """The example of the user: one blob, another, and one that is thrown at them. Each is one undo."""
    h = hand(solver=solver)
    engine, session = h.engine, h.session
    h.frame({LMB}, SCENE, frames=5)
    h.frame(())
    one = engine.num_active
    h.frame({LMB}, (0.5, 0.75), frames=5)
    h.frame(())
    assert h.levels == 2 and len(laid(engine)[1].unique()) == 2
    session.controls.tool = "throw"
    h.drag(4, (0.35, 0.5), (0.35 + 60.0 / session.camera.width, 0.5))
    h.frame((), frames=2)
    _, body = laid(engine)
    speed = engine.vel[:engine.num_active][engine.particles.ties[:engine.num_active, 0] >> 1 == body.max()].mean(0)
    sound = engine.spacing * math.sqrt(engine.stiffness)
    assert h.levels == 3 and speed.tolist() == pytest.approx([0.5 * sound, 0.0], rel=0.02, abs=1.0)
    for _ in range(90):
        h.frame(())
        let_it_arrive()
    assert len(laid(engine)[0]) == len(body) and bool(torch.isfinite(engine.pos[:engine.num_active]).all())
    session.undo()
    session.undo()
    assert engine.num_active == one and h.levels == 1 and len(laid(engine)[1].unique()) == 1


def test_undo_in_the_middle_of_a_stroke_frees_nobody_else(hand):
    h = hand()
    h.frame({LMB}, SCENE, frames=3)
    assert h.engine.near.still > 0
    h.session.undo()
    assert h.engine.near.still == 0 and h.engine.num_active == 0


def test_painting_while_the_time_stands_still(hand):
    h = hand()
    h.session.playback.toggle()
    h.drag(5)
    h.frame(())
    before = h.engine.pos[:h.engine.num_active].clone()
    h.frame((), frames=5)
    assert len(before) > 50 and torch.equal(h.engine.pos[:h.engine.num_active], before)


def test_what_is_possible_and_what_is_said(hand):
    h = hand("throw", throw="stream", shape="cloud", grab="hold")
    session, engine = h.session, h.engine
    can, why = (lambda key: commands.COMMANDS[key].enabled(session)), (lambda key: commands.COMMANDS[key].why_not(session))
    assert all(can(f"shape.{key}") == (key in JOINED) for key in SHAPES) and "disk" in why("shape.cloud")
    assert brush.shape(session).key == "disk" and not brush.pours(session)
    assert not can("throw.stream") and why("throw.stream") == "Springs are thrown one blob at a time"
    for key, word in (("spawn_velocity", "at rest"), ("spawn_rate", "at once"), ("spawn_density", "spacing")):
        assert word in ParamValue(session, key).idle
    assert "blob of about" in readouts.stamp(session) and readouts.brush_count(session).endswith("particles")
    assert TOOLS["drag"].note(session).startswith("Pull slowly")
    session.playback.toggle()
    assert TOOLS["drag"].note(session).startswith("Paused")
    session.playback.toggle()
    for key in ("view_potential", "arrows", "gas.isothermal", "physics.x2"):
        assert not can(key) and why(key) == "Not with springs"          # whatever the solver
    add_disk(engine, CX, CY, 100.0)
    h.frame({LMB}, SCENE)
    session.controls.tool = "paint"
    h.frame(())
    h.frame({LMB}, SCENE)
    h.frame(())
    let_it_arrive()
    h.frame(())
    assert "No free room here" in session.notices.current.text
    engine.set_potential("lennard_jones")
    assert "atoms" in why("throw.stream") and not can("shape.ring") and not can("lattice.square")


def test_the_time_says_when_it_is_held_up(hand):
    h = hand()
    session = h.session
    readout = readouts.BY_KEY["springs"].text
    assert readout(session) == "" and "springs" in readouts.NOTES["force"]
    session.set_param("time_scale", 10.0)
    assert readout(session) == "Time runs at most 5.7x with these springs"
    session.set_param("stiffness", 2000.0)
    assert readout(session) == ""
    h.engine.set_potential("gravity")
    assert readout(session) == ""


def test_the_spacing_is_for_an_empty_world(hand):
    """Or the springs that are there would tear or jump. The wheel changes it where it would change the density of the brush,
    and with a blob there how stiff it is. Both can be undone, or an undo of the clearing would bring back a blob that does not
    fit."""
    h = hand()
    session, engine, canvas = h.session, h.engine, h.hands.canvas
    value = ParamValue(session, "spacing")
    h.frame({LMB}, SCENE)
    h.frame((), frames=2)
    assert value.idle.startswith("Clear the world")
    h.hook.wheel = type(h.hook.wheel)(0.0, 1.0)
    h.frame({CTRL})
    assert engine.spacing == 12.0 and engine.stiffness == pytest.approx(1.3 * 20_000.0)
    assert canvas.tag[0] == "Stiffness (k) 26 k per s\u00b2"
    session.undo()
    assert engine.stiffness == 20_000.0
    h.hook.wheel = type(h.hook.wheel)(0.0, 0.0, 1.0)
    h.frame({SHIFT})
    assert session.controls.radius == pytest.approx(72.0)
    session.clear()
    h.hook.wheel = type(h.hook.wheel)(0.0, 1.0)
    h.frame({CTRL})
    assert engine.spacing == pytest.approx(12.0 / 1.3 ** 0.5) and canvas.tag[0].startswith("Spacing 10.5 units")
    session.undo()
    assert engine.spacing == 12.0 and engine.num_active == 0
    session.undo()
    assert engine.num_active > 0


def test_the_lattice_is_for_the_next_blob(hand):
    """No edit, like the settings of the brush; the usual settings bring it back."""
    h = hand()
    session, engine = h.session, h.engine
    levels = h.levels
    commands.run(session, "lattice.square")
    session.edits.end_change()
    assert engine.lattice == "square" and h.levels == levels and session.edits.differs("force")
    assert session.edits.usual_texts("force") == "Lattice Hexagonal"
    h.frame({LMB}, SCENE)
    h.frame(())
    commands.run(session, "lattice.hexagonal")
    h.frame({LMB}, (0.3, 0.3))
    h.frame(())
    kinds = engine.particles.ties[:engine.num_active, 0].unique() & 1
    assert sorted(kinds.tolist()) == [0, 1] and commands.COMMANDS["lattice.hexagonal"].active(session)


def test_a_hand_takes_a_blob_and_lets_it_go(hand):
    """The whole of it, slowly, with the tool and not with the engine alone. And who is not held goes on."""
    h = hand()
    h.frame({LMB}, SCENE, frames=2)
    h.frame(())
    n, session = h.engine.num_active, h.session
    middle = h.engine.pos[:n].mean(0)
    session.controls.tool = "drag"
    way = 80
    h.drag(way, SCENE, ASIDE)
    target = torch.tensor(world(h, ASIDE), device=DEVICE) - torch.tensor(world(h, SCENE), device=DEVICE)
    h.frame({LMB}, ASIDE, frames=60)
    assert float((h.engine.pos[:n].mean(0) - middle - target).norm()) < 15.0
    h.frame((), frames=2)
    assert not h.engine.hand.holds(h.engine) and h.levels == 2
    session.undo()
    assert float((h.engine.pos[:n].mean(0) - middle).norm()) < 0.1


def test_settings_of_the_spring_section(make_engine):
    """In a session that has just begun, so that none is missing from the card (test_screens looks at the card itself)."""
    engine = make_engine(0)
    session = make_session(engine)
    for key in LATTICES:
        command = commands.COMMANDS[f"lattice.{key}"]
        assert not command.enabled(session) and command.why_not(session) == "Only with springs"
    engine.set_potential("springs")
    assert all(commands.COMMANDS[f"lattice.{key}"].enabled(session) for key in LATTICES)


# ---- on the laptop

@pytest.mark.skipif(DEVICE.type == "cpu", reason="there may be no Vulkan")
def test_with_taichi_on_vulkan():
    """What is held has to keep its own speed there, too: painted blobs burst when they were let go."""
    run = Beside(os.path.join(os.path.dirname(os.path.abspath(__file__)), "headless_vulkan.py"), timeout=120).result()
    assert run.returncode == 0, run.stderr[-2000:]
    found = json.loads(run.stdout.splitlines()[-1])
    if "vulkan" not in found["arch"]:
        pytest.skip(f"Taichi started on {found['arch']}")
    for blob in found["runs"]:
        assert blob["rest"] < 5.0 and blob["way"] == pytest.approx([120.0, 0.0], abs=15.0)
        assert blob["there"] > 1.9 * blob["painted"] and blob["fastest"] < 1500.0
