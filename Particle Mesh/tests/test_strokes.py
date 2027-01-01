"""Painting: a click is one disk, a held brush adds by the second, and the particles of a stroke are found again whatever
happens to the arrays meanwhile."""
import math

import pytest
import taichi as ti
import torch

from fakes import FakeClock, Hands
from particle_mesh.kernels.interface import ALIVE_MIN
from particle_mesh.physics import particles as P
from particle_mesh.physics import spawner
from particle_mesh.physics.orbits import turn_with
from particle_mesh.physics.outcome import Outcome
from particle_mesh.physics.snapshots import restore, snapshot
from particle_mesh.physics.strokes import NBODY_SHARE, Stroke
from support import DEVICE, WORLD_H, WORLD_W, SlowEvent, add_disk, make_session

DT = 1.0 / 120.0
CX, CY = WORLD_W / 2, WORLD_H / 2
RADIUS, DISK = 150.0, 20000
BACKENDS = pytest.mark.parametrize("solver,backend", [("pm", "auto"), ("pm", "torch"), ("nbody", "auto")])


# ---- how much

@pytest.fixture
def paint(make_engine):
    """paint(held, fps, dx=0.0): hold the real brush for `held` seconds, moving by dx (of the window) in all; returns the
    session. Without steps, as while paused."""
    def paint(held, fps, dx=0.0, **settings):
        session = make_session(make_engine(0, **settings))
        hands = Hands(session, clock=FakeClock(1.0 / fps))
        frames = round(held * fps) + 1
        for i in range(frames + 1):
            cursor = 0.5 + dx * min(i, frames - 1) / max(1, frames - 1), 0.5
            hands.frame({ti.ui.LMB} if i < frames else (), cursor)
        session.disk = max(1, int(math.pi * session.controls.radius ** 2 * session.controls.spawn_density))
        return session
    return paint


@pytest.mark.parametrize("frames", [1, 2, 20])
def test_a_click_is_one_disk(paint, frames):
    session = paint((frames - 1) / 120.0, 120.0)
    assert session.engine.num_active == session.disk == 70685


@pytest.mark.parametrize("fps", [30.0, 60.0, 240.0])
@pytest.mark.parametrize("dx", [0.0, 0.45])
def test_the_frame_rate_does_not_matter(paint, fps, dx):
    """2 s at 2 disks per second, but not before the brush has been held for a quarter or moved by half its radius."""
    session = paint(2.0, fps, dx)
    speed = dx * session.camera.width / 2.0
    counted = 2.0 - min(0.25, session.controls.radius / 2.0 / speed if speed else 1.0)
    assert session.engine.num_active / session.disk == pytest.approx(1.0 + 2.0 * counted, rel=0.02)


def test_an_nbody_disk_leaves_room_for_others(paint):
    session = paint(0.0, 120.0, solver="nbody")
    assert session.engine.num_active == session.engine.capacity() // NBODY_SHARE


def test_a_drag_is_spread_over_its_way(make_engine):
    """Not in heaps where the frames happened to be."""
    engine = make_engine(0)
    stroke = Stroke(engine, 50.0, DISK)
    stroke.begin(CX, CY)
    stroke.spray(CX + 2000.0, CY + 1000.0, 1.0)
    pos = engine.pos[DISK:engine.num_active] - torch.tensor([CX, CY], device=DEVICE)
    way = torch.tensor([2000.0, 1000.0], device=DEVICE) / math.hypot(2000.0, 1000.0)
    along, across = pos @ way, pos @ way.flip(0).mul(torch.tensor([1.0, -1.0], device=DEVICE))
    assert float(across.abs().max()) <= 50.0 + 0.01
    parts = torch.histc(along, 10, 0.0, math.hypot(2000.0, 1000.0)) / len(pos)
    assert float((parts[1:-1] - 0.1).abs().max()) < 0.01
    # Where the brush was lifted there is nothing
    n = engine.num_active
    stroke.lift(CX, CY + 2000.0)
    stroke.spray(CX + 10.0, CY + 2000.0, 0.5)
    assert float(engine.pos[n:engine.num_active, 1].min()) > CY + 1900.0


def test_what_came_of_it(make_engine):
    engine = make_engine(100, "nbody")
    capacity = engine.capacity()
    stroke = Stroke(engine, RADIUS, 10**6)
    assert stroke.begin(CX, CY) == Outcome(capacity // 20, capacity // 20)
    assert stroke.spray(CX, CY, 0.2) == Outcome(0, 0)
    engine.num_active = capacity - 10
    for done in (10, 0):
        outcome = stroke.spray(CX, CY, 10.0)
        assert outcome.done == done < outcome.requested
        assert outcome.reason == f"Full: {capacity:,} of {capacity:,}. Erase or clear to add more"
    engine.clear()
    assert add_disk(engine, -500.0, CY, 100.0, count=7) == Outcome(7, 0, "Outside the mesh")
    assert Stroke(engine, 100.0, 7).begin(-500.0, CY).reason == "Outside the mesh"
    assert engine.num_active == 0


# ---- the slots of its particles

def _marked(engine, stroke):
    """Checks that the stroke's slots are those of the particles that _mark has marked. Returns how many there are."""
    index = stroke._orbits._slots.index
    there = index[index >= 0]
    mine = torch.zeros(engine.num_active, dtype=torch.bool, device=engine.device)
    mine[there] = True
    assert int(mine.sum()) == len(there)                # each slot once
    assert torch.equal(mine, engine.masses[:engine.num_active] == 5)
    return len(there)


def _mark(engine, stroke):
    """Give the particles of a stroke a mass of their own."""
    index = stroke._orbits._slots.index
    engine.masses[index[index >= 0]] = 5                # nothing depends on their weight here


@BACKENDS
def test_the_slots_survive_escapes(make_engine, solver, backend):
    """While other particles leave the mesh, which deletes them at once with the torch kernels, and a step or two later in
    N-body."""
    engine = make_engine(3000, solver, kernel_backend=backend)
    engine.precompute_kernel()
    engine.pos[:200, 0] = torch.arange(200, device=DEVICE) * 2.0 + 1.0
    engine.vel[:200, 0] = -3000.0
    stroke = Stroke(engine, RADIUS, 1000, vel_mult=1.0)
    stroke.begin(CX, CY)
    _mark(engine, stroke)
    left = [engine.num_active]
    for i in range(12):
        engine.step(DT)
        assert _marked(engine, stroke) == stroke._orbits._slots.index.numel()
        if i == 5:
            stroke.spray(CX, CY, 0.5)
            _mark(engine, stroke)
        left.append(engine.num_active)
    engine.settle()
    assert engine.num_active == pytest.approx(3000 - 150 + _marked(engine, stroke), abs=3)
    if not engine.solver.parks:
        assert sum(a > b for a, b in zip(left, left[1:], strict=False)) > (3 if solver == "nbody" else 5)


@pytest.mark.parametrize("split", [False, True])
def test_the_slots_survive_a_sort(make_engine, monkeypatch, split):
    """Also one that began before the last particles were added, and one that drops parked ones."""
    engine = make_engine(3000)
    if split:
        if not (engine.solver.parks and DEVICE.type == "cuda"):
            pytest.skip("only with the fused kernels on CUDA a sort is split")
        monkeypatch.setattr(P, "record_event", lambda device: (torch.cuda.synchronize(), SlowEvent(2))[1])
    engine.precompute_kernel()
    engine.sorting.interval = 5
    stroke = Stroke(engine, RADIUS, 1000, vel_mult=1.0)
    stroke.begin(CX, CY)
    orders, take = [], engine.particles._take
    monkeypatch.setattr(engine.particles, "_take", lambda order: orders.append(len(order)) or take(order))
    for i in range(24):
        if i % 6 == 3:
            stroke.spray(CX + 30.0 * i, CY, 0.2)
        if i == 8:
            engine.editor.remove_particles(CX - 1500.0, CY, 1000.0)
        _mark(engine, stroke)
        engine.step(DT)
        _marked(engine, stroke)
    assert len(orders) >= 4


def test_an_erased_particle_of_the_stroke_is_forgotten(make_engine):
    engine = make_engine(1000)
    engine.precompute_kernel()
    stroke = Stroke(engine, RADIUS, 1000, vel_mult=1.0)
    stroke.begin(CX, CY)
    _mark(engine, stroke)
    engine.editor.remove_particles(CX + 100.0, CY, 80.0)
    engine.settle()
    assert 0 < _marked(engine, stroke) < 1000
    first = engine.vel[0].clone()
    engine.orbits.apply(engine.solver.turn(engine.particles))
    assert torch.equal(engine.vel[0], first)            # which is where all lost slots point


def test_parked_particles_stay_at_rest(make_engine):
    engine = make_engine(0)
    if not engine.solver.parks:
        pytest.skip("these kernels delete at once")
    engine.precompute_kernel()
    stroke = Stroke(engine, RADIUS, 2000, vel_mult=1.0)
    stroke.begin(20.0, CY)
    for _ in range(3):
        stroke.spray(20.0, CY, 0.5)
        engine.step(DT)
        parked = engine.pos[:engine.num_active, 0] < ALIVE_MIN
        assert int(parked.sum()) > 100 and not engine.vel[:engine.num_active][parked].any()


def test_what_is_not_followed_costs_nothing(make_engine):
    """A stroke that has ended, or that nobody holds any more."""
    engine = make_engine(100)
    engine.precompute_kernel()
    stroke = Stroke(engine, RADIUS, 1000, vel_mult=1.0)
    stroke.begin(CX, CY)
    stroke.end()                                        # before a step: its particles still wait for their speeds
    assert engine.orbits.due
    engine.step(DT)
    assert not engine.orbits and engine.vel[100:1100].norm(dim=1).min() > 0.0
    assert len(engine.particles._tracked) == 1
    del stroke
    assert len(engine.particles._tracked) == 0


def test_nothing_is_left_of_a_stroke_after_undo(make_engine):
    engine = make_engine(100)
    before = snapshot(engine)
    stroke = Stroke(engine, RADIUS, 1000, vel_mult=1.0)
    stroke.begin(CX, CY)
    restore(engine, before)
    assert not engine.orbits and (stroke._orbits._slots.index == -1).all()
    stroke.spray(CX, CY, 1.0)                           # a script may go on with it
    engine.step(DT)
    assert engine.num_active > 100


# ---- how they turn

@pytest.mark.parametrize("where", ["a disk", "slots"])
def test_the_fused_kernel_turns_as_torch_does(make_engine, where):
    """A disk that drifts, or slots with a centre each, among them lost particles and parked ones."""
    engine = make_engine(20000)
    if not engine.kernels.fused:
        pytest.skip("needs the fused kernels")
    engine.step(DT)
    engine.editor.remove_particles(CX, CY, 100.0)
    generator = torch.Generator(DEVICE).manual_seed(1)
    start = torch.randn((20000, 2), generator=generator, device=DEVICE)
    if where == "a disk":
        args = slice(3000, 19000), (CX + 50.0, CY), 0.7, (30.0, -10.0), 0.0
    else:
        slots = torch.randperm(20000, generator=generator, device=DEVICE)[:9000]
        slots[::7] = -1
        args = slots, torch.rand((9000, 2), generator=generator, device=DEVICE) * 300.0 + CX, 1.3, (0.0, 0.0), 0.5 * DT
    found = []
    for turn in (engine.solver.turn(engine.particles),
                 turn_with(engine.particles, lambda slots: engine.solver.field_at(engine.particles, slots))):
        engine.vel[:20000] = start
        turn(*args)
        found.append(engine.vel[:20000].clone())
    parked = engine.pos[:20000, 0] < ALIVE_MIN
    assert int(parked.sum()) > 50
    assert float((found[0] - found[1])[~parked].abs().max()) < 1e-3 * float(found[1].abs().max())
    assert 5000 < int((found[0] != start).any(dim=1).sum()) < 17000
    if where == "slots":
        assert torch.equal(found[0][parked], start[parked])


def _radii(engine, start, centre=(CX, CY)):
    return (engine.pos[start:engine.num_active] - torch.tensor(centre, device=DEVICE)).norm(dim=1)


@pytest.mark.parametrize("solver,potential", [("pm", "gravity"), ("nbody", "gravity"), ("pm", "harmonic")])
def test_a_stamp_keeps_its_size(make_engine, solver, potential):
    """2 s with the default brush."""
    engine = make_engine(0, solver)
    engine.set_potential(potential)
    engine.precompute_kernel()
    stroke = Stroke(engine, RADIUS, 70685, vel_mult=1.0)
    stroke.begin(CX, CY)
    before = float(_radii(engine, 0).median())
    for i in range(240):
        engine.step(DT)
        if i == 3:
            stroke.end()
    assert float(_radii(engine, 0).median()) == pytest.approx(before, rel=0.03)


def test_a_held_stroke_keeps_its_size(make_engine):
    """1 s in one place. Every particle follows the mass that is added after it."""
    engine = make_engine(0)
    engine.precompute_kernel()
    stroke = Stroke(engine, RADIUS, 70685, vel_mult=1.0)
    stroke.begin(CX, CY)
    before = float(_radii(engine, 0).median())
    for _ in range(120):
        engine.step(DT)
        stroke.spray(CX, CY, DT)
    stroke.end()
    for _ in range(60):
        engine.step(DT)
    assert engine.num_active == pytest.approx(70685 * 2.5, rel=0.01)
    assert float(_radii(engine, 0).median()) == pytest.approx(before, rel=0.03)


def test_a_disk_that_turns_has_a_soft_edge(make_engine):
    """As many particles at every radius, and evenly fewer over the outer 15 %."""
    radii = spawner.disk(400_000, 0.0, 0.0, 1.0, False, DEVICE, soft=True).norm(dim=1)
    counts = torch.histc(radii, 20, 0.0, 1.0).cpu() / 400_000 * 20 * (1.0 - 0.5 * spawner.SOFT_EDGE)
    wanted = torch.ones(20)
    wanted[17:] = torch.tensor([5.0, 3.0, 1.0]) / 6.0
    assert float((counts - wanted).abs().max()) < 0.03 and float(radii.max()) <= 1.0
    for potential, soft in (("gravity", True), ("coulomb", False)):
        engine = make_engine(0)
        engine.set_potential(potential)
        add_disk(engine, 4000.0, 4000.0, 100.0, 50_000)
        outer = ((engine.pos[:50_000] - 4000.0).norm(dim=1) > 95.0).float().mean()
        assert (float(outer) < 0.02) == soft
