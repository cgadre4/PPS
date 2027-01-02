"""Particles that a hand holds: in the passes of both backends and in the exact solver, through sorts and deletions, and for
everything that reads their speed. What the tool does is in test_tool_uses.py."""
import math

import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.kernels.interface import CARRY, FLY, HELD, LET_GO, NO_SPEED, PACK, PARKED, SUMS, TAKE, Push, Walls, held
from particle_mesh.physics import step_guard
from particle_mesh.physics.measurement import measure, with_torch
from particle_mesh.physics.orbits import turn_with
from particle_mesh.view_state import ViewWindow
from support import DEVICE, WORLD_H, WORLD_W, add_disk, let_it_arrive
from test_particle_pass import CS, FUSED, UH, UW, WINDOW, H, N, W, _gas, _reference, _state, _store

DT = 1.0 / 120.0
DISK = 0.4 * UW, 0.5 * UH, 0.2 * UW            # of the mesh of test_particle_pass: some 2,000 of its particles
MIDDLE = WORLD_W / 2.0, WORLD_H / 2.0
BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])


def _within(pos, x, y, radius):
    return (pos - torch.tensor([x, y], device=pos.device)).square().sum(dim=1) <= radius * radius


def _take(store, disk=DISK):
    store.kernels.hold(store, TAKE, *disk)
    store.held_from = HELD


def _let_go(store, keep=1.0):
    store.kernels.hold(store, LET_GO, keep, 0.0)
    store.held_from = math.inf


@pytest.mark.parametrize("block_local,device", FUSED)
@pytest.mark.parametrize("model", ["no gas", "polytropic"])
@pytest.mark.parametrize("walls", [None, Walls(40.0, 30.0, 200.0, 150.0, 0.7)])
def test_a_pass_leaves_them_alone_but_counts_them(block_local, device, model, walls):
    """The others fare as in the same step without a hand."""
    pos, vel, mass, phi, rho = _state()
    push = Push(0.37, 0.9, True, 1.6, (0.3, -0.2), walls=walls)
    free = _reference(pos, vel, mass, phi, push, _gas(rho, model))[0]
    for backend in (K.TaichiBackend(block_local), K.TorchBackend()):
        store = _store(backend, device, pos, vel, mass)
        before, speeds = store.pos[:N].cpu().clone(), store.vel[:N].cpu().clone()
        _take(store)
        taken = held(store.vel[:N], HELD).cpu()
        assert torch.equal(taken, _within(before, *DISK)) and int(taken.sum()) > 1500
        row_pad = torch.full((H, 2 * W), 7.0, device=device)
        counts = backend.advance(store, phi.to(device), row_pad, CS, push, _gas(rho, model, device), WINDOW)
        assert torch.equal(store.pos[:N].cpu()[taken], before[taken])
        there = ~taken & (store.pos[:N, 0].cpu() != PARKED)
        assert (store.pos[:N].cpu()[there] - free.pos[:N][there]).abs().max() < 1e-2
        same = ((store.vel[:N].cpu() - free.vel[:N]).abs() < 1e-3).all(dim=1) | ~there
        assert int((~same).sum()) <= 2                      # those right in front of a wall: see test_walls
        if backend.fused:
            inside, density = store.pos[:N, 0] != PARKED, torch.zeros(H, 2 * W, device=device)
            K.TorchBackend().deposit(store.pos[:N][inside], store.masses[:N][inside], int(inside.sum()), density, CS, W)
            assert (row_pad[:, :W] - density[:, :W]).abs().max() < 1e-3
            assert int((counts - backend.splat_view(store.pos, N, WINDOW)).abs().sum()) <= 4
        _let_go(store)
        assert (store.vel[:N].cpu() - speeds)[taken].abs().max() < 2e-6


@pytest.mark.parametrize("block_local,device", FUSED)
def test_without_a_hand_nobody_is_too_fast(block_local, device):
    pos, vel, mass, phi, _ = _state(edges=False)
    fast = torch.tensor([[2.0 * HELD, 0.0], [-1e20, 3.0], [HELD, HELD]])
    pos[:3], vel[:3] = torch.tensor([UW / 2, UH / 2]), fast
    store = _store(K.TaichiBackend(block_local), device, pos, vel, mass, sort=False)
    store.kernels.advance(store, phi.to(device), torch.zeros(H, 2 * W, device=device), CS, Push(1e-3, walls=Walls(0, 0, UW, UH)))
    assert bool((store.vel[:3, 0].cpu().abs() == fast[:, 0].abs()).all()) and store.on_mesh(store.pos[:3]).all()
    assert bool((store.pos[:3].cpu() != pos[:3]).any(dim=1).all())


@pytest.mark.parametrize("block_local,device", FUSED)
def test_what_is_no_speed_is_not_held_but_parked(block_local, device):
    pos, vel, mass, phi, _ = _state(edges=False)
    bad = [(math.inf, 0.0), (0.0, -math.inf), (math.nan, 1.0), (1.0, math.nan), (NO_SPEED, 0.0), (0.0, 1e36)]
    for row, speed in enumerate(bad):
        pos[row], vel[row] = torch.tensor(DISK[:2]), torch.tensor(speed)
    for backend in (K.TaichiBackend(block_local), K.TorchBackend()):
        store = _store(backend, device, pos, vel, mass, sort=False)
        _take(store)
        store.kernels.advance(store, phi.to(device), torch.zeros(H, 2 * W, device=device), CS, Push(DT))
        rows = store.pos[:len(bad)]
        assert not held(store.vel[:len(bad)], HELD).any() and not store.on_mesh(rows).any()
        assert not backend.fused or bool((rows == PARKED).all())


@pytest.mark.parametrize("keep", [1.0, 0.0])
@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_carried_through_a_sort_and_let_go(keep, backend):
    """Each of them by the same way, and with the speed that it had."""
    pos, vel, mass, _, _ = _state()
    vel[::50] = 0.0
    backend = K.make_backend(DEVICE, backend)
    store = _store(backend, DEVICE, pos, vel, mass, sort=False)
    if backend.fused:
        store.pos[3] = PARKED
    begun = store.pos[:N].clone()
    slots = store.track(torch.arange(N, device=DEVICE))
    _take(store)
    taken = held(store.vel[:N], HELD)
    for _ in range(64):
        backend.hold(store, CARRY, 0.25, -0.125)
    store.sort()
    store.keep(~_within(store.pos[:store.num_active], DISK[0] + 16.0, DISK[1] - 8.0, 5.0))      # some of them are erased
    backend.hold(store, CARRY, 1.0, 0.0)
    _let_go(store, keep)
    there = slots.index >= 0
    now, speeds = store.pos[slots.index[there]], store.vel[slots.index[there]]
    by_hand = taken[there]
    way = torch.tensor([17.0, -8.0], device=DEVICE) * by_hand[:, None]
    assert 1500 < int(by_hand.sum()) < int(taken.sum()) and (now - begun[there] - way).abs().max() < 1e-4
    old = vel.to(DEVICE)[there]
    assert (speeds - torch.where(by_hand[:, None], old * keep, old)).abs().max() < 2e-6


@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_thrown_ones_all_have_the_same_velocity(backend):
    """And only they, whatever speed they had."""
    pos, vel, mass, _, _ = _state()
    store = _store(K.make_backend(DEVICE, backend), DEVICE, pos, vel, mass, sort=False)
    before, place = store.vel[:N].clone(), store.pos[:N].clone()
    _take(store)
    taken = held(store.vel[:N], HELD)
    store.kernels.hold(store, FLY, -70.0, 0.0)
    store.held_from = math.inf
    assert 1500 < int(taken.sum()) < N and torch.equal(store.pos[:N], place)
    assert torch.equal(store.vel[:N][~taken], before[~taken])
    assert torch.equal(store.vel[:N][taken], torch.tensor([-70.0, 0.0], device=DEVICE).expand(int(taken.sum()), 2))


@BOTH
def test_a_step_takes_them_nowhere(make_engine, solver):
    """Nor do friction, a uniform field and walls, in any order of the particles."""
    engine = make_engine(0, solver)
    add_disk(engine, *MIDDLE, 300.0, count=3000)
    engine.set_param("friction", 2.0)
    engine.set_param("uniform_gravity_mag", 1000.0)
    engine.walls = True
    engine.vel[:3000] = 50.0
    _take(engine.particles, (*MIDDLE, 200.0))
    slots = engine.particles.track(held(engine.vel[:3000], HELD).nonzero().squeeze(1))
    begun = engine.pos[slots.index].clone()
    for _ in range(20):
        engine.step(DT)
    engine.particles.sort()
    for _ in range(5):
        engine.step(DT)
    assert torch.equal(engine.pos[slots.index], begun) and len(begun) > 500
    _let_go(engine.particles)
    assert (engine.vel[slots.index] - 50.0).abs().max() < 1e-4


@BOTH
def test_they_still_pull(make_engine, solver):
    engine = make_engine(0, solver)
    add_disk(engine, *MIDDLE, 100.0, count=3000)
    _take(engine.particles, (*MIDDLE, 200.0))
    add_disk(engine, MIDDLE[0] + 400.0, MIDDLE[1], 20.0, count=10)
    for _ in range(3):
        engine.step(DT)
    vel = engine.vel[:engine.num_active]
    free = ~held(vel, HELD)
    assert int(free.sum()) == 10 and bool((vel[free][:, 0] < -0.01).all())


# ---------------------------------------------------------------------- who reads a speed: theirs is 0

@pytest.mark.parametrize("what", SUMS)
@pytest.mark.parametrize("stride", [1, 3])
def test_the_colours_see_them_at_rest(what, stride):
    window = ViewWindow(0.0, 0.0, 0.5, 128, 96)
    pos, vel, mass, _, _ = _state(edges=False)
    for backend in (K.make_backend(DEVICE), K.TorchBackend()):
        hand, rest = (_store(backend, DEVICE, pos, vel + 5.0, mass, sort=False) for _ in range(2))
        _take(hand)
        rest.vel[:N] *= ~_within(rest.pos[:N], *DISK)[:, None]
        found, wanted = (backend.splat_sums(store, window, what, stride) for store in (hand, rest))
        torch.testing.assert_close(found, wanted, rtol=1e-5, atol=1e-3)


def _held_engine(make_engine, solver, count=4000):
    """(an engine with a disk whose inner part a hand held in the last step, those that are free)"""
    engine = make_engine(0, solver)
    engine.set_param("friction", 0.5)
    engine.set_param("uniform_gravity_mag", 200.0)
    add_disk(engine, *MIDDLE, 300.0, count=count)
    engine.vel[:count] = 40.0 * torch.randn((count, 2), device=DEVICE) + 10.0
    _take(engine.particles, (*MIDDLE, 200.0))
    engine.step(DT)
    return engine, ~held(engine.vel[:count], HELD)


@BOTH
def test_what_is_conserved_is_that_of_the_others(make_engine, solver):
    """The held ones have a potential energy, but neither a speed nor a kick to be taken back."""
    engine, free = _held_engine(make_engine, solver)
    found, damping = measure(engine, DT), math.exp(-0.5 * DT)
    speed = engine.vel[:len(free)][free].double() / damping
    # Half of the kick of a step: some tenths of a unit per second, beside 40
    assert found.kinetic == pytest.approx(0.5 * float(speed.square().sum()), rel=0.05)
    assert math.dist(found.momentum, speed.sum(dim=0).tolist()) < 3.0 * len(speed)
    assert found.fastest < 1000.0 and math.isfinite(found.potential) and found.particles == len(free)
    if solver == "pm":
        args = Push(DT, damping, uniform=engine.uniform_acceleration), MIDDLE, 0.3, 1
        kernel, reference = engine.solver.measure(engine.particles, *args), with_torch(engine, *args)
        assert float(reference[4]) == pytest.approx(found.kinetic, rel=1e-4)
        assert kernel is None or float(((kernel - reference).abs() / reference.abs().clamp(min=1e3)).max()) < 1e-3


@BOTH
def test_the_step_guard_does_not_take_them_for_fast(make_engine, solver):
    engine, free = _held_engine(make_engine, solver)
    fast, pull = step_guard._look(engine).tolist()
    let_it_arrive()
    assert 0.0 < fast <= float(engine.vel[:len(free)][free].norm(dim=1).max()) < 1000.0 and math.isfinite(pull)


@BOTH
@pytest.mark.parametrize("indexed", [False, True])
def test_no_orbit_sets_them_free(make_engine, solver, indexed):
    """Whoever gives speeds to new particles leaves those alone that a hand has taken already."""
    engine, free = _held_engine(make_engine, solver)
    n, particles = len(free), engine.particles
    before = engine.vel[:n].clone()
    centres = torch.tensor([MIDDLE], device=DEVICE).expand(n, 2).contiguous()
    where, centre = (torch.arange(n, device=DEVICE), centres) if indexed else (slice(0, n), MIDDLE)
    turns = [turn_with(particles, lambda some: torch.ones((2, n), device=DEVICE)[:, some].unbind())]
    if solver == "pm":
        turns.append(engine.solver.turn(particles))
    for turn in turns:
        engine.vel[:n] = before
        turn(where, centre, 1.0, (0.0, 0.0), 0.0)
        now = engine.vel[:n]
        assert torch.equal(now[~free], before[~free]) and not torch.equal(now[free], before[free])


def test_who_is_replaced_is_not_held(make_engine):
    store = make_engine(0).particles
    store.append(torch.full((3, 2), 500.0, device=DEVICE), torch.ones((3, 2), device=DEVICE),
                 torch.ones(3, dtype=torch.int8, device=DEVICE))
    saved = store.save()
    for end in (store.clear, lambda: store.restore(saved)):
        _take(store, (500.0, 500.0, 10.0))
        end()
        assert store.held_from == math.inf
    assert torch.equal(store.vel[:3], torch.ones((3, 2), device=DEVICE)) and PACK * HELD < NO_SPEED
