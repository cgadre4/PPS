"""The reflecting walls in the particle pass of both backends and in the exact solver: where a particle ends up, what is lost, and
that nothing changes without them."""
import math

import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.kernels.interface import PARKED, Push, Walls, reflect
from test_particle_pass import CS, FUSED, UH, UW, WINDOW, H, N, W, _assert_same_step, _reference, _state, _store

BOX = Walls(40.0, 30.0, 200.0, 150.0)           # in the mesh of test_particle_pass, 256 x 192


def _in_the_box(walls=BOX, fastest=60.0):
    """Its state, but all of them in the box, and some of them so fast that they cross it several times in a step."""
    pos, vel, mass, phi, rho = _state(edges=False)
    low, high = torch.tensor(walls[:2]), torch.tensor(walls[2:4])
    pos = (low + pos / torch.tensor([UW, UH]) * (high - low)).clamp_(max=high - 0.01)
    return pos, vel * torch.logspace(0.0, math.log10(fastest), N)[:, None], mass, phi, rho


def _is_inside(pos, walls=BOX):
    return ((pos >= torch.tensor(walls[:2])) & (pos < torch.tensor(walls[2:4]))).all(dim=1)


@pytest.mark.parametrize("block_local,device", FUSED)
@pytest.mark.parametrize("bounce", [1.0, 0.6, 0.0])
def test_both_backends_throw_back_alike(block_local, device, bounce):
    pos, vel, mass, phi, _ = _in_the_box()
    walls = BOX._replace(bounce=bounce)
    push = Push(0.37, 0.9, True, 1.6, (0.3, -0.2), walls=walls)
    reference = _reference(pos, vel, mass, phi, push, None)
    assert bool(reference[1].all()) and bool(_is_inside(reference[0].pos[:N]).all())
    store = _store(K.TaichiBackend(block_local), device, pos, vel, mass)
    row_pad = torch.full((H, 2 * W), 7.0, device=device)
    got = store.kernels.advance(store, phi.to(device), row_pad, CS, push, None, WINDOW)
    ref = reference[0]
    there, speeds = store.pos[:N].cpu(), store.vel[:N].cpu()
    assert bool(_is_inside(there).all()) and int(store.escaped) == 0
    # Two that are rounded differently just in front of a wall may be thrown back in one of them only: as near, but the other way
    same = ((speeds - ref.vel[:N]).abs() < 1e-3).all(dim=1)
    assert int((~same).sum()) <= 2 and (there - ref.pos[:N]).abs().max() < 1e-2
    assert (row_pad[:, :W].cpu() - reference[2]).abs().max() < 1e-2 and int((got.cpu().long() - reference[3]).abs().sum()) <= 8


def test_as_in_very_many_small_steps():
    """Free flight, across the box up to some ten times."""
    pos, _, _, _, _ = _in_the_box()
    pos = pos[::10].double()
    vel = torch.randn(len(pos), 2, generator=torch.Generator().manual_seed(2)).double() * 600.0
    once = (pos + vel).float(), vel.float()
    reflect(*once, BOX)
    low, high = torch.tensor(BOX[:2]).double(), torch.tensor(BOX[2:4]).double()
    for _ in range(4000):
        pos += vel / 4000
        out = (pos < low) | (pos > high)
        vel = torch.where(out, -vel, vel)
        pos = torch.where(pos < low, 2 * low - pos, torch.where(pos > high, 2 * high - pos, pos))
    assert (once[0] - pos).abs().max() < 1e-2
    assert int((once[1].sign() != vel.sign()).sum()) <= 2           # those at a wall just then


@pytest.mark.parametrize("bounce", [1.0, 0.6, 0.0])
def test_a_wall_takes_its_part_of_the_speed_across_it(bounce):
    pos, vel = torch.tensor([[35.0, 100.0], [100.0, 170.0]]), torch.tensor([[-50.0, 7.0], [3.0, 40.0]])
    reflect(pos, vel, BOX._replace(bounce=bounce))
    assert pos[0].tolist() == pytest.approx([40.0 + 5.0 * bounce, 100.0])
    assert vel[0].tolist() == pytest.approx([50.0 * bounce, 7.0])
    assert pos[1].tolist() == pytest.approx([100.0, 150.0 - 20.0 * bounce], abs=1e-4) and bool(_is_inside(pos).all())
    assert vel[1].tolist() == pytest.approx([3.0, -40.0 * bounce])


@pytest.mark.parametrize("block_local,device", FUSED)
@pytest.mark.parametrize("bounce", [1.0, 0.6, 0.0])
def test_nobody_is_lost_however_fast(block_local, device, bounce):
    """1e7 units per second in steps of 1/120 s: a thousand boxes per step. With bounce 1 no energy is, either."""
    pos, vel, mass, _, _ = _in_the_box(fastest=1e7)
    store = _store(K.TaichiBackend(block_local), device, pos, vel, mass)
    energy = store.vel[:N].double().square().sum(dim=1)
    nothing, density = torch.zeros(H, 2 * W, device=device), torch.zeros(H, 2 * W, device=device)
    push = Push(1.0 / 120.0, walls=BOX._replace(bounce=bounce))
    for _ in range(200 if device.type == "cuda" else 20):
        store.kernels.advance(store, nothing, density, CS, push)
    assert int(store.escaped) == 0 and bool(_is_inside(store.pos[:N].cpu()).all())
    now = store.vel[:N].double().square().sum(dim=1)
    assert torch.equal(now, energy) if bounce == 1.0 else bool((now <= energy).all())
    assert float(density.sum()) == pytest.approx(float(mass.sum()), abs=0.1)


@pytest.mark.parametrize("block_local,device", FUSED)
@pytest.mark.parametrize("bounce", [1.0, 0.6, 0.0])
def test_what_is_no_number_is_parked(block_local, device, bounce):
    """Also with the walls: otherwise a particle with an infinite speed would stay at one of them and spoil every sum."""
    pos, vel, mass, phi, _ = _in_the_box(fastest=1.0)
    bad = [(axis, value) for axis in (0, 1) for value in (math.inf, -math.inf, math.nan, 1e35, -1e35)]
    for row, (axis, value) in enumerate(bad):
        vel[100 + row, axis] = value
    vel[110] = torch.tensor([math.inf, math.nan])
    pos[111, 1] = math.nan
    store = _store(K.TaichiBackend(block_local), device, pos, vel, mass, sort=False)
    density = torch.zeros(H, 2 * W, device=device)
    store.kernels.advance(store, phi.to(device), density, CS, Push(1.0 / 120.0, walls=BOX._replace(bounce=bounce)))
    assert int(store.escaped) == len(bad) + 2
    assert bool((store.pos[100:112] == PARKED).all()) and not store.vel[100:112].any()
    assert bool(torch.isfinite(store.vel[:N]).all()) and bool(torch.isfinite(density).all())
    # Without fused kernels they are left outside, where the solver finds and deletes them
    store = _store(K.TorchBackend(), device, pos, vel, mass, sort=False)
    store.kernels.advance(store, phi.to(device), density, CS, Push(1.0 / 120.0, walls=BOX._replace(bounce=bounce)))
    assert not store.on_mesh(store.pos[100:112]).any() and int(store.on_mesh(store.pos[:N]).sum()) == N - 12


@pytest.mark.parametrize("block_local,device", FUSED)
def test_who_meets_no_wall_notices_none(block_local, device):
    """To the last bit. And without walls what leaves the mesh is gone, as ever."""
    pos, vel, mass, phi, _ = _state()
    passes = []
    for walls in (None, Walls(0.0, 0.0, UW, UH)):
        store = _store(K.TaichiBackend(block_local), device, pos, vel, mass)
        density = torch.zeros(H, 2 * W, device=device)
        counts = store.kernels.advance(store, phi.to(device), density, CS, Push(0.37, 0.9, walls=walls), None, WINDOW)
        passes.append((store.pos[:N].cpu(), store.vel[:N].cpu(), int(store.escaped), counts))
    stays = passes[0][0][:, 0] != PARKED
    assert passes[0][2] == int((~stays).sum()) > 0 == passes[1][2]
    assert torch.equal(passes[0][0][stays], passes[1][0][stays]) and torch.equal(passes[0][1][stays], passes[1][1][stays])
    reference = _reference(pos, vel, mass, phi, Push(0.37, 0.9), None)
    store = _store(K.TaichiBackend(block_local), device, pos, vel, mass)
    row_pad = torch.full((H, 2 * W), 7.0, device=device)
    _assert_same_step(store, store.kernels.advance(store, phi.to(device), row_pad, CS, Push(0.37, 0.9), None, WINDOW), row_pad,
                      reference)


def test_the_exact_solver_has_the_same_walls(make_engine):
    """One step of it against the reference on what it does without walls."""
    engine = make_engine(2000, "nbody")
    n, box = 2000, Walls(3000.0, 3500.0, 5000.0, 4500.0, 0.7)
    low, high = (torch.tensor(ends, device=engine.device) for ends in (box[:2], box[2:4]))
    engine.pos[:n] = low + torch.rand(n, 2, device=engine.device) * (high - low)
    engine.vel[:n] = torch.randn(n, 2, device=engine.device) * 1e5
    pos, vel = engine.pos[:n].clone(), engine.vel[:n].clone()
    engine.step(1.0 / 120.0)
    free = engine.pos[:n].clone(), engine.vel[:n].clone()
    assert not _is_inside(free[0].cpu(), box).all()
    reflect(*free, box)
    engine.pos[:n], engine.vel[:n] = pos, vel
    engine.solver.step(engine.particles, engine.law, Push(1.0 / 120.0, walls=box), engine.orbits, None, 1, engine.sorting)
    assert torch.equal(engine.pos[:n], free[0]) and torch.equal(engine.vel[:n], free[1])
    assert bool(_is_inside(engine.pos[:n].cpu(), box).all())
