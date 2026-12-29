"""Every potential keeps its particles, and what makes that true for Lennard-Jones: the force held constant inside the
core (kernels.interface.LJ_CORE) and the crowding that dense scenes divide it by (physics.potentials.Crowding)."""
import itertools
import math

import pytest
import torch

from particle_mesh.kernels.grid_ops import block_sums
from particle_mesh.kernels.interface import LJ_CORE
from particle_mesh.physics.nbody_solver import own_tile_count
from particle_mesh.physics.potentials import Crowding
from particle_mesh.physics.registry import POTENTIALS
from support import DEVICE, TEST_SETTINGS, WORLD_H, WORLD_W, add_disk, dense_disk, force_params

DT = 1.0 / 120.0
CX, CY = WORLD_W / 2, WORLD_H / 2
# One frame of the default brush at zoom 1
BRUSH_RADIUS = TEST_SETTINGS.param("brush_radius").default
BRUSH_COUNT = int(math.pi * BRUSH_RADIUS ** 2 * TEST_SETTINGS.param("spawn_density").default)


def _scene(make_engine, name, potential):
    if name == "start":
        eng = make_engine(TEST_SETTINGS.initial_particles)
    else:
        eng = make_engine(6000 if name == "nbody" else 0, "nbody" if name == "nbody" else "pm")
    eng.sorting.interval = TEST_SETTINGS.sort_interval
    eng.set_potential(potential)
    if name == "brush":
        add_disk(eng, CX, CY, BRUSH_RADIUS, count=BRUSH_COUNT, vel_mult=1.0)
    elif name == "disk":
        dense_disk(eng, CX, CY, BRUSH_RADIUS, BRUSH_COUNT)
    return eng


def _finite(eng):
    n = eng.num_active
    return bool(torch.isfinite(eng.pos[:n]).all() and torch.isfinite(eng.vel[:n]).all())


@pytest.mark.parametrize("scene,potential", [*itertools.product(["start", "brush", "nbody"], POTENTIALS),
                                             ("disk", "lennard_jones")])
def test_a_second_of_every_potential_keeps_the_particles(make_engine, scene, potential):
    eng = _scene(make_engine, scene, potential)
    before = eng.num_active
    for _ in range(120):
        eng.step(DT)
    eng.settle()
    assert _finite(eng)
    kept, fastest = eng.num_active / before, float(eng.vel[:eng.num_active].norm(dim=1).max())
    assert kept >= 0.99 and fastest < 5000.0, f"kept {kept:.4f}, fastest {fastest:.0f}"


# ---- the force law

def test_the_force_is_constant_inside_the_core_and_continuous():
    p = force_params(softening_length=0.0)
    edge = LJ_CORE * p.sigma
    a = POTENTIALS["lennard_jones"].attraction(p, torch.tensor([1e-3, 1.0, 0.5 * edge, edge, edge * (1 + 1e-9)],
                                                               dtype=torch.float64))
    assert torch.allclose(a, a[3].expand(5), rtol=1e-6)
    s6 = LJ_CORE ** -6
    assert float(a[3]) == pytest.approx(-24.0 * p.epsilon / edge * (2.0 * s6 * s6 - s6), rel=1e-12)


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_epsilon_scales_the_force_without_a_kernel_rebuild(make_engine, solver):
    eng = make_engine(2000, solver)
    eng.set_potential("lennard_jones")
    start = eng.pos[:2000].clone()
    version = eng.solver.kernel_version if solver == "pm" else None
    accelerations = []
    for epsilon in (1000.0, 2000.0):
        eng.epsilon = epsilon
        eng.pos[:2000] = start
        eng.vel[:2000] = 0.0
        eng.friction = 0.0
        eng.step(1e-4)
        accelerations.append(eng.vel[:2000].clone())
    assert torch.allclose(accelerations[1], 2.0 * accelerations[0], rtol=1e-3,
                          atol=1e-4 * float(accelerations[0].abs().max()))
    assert solver == "nbody" or eng.solver.kernel_version == version


# ---- the crowding

def _held(eng):
    return float(eng.crowding._held)


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_a_lone_pair_feels_the_plain_law(make_engine, solver):
    eng = make_engine(2, solver)
    eng.set_potential("lennard_jones")
    eng.pos[:2] = torch.tensor([[CX + 1.0, CY + 1.0], [CX + 5.0, CY + 1.0]])
    eng.vel[:2] = 0.0
    eng.step(1e-4)
    assert _held(eng) == 1.0


def test_the_held_value_only_rises_until_something_starts_it_again():
    c = Crowding(DEVICE)

    def update(own, tile=40.0):
        return float(c.update(torch.tensor(own, device=DEVICE), tile))
    assert [update(own) for own in (1.0, 11.0, 5.0, 21.0, 2.0)] == [1.0, 10.0, 10.0, 20.0, 20.0]
    assert update(5.0, tile=80.0) == 4.0            # other tiles
    assert update(0.0, tile=80.0) == 1.0            # an empty scene
    assert update(9.0, tile=80.0) == 8.0
    c.poll()
    _sync()
    c.poll()
    assert c.value == 8
    c.reset()
    assert c.value == 1 and update(3.0, tile=80.0) == 2.0


def _sync():
    if DEVICE.type != "cpu":
        getattr(torch, DEVICE.type).synchronize()


@pytest.mark.parametrize("solver,count", [("pm", 100000), ("nbody", 5000)])
def test_what_resets_the_crowding(make_engine, solver, count):
    eng = make_engine(0, solver)
    eng.set_potential("lennard_jones")
    dense_disk(eng, CX, CY, 200.0, count)
    eng.step(1e-6)
    dense = _held(eng)
    assert dense > 10.0
    # The scene spreads out: the value is held, also through a change of the kernel that leaves sigma alone
    n = eng.num_active
    eng.pos[:n] = torch.rand((n, 2), device=DEVICE) * 0.9 * WORLD_W
    eng.softening_length = 3.0
    eng.precompute_kernel()
    eng.step(1e-6)
    eng.set_potential("lennard_jones")              # the active one: nothing happens
    eng.step(1e-6)
    assert _held(eng) == dense
    eng.set_potential("gravity")
    eng.set_potential("lennard_jones")
    eng.step(1e-6)
    assert _held(eng) < 0.5 * dense


@pytest.mark.parametrize("solver,start,count,sort", [
    ("pm", 200000, 100000, False), ("pm", 200000, 100000, True), ("nbody", 6000, 5000, False)])
def test_painting_after_erasing_everything(make_engine, solver, start, count, sort):
    """The parked particles of an erased scene leave num_active > 0 over an empty mesh: 0 / 0 must not get in. sort: the
    step after the erase is one that sorts, so it drops them all and solves for no field."""
    def paint(eng):
        torch.manual_seed(5)
        dense_disk(eng, CX, CY, BRUSH_RADIUS, count)
        for _ in range(3):
            eng.step(DT)
        eng.settle()
        assert _finite(eng) and eng.num_active == count
        return _held(eng)

    fresh = make_engine(0, solver)
    fresh.set_potential("lennard_jones")
    expected = paint(fresh)
    del fresh
    eng = make_engine(start, solver)
    eng.set_potential("lennard_jones")
    eng.step(DT)
    eng.editor.remove_particles(CX, CY, 2.0 * WORLD_W)
    eng.sorting.interval = int(sort)
    eng.step(DT)
    eng.sorting.interval = 0
    assert _held(eng) == 1.0
    assert paint(eng) == pytest.approx(expected, rel=0.02)


def test_a_sigma_drag_measures_the_scene_again(make_engine):
    eng = make_engine(200000)
    eng.set_potential("lennard_jones")

    def step():
        eng.step(1e-6)
        return _held(eng), torch.stack(eng.solver.field_at(eng.particles, slice(0, eng.num_active)))
    held, force = step()
    for sigma in (200.0, 40.0):
        eng.sigma = sigma
        before = _held(eng)
        # The field still comes from the old kernel, so its tiles count. Not exactly equal: the GPU adds up the density in
        # another order every time
        assert step()[0] == pytest.approx(before, rel=1e-6)
        eng.precompute_kernel()
        there = step()
    assert before > 10.0 * held
    assert there[0] == pytest.approx(held, rel=0.01)
    assert float((there[1] - force).norm()) <= 0.01 * float(force.norm())


@pytest.mark.parametrize("sigma", [40.0, 3.3])
def test_nbody_tile_count_is_the_bincount_one(sigma):
    pos = torch.rand((20000, 2), generator=torch.Generator().manual_seed(1)) * 3000.0
    tile = (pos / sigma).long()
    counts = torch.bincount(tile[:, 1] * 2000 + tile[:, 0]).double()
    expected = float((counts ** 2).sum() / counts.sum())
    assert float(own_tile_count(pos.to(DEVICE), sigma)) == pytest.approx(expected, rel=1e-5)


def test_the_smallest_sigma_works_in_nbody(make_engine):
    eng = make_engine(5000, "nbody")
    eng.sigma = 1.0
    eng.set_potential("lennard_jones")
    eng.step(DT)
    assert _finite(eng) and _held(eng) >= 1.0


@pytest.mark.parametrize("size", [1, 3, 8, 100])
def test_block_sums_cover_the_whole_grid(size):
    grid = torch.randint(0, 9, (40, 100), device=DEVICE, dtype=torch.float32)[:, :53]     # a non-contiguous view
    sums = block_sums(grid, size)
    assert sums.shape == (math.ceil(53 / size), math.ceil(40 / size))
    for i in range(sums.shape[0]):
        for j in range(sums.shape[1]):
            assert float(sums[i, j]) == float(grid[j * size:(j + 1) * size, i * size:(i + 1) * size].sum())
