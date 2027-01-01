"""The Lennard-Jones brush: it paints pieces of one crystal that is anchored to the world, where there is room for them."""
import math

import numpy as np
import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.kernels.interface import ALIVE_MIN, PARKED
from particle_mesh.physics.emitters import SHAPES
from particle_mesh.physics.lattice import OCCUPIED_REACH, Lattice, place_count
from particle_mesh.physics.strokes import Stroke
from support import DEVICE, WORLD_H, WORLD_W, add_disk, dense_disk

CX, CY = WORLD_W / 2, WORLD_H / 2
DT = 1.0 / 120.0


def _lj(make_engine, n=0, solver="pm", **values):
    eng = make_engine(n, solver)
    eng.set_potential("lennard_jones")
    for name, value in values.items():
        setattr(eng, name, value)
    return eng


def _nearest(pos):
    """The distance to the nearest neighbour of each of a few particles."""
    d = torch.cdist(pos, pos)
    return d.fill_diagonal_(math.inf).min(dim=1).values


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_a_stamp_is_a_piece_of_crystal(make_engine, solver):
    """About 40 particles with the default brush, whatever the density asks for, as far apart as the force wants them."""
    eng = _lj(make_engine, solver=solver)
    add_disk(eng, CX, CY, 150.0, count=70000, vel_mult=1.0)
    assert eng.num_active == pytest.approx(place_count(SHAPES["disk"], 150.0, eng.editor.crystal_spacing), abs=4)
    assert place_count(SHAPES["disk"], 150.0, eng.editor.crystal_spacing) == 40
    pos = eng.pos[:eng.num_active]
    assert float((pos - torch.tensor([CX, CY], device=DEVICE)).norm(dim=1).max()) < 150.0 + 0.05 * eng.editor.crystal_spacing
    near = _nearest(pos) / eng.editor.crystal_spacing
    assert float(near.min()) > 0.9 and float(near.max()) < 1.09


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_a_second_stamp_adds_what_the_first_one_left_out(make_engine, solver):
    eng = _lj(make_engine, solver=solver)

    def stamp(x, **options):
        add_disk(eng, x, CY, 150.0, **options)
        eng.settle()
        return eng.num_active
    first = stamp(CX)
    assert stamp(CX) == first                               # no room
    both = stamp(CX + 200.0)
    assert first < both < 2 * first
    near = _nearest(eng.pos[:both]) / eng.editor.crystal_spacing   # and both are one crystal
    assert float(near.min()) > 0.9 and float(near.max()) < 1.09


def test_a_held_brush_offers_every_place_once(make_engine):
    """Whatever has moved away since: a crystal that melts under the brush is not refilled."""
    eng = _lj(make_engine)
    stroke = Stroke(eng, 150.0, 70000)
    outcome = stroke.begin(CX, CY)
    assert outcome[:3] == (eng.num_active, -1, "")
    if DEVICE.type != "cpu":
        torch.cuda.synchronize() if DEVICE.type == "cuda" else torch.xpu.synchronize()
    assert outcome.arriving.poll() == eng.num_active
    first = eng.num_active
    eng.pos[:first] += 1000.0
    for _ in range(3):
        stroke.spray(CX, CY, 1.0)
    assert eng.num_active == first
    stroke.spray(CX + 60.0, CY, 0.01)                       # only what the brush has not covered yet
    assert first < eng.num_active < first + 20
    add_disk(eng, CX, CY, 150.0)                           # another press
    eng.settle()
    assert eng.num_active > first + 20


def test_a_fast_stroke_leaves_no_gap(make_engine):
    """However far the brush moves between two frames, it paints all that it sweeps, once."""
    counts = []
    for frames in (1, 2, 40):
        eng = _lj(make_engine)
        stroke = Stroke(eng, 150.0, 70000)
        stroke.begin(CX - 1000.0, CY - 500.0)
        for i in range(1, frames + 1):
            stroke.spray(CX - 1000.0 + 2000.0 * i / frames, CY - 500.0 + 1000.0 * i / frames, 0.01)
        eng.settle()
        counts.append(eng.num_active)
    area = math.pi * 150.0 ** 2 + 300.0 * math.hypot(2000.0, 1000.0)
    assert counts[0] == counts[1] == counts[2]
    assert counts[0] == pytest.approx(area / (eng.editor.crystal_spacing ** 2 * math.sqrt(0.75)), rel=0.05)


def test_blocked_places_are_parked_without_a_wait(make_engine):
    eng = _lj(make_engine)
    if not eng.solver.parks:
        pytest.skip("this backend filters them out")
    add_disk(eng, CX, CY, 150.0)
    first = eng.num_active
    add_disk(eng, CX + 200.0, CY, 150.0)
    parked = eng.pos[:eng.num_active, 0] < ALIVE_MIN
    assert int(eng.particles.escaped) == int(parked.sum()) > 0 and not parked[:first].any()
    assert bool((eng.pos[:eng.num_active][parked] == PARKED).all()) and not eng.vel[:eng.num_active][parked].any()


def test_nothing_fits_into_a_dense_scene(make_engine):
    eng = _lj(make_engine)
    dense_disk(eng, CX, CY, 200.0, 20000)
    before = eng.num_active
    add_disk(eng, CX, CY, 100.0)
    eng.settle()
    assert eng.num_active == before


def test_the_lattice_stays_on_the_mesh():
    lattice = Lattice(1000.0, 700.0, 44.9)
    rows, columns = sites = lattice.take(500.0, 350.0, 2000.0)
    assert sites.shape == (2, lattice.rows * lattice.columns) and lattice.take(500.0, 350.0, 2000.0).shape == (2, 0)
    x, y = (columns + 0.25 + rows % 2 / 2) * 44.9, (rows + 0.5) * 44.9 * math.sqrt(0.75)
    assert min(x.min(), 1000.0 - x.max(), y.min(), 700.0 - y.max()) > 0.2 * 44.9
    for corner in ((0.0, 0.0), (1000.0, 700.0), (-300.0, 350.0), (500.0, 1200.0)):
        lattice = Lattice(1000.0, 700.0, 44.9)
        found = lattice.take(*corner, 200.0)
        expected = np.hypot(x - corner[0], y - corner[1]) <= 200.0
        assert np.array_equal(np.sort(found[0] * 1000 + found[1]), np.sort((rows * 1000 + columns)[expected]))


@pytest.mark.parametrize("backend", ["torch", "taichi"])
@pytest.mark.parametrize("spacing", [44.9, 7.3])
def test_the_occupied_places_are_those_near_a_particle(backend, spacing):
    lattice = Lattice(1000.0, 700.0, spacing)
    rows, columns = lattice.take(500.0, 350.0, 2000.0)
    g = torch.Generator().manual_seed(2)
    pos = torch.rand((800, 2), generator=g) * torch.tensor([1000.0, 700.0])
    pos[:4] = torch.tensor([[0.0, 0.0], [999.9, 699.9], [0.0, 699.9], [999.9, 0.0]])
    if backend == "taichi":
        pos[4:20] = PARKED
    occupied = torch.zeros((lattice.rows, lattice.columns), dtype=torch.int32)
    reach = OCCUPIED_REACH * spacing
    kernels = K.TorchBackend() if backend == "torch" else K.TaichiBackend(block_local=False)
    kernels.mark_occupied(pos, len(pos), spacing, reach, occupied)
    places = torch.from_numpy(np.stack(((columns + 0.25 + rows % 2 / 2) * spacing,
                                        (rows + 0.5) * spacing * math.sqrt(0.75)), 1)).float()
    expected = torch.cdist(places, pos).min(dim=1).values < reach
    assert 0 < int(expected.sum()) < len(places) and torch.equal(occupied[rows, columns] > 0, expected)


def test_the_brush_does_not_weaken_the_scene(make_engine):
    """A stamp and a stroke elsewhere leave the divisor at 1, and so does erasing a dense place."""
    eng = _lj(make_engine)
    stroke = Stroke(eng, 150.0, 70000, vel_mult=1.0)
    stroke.begin(CX, CY)
    for i in range(20):
        stroke.spray(CX + 20.0 * i, CY, DT)
        eng.step(DT)
    assert float(eng.crowding._held) == pytest.approx(1.0, abs=0.1)
    dense_disk(eng, CX, CY + 1000.0, 200.0, 20000)
    eng.step(DT)
    assert float(eng.crowding._held) > 10.0
    eng.editor.remove_particles(CX, CY + 1000.0, 400.0)
    eng.step(DT)
    assert float(eng.crowding._held) > 10.0
    eng.editor.end_erasing()
    eng.step(DT)
    assert float(eng.crowding._held) == pytest.approx(1.0, abs=0.1)
