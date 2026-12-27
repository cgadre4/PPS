"""Physics behaviour checks (each was a verified audit bug or a property of the open boundary)."""
import math

import numpy as np
import pytest
import torch

from support import TEST_SETTINGS, WORLD_H, WORLD_W, machine_settings

UW, UH = WORLD_W, WORLD_H


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_friction_never_flips_velocity(make_engine, centre, solver):
    """AUDIT 2.3: damping is exp(-friction*dt), even at max friction x max time scale."""
    eng = make_engine(1, solver)
    eng.G = 1e-6
    eng.precompute_kernel()
    eng.pos[0] = torch.tensor(centre)
    eng.vel[0] = torch.tensor([1.0, 0.0])
    eng.friction = 5.0
    dt = 100.0 / 120.0
    eng.step(dt)
    assert eng.vel[0, 0].item() == pytest.approx(math.exp(-5.0 * dt), abs=1e-3)


def _pair(make_engine, potential, q_left, q_right, x_left, x_right, y, solver='pm', G=100.0):
    eng = make_engine(2, solver)
    eng.potential_type = potential
    eng.G = eng.coulomb = G
    eng.gravity_range = 8192.0
    eng.friction = 0.0
    eng.precompute_kernel()
    eng.pos[0] = torch.tensor([x_left, y])
    eng.pos[1] = torch.tensor([x_right, y])
    eng.vel[:2] = 0.0
    eng.masses[0] = q_left
    eng.masses[1] = q_right
    eng.step(0.01)
    return eng.vel[0, 0].item(), eng.vel[1, 0].item()


@pytest.mark.parametrize("solver", ["pm", "nbody"])
@pytest.mark.parametrize("potential,q_left,q_right,attract", [
    ("gravity", 1, 1, True),
    ("coulomb", 1, -1, True),
    ("coulomb", 1, 1, False),
    ("coulomb", -1, -1, False),
])
def test_pair_force_signs(make_engine, centre, solver, potential, q_left, q_right, attract):
    """AUDIT 2.2: Coulomb uses each particle's own charge; gravity attracts."""
    cx, cy = centre
    vl, vr = _pair(make_engine, potential, q_left, q_right, cx - 20, cx + 20, cy, solver)
    if attract:
        assert vl > 0 > vr
    else:
        assert vl < 0 < vr


@pytest.mark.parametrize("charge,signs", [("+", {1}), ("-", {-1}), ("mixed", {1, -1})])
def test_the_brush_paints_the_charge_it_is_told_to(make_engine, centre, charge, signs):
    eng = make_engine()
    eng.set_potential("coulomb")
    eng.add_galaxy(*centre, 50.0, count=2000, charge=charge)
    assert set(eng.masses[:eng.num_active].tolist()) == signs
    eng.set_potential("gravity")
    eng.add_galaxy(*centre, 50.0, count=2000, charge=charge)
    assert set(eng.masses[:eng.num_active].tolist()) == {1}         # elsewhere it is a mass
    with pytest.raises(ValueError, match="positive"):
        eng.add_galaxy(*centre, 50.0, charge="positive")


def test_a_charged_disk_blows_itself_up(make_engine):
    """One stroke of positive charges is at least 20 % wider after half a second than it would be without the force. And
    gravity's constant has nothing to do with it."""
    radius = []
    for coulomb in (1e-9, None):
        eng = make_engine()
        eng.set_potential("coulomb")
        eng.G = 0.0
        x, y = WORLD_W / 2, WORLD_H / 2
        eng.add_galaxy(x, y, 150.0, count=20000, vel_mult=1.0)      # with the default constant's thermal speed
        eng.coulomb = coulomb or eng.coulomb
        for _ in range(60):
            eng.step(1.0 / 120.0)
        eng.settle()
        assert eng.num_active == 20000
        radius.append(float((eng.pos[:20000] - torch.tensor([x, y], device=eng.device)).norm(dim=1).median()))
    assert radius[1] > 1.2 * radius[0]


def test_nbody_particle_cap(make_engine, centre):
    """AUDIT 2.5: brush and image spawning respect NBODY_MAX_PARTICLES; PM is not capped by it."""
    eng = make_engine(100, 'nbody')
    eng.add_galaxy(*centre, 200.0, count=10**6)
    assert eng.num_active == TEST_SETTINGS.nbody_max_particles
    eng.load_particles_from_array(np.full((5000, 2), centre[0], dtype=np.float32))
    assert eng.num_active == TEST_SETTINGS.nbody_max_particles
    pm = make_engine(100, 'pm')
    pm.add_galaxy(*centre, 200.0, count=50000)
    assert pm.num_active == 50100


def test_particle_leaving_does_not_reappear(make_engine, centre):
    """Open boundary: a particle crossing the right edge is deleted, not wrapped onto the left edge."""
    eng = make_engine(1)
    eng.G = 1e-6
    eng.precompute_kernel()
    eng.friction = 0.0
    eng.pos[0] = torch.tensor([UW - 1.0, centre[1]])
    eng.vel[0] = torch.tensor([300.0, 0.0])
    eng.step(0.01)
    eng.settle()
    assert eng.num_active == 0


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_edge_pair_attracts_across_the_mesh(make_engine, centre, solver):
    vl, vr = _pair(make_engine, 'gravity', 1, 1, 10.0, UW - 10.0, centre[1], solver)
    assert vr < 0 < vl          # pulled toward each other across the mesh, never through the x boundary


def test_sorting_preserves_physics(make_engine):
    a = make_engine(200000)
    b = make_engine(0)
    n = a.num_active
    b.pos[:n] = a.pos[:n]
    b.vel[:n] = a.vel[:n]
    b.masses[:n] = a.masses[:n]
    b.num_active = n
    for eng in (a, b):
        eng.G = 1.0
        eng.precompute_kernel()
    b.particles.sort()
    p = b.particles
    keys = b.kernels.sort_keys(p.pos, n, p.grid.cell_size * p.tile, p.tiles_x, p.tiles_y).to(torch.int32)
    assert bool((keys[1:] >= keys[:-1]).all())
    a.step(0.01)
    b.step(0.01)
    assert (a.pm_solver.density_grid - b.pm_solver.density_grid).abs().max() < 1e-3
    ea = float(torch.sort(a.vel[:n].norm(dim=1))[0].sum())
    eb = float(torch.sort(b.vel[:n].norm(dim=1))[0].sum())
    assert ea == pytest.approx(eb, rel=1e-4)


@pytest.mark.machine
@pytest.mark.skipif(machine_settings().grid.width < 8192, reason="the profile has no 8192 mesh")
def test_a_step_with_as_many_particles_as_fit(make_machine_engine):
    """100M on the desktop: every array in use to its last row, and a sort, which needs all the spare ones."""
    n = machine_settings().max_particles
    eng = make_machine_engine(n)
    eng.sort_interval = 1
    eng.precompute_kernel()
    last = eng.pos[n - 1].clone()
    for _ in range(2):
        eng.step(1e-3)
    assert eng.num_active == n == int(eng.live_count) and not torch.equal(eng.pos[n - 1], last)
    assert float(eng.pm_solver.density_grid.sum(dtype=torch.float64)) == pytest.approx(n, rel=1e-6)
    assert bool(torch.isfinite(eng.vel[:n]).all())
