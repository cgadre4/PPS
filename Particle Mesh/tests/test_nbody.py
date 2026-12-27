"""N-body: the fused Taichi kernel (AUDIT §8 F36) must match the tiled torch reference."""
import math

import pytest
import torch

from particle_mesh.physics import engine as E
from particle_mesh.physics.nbody_solver import DirectNBodySolver
from support import DEVICE, TEST_SETTINGS


@pytest.mark.parametrize("potential", ["gravity", "harmonic", "lennard_jones", "coulomb"])
@pytest.mark.parametrize("force_range", [300.0, math.inf], ids=["screened", "unscreened"])
def test_taichi_kernel_matches_torch(potential, force_range):
    dev = DEVICE
    g = torch.Generator(device=dev).manual_seed(11)
    N = 1500
    pos = torch.rand(N, 2, device=dev, generator=g) * 800.0
    pos[1] = pos[0] + 0.01                                   # near-coincident pair (softening / LJ clamp)
    masses = torch.randint(0, 2, (N,), device=dev, dtype=torch.int8, generator=g) * 2 - 1
    params = dict(G=0.64, force_range=force_range, spring_k=0.1, epsilon=1000.0, sigma=20.0, softening_length=1.5)
    ref = DirectNBodySolver(dev, use_taichi=False).solve(pos, masses, potential, params)
    fused = DirectNBodySolver(dev, use_taichi=True).solve(pos, masses, potential, params)
    for a, b in zip(ref, fused, strict=True):
        assert a.device == b.device
        scale = float(a.abs().max()) + 1e-6
        assert float((a - b).abs().max()) <= 1e-4 * scale + 1e-4


def test_engine_uses_fused_kernel_by_default(make_engine):
    eng = make_engine(100, 'nbody')
    assert eng.nbody_solver.use_taichi


def test_nbody_mode_builds_nothing_of_the_pm_solver(make_engine, centre):
    """No field grids, no Fourier kernels, particle arrays of the N-body cap; and every command still works."""
    eng = make_engine(100, 'nbody')
    assert eng.pm_solver is None and len(eng.pos) == eng.capacity() == TEST_SETTINGS.nbody_max_particles
    eng.warm_up()
    for potential in E.POTENTIALS:
        eng.set_potential(potential)
        eng.request_kernel_rebuild()
        eng._kernel_dirty_since -= 1.0                       # the slider has been still long enough
        eng.add_galaxy(*centre, 200.0, count=500, vel_mult=1.0)
        eng.step(1e-3)
        assert eng._kernel_dirty_since is None
    before = eng.num_active
    eng.remove_particles(*centre, 50.0)
    eng.settle()
    assert 0 < eng.num_active < before and bool(torch.isfinite(eng.vel[:eng.num_active]).all())


@pytest.mark.parametrize("potential", ["gravity", "harmonic", "lennard_jones", "coulomb"])
def test_nbody_tiling_matches_single_tile(potential):
    """AUDIT 3.5: row tiling must not change the result."""
    dev = DEVICE
    g = torch.Generator(device=dev).manual_seed(7)
    N = 1500
    pos = torch.rand(N, 2, device=dev, generator=g) * 800.0
    pos[1] = pos[0] + 0.01                                             # near-coincident pair (clamps/softening)
    masses = torch.randint(0, 2, (N,), device=dev, dtype=torch.int8, generator=g) * 2 - 1
    params = dict(G=0.64, force_range=300.0, spring_k=0.1, epsilon=1000.0, sigma=20.0, softening_length=1.5)
    whole = DirectNBodySolver(dev, tile_elements=N * N, use_taichi=False).solve(pos, masses, potential, params)
    tiled = DirectNBodySolver(dev, tile_elements=N * 37, use_taichi=False).solve(pos, masses, potential, params)
    for a, b in zip(whole, tiled, strict=True):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-3)
