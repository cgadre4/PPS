"""N-body: the fused Taichi kernel (AUDIT §8 F36) must match the tiled torch reference."""
import math

import pytest
import torch

from particle_mesh.kernels import nbody_accel
from particle_mesh.physics.nbody_solver import DirectNBodySolver
from particle_mesh.physics.registry import POTENTIALS
from support import DEVICE, FIELD_FORCES, TEST_SETTINGS, add_disk, force_params


@pytest.mark.parametrize("potential", FIELD_FORCES.values(), ids=list(FIELD_FORCES))
@pytest.mark.parametrize("force_range", [300.0, math.inf], ids=["screened", "unscreened"])
def test_taichi_kernel_matches_torch(potential, force_range):
    dev = DEVICE
    g = torch.Generator(device=dev).manual_seed(11)
    N = 1500
    pos = torch.rand(N, 2, device=dev, generator=g) * 800.0
    pos[1] = pos[0] + 0.01                                   # near-coincident pair (softening / LJ clamp)
    masses = torch.randint(0, 2, (N,), device=dev, dtype=torch.int8, generator=g) * 2 - 1
    params = force_params(gravity=0.64, coulomb=5.0, sigma=20.0, force_range=force_range)
    ref = DirectNBodySolver(dev, use_taichi=False).solve(pos, masses, potential, params)
    fused = DirectNBodySolver(dev, use_taichi=True).solve(pos, masses, potential, params)
    for a, b in zip(ref, fused, strict=True):
        assert a.device == b.device
        scale = float(a.abs().max()) + 1e-6
        assert float((a - b).abs().max()) <= 1e-4 * scale + 1e-4


def test_the_kernels_refuse_what_they_do_not_know():
    """Instead of taking it for the last one that they have."""
    pos, masses = torch.zeros((2, 2), device=DEVICE), torch.ones(2, dtype=torch.int8, device=DEVICE)
    with pytest.raises(Exception, match="no such force law"):
        nbody_accel(pos, masses, 99, False, 1.0, 1.0, 1.0, 0.0)


def test_engine_uses_fused_kernel_by_default(make_engine):
    eng = make_engine(100, 'nbody')
    assert eng.solver.use_taichi


def test_nbody_mode_builds_nothing_of_the_pm_solver(make_engine, centre):
    """No field grids, no Fourier kernels, particle arrays of the N-body cap; and every command still works."""
    eng = make_engine(100, 'nbody')
    assert not hasattr(eng.solver, "phi_pad") and not eng.solver.has_field
    with pytest.raises(RuntimeError, match="no field"):
        _ = eng.field
    assert len(eng.pos) == eng.capacity() == TEST_SETTINGS.nbody_max_particles
    eng.warm_up()
    for potential in POTENTIALS:
        eng.set_potential(potential)
        eng.set_param("softening_length", 2.0 + eng.num_active / 1e4)
        add_disk(eng, *centre, 200.0, count=500, vel_mult=1.0)
        eng.step(1e-3)
    before = eng.num_active
    eng.editor.remove_particles(*centre, 50.0)
    eng.settle()
    assert 0 < eng.num_active < before and bool(torch.isfinite(eng.vel[:eng.num_active]).all())


@pytest.mark.parametrize("potential", FIELD_FORCES.values(), ids=list(FIELD_FORCES))
def test_nbody_tiling_matches_single_tile(potential):
    """AUDIT 3.5: row tiling must not change the result."""
    dev = DEVICE
    g = torch.Generator(device=dev).manual_seed(7)
    N = 1500
    pos = torch.rand(N, 2, device=dev, generator=g) * 800.0
    pos[1] = pos[0] + 0.01                                             # near-coincident pair (clamps/softening)
    masses = torch.randint(0, 2, (N,), device=dev, dtype=torch.int8, generator=g) * 2 - 1
    params = force_params(gravity=0.64, coulomb=5.0, sigma=20.0, force_range=300.0)
    whole = DirectNBodySolver(dev, tile_elements=N * N, use_taichi=False).solve(pos, masses, potential, params)
    tiled = DirectNBodySolver(dev, tile_elements=N * 37, use_taichi=False).solve(pos, masses, potential, params)
    for a, b in zip(whole, tiled, strict=True):
        assert torch.allclose(a, b, rtol=1e-4, atol=1e-3)
