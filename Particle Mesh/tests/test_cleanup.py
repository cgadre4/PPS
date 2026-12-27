"""Checks for the cleanup/performance batch (AUDIT 3.1, 3.5, 3.6)."""
import math
import time

import pytest
import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.physics import engine as E
from particle_mesh.physics import potentials
from particle_mesh.physics.nbody_solver import DirectNBodySolver
from particle_mesh.physics.potentials import PotentialsManager
from support import DEVICE


def test_kernels_are_half_spectrum_and_real_where_possible(make_engine):
    """AUDIT 3.1: kernels live in (padded) rfft2 layout, and all of them are real: the signed-offset sample grid is
    even (AUDIT §9)."""
    eng = make_engine()
    s = eng.pot_manager.isolated_size
    for force_range in (100.0, math.inf):
        params = dict(G=1.0, force_range=force_range, spring_k=0.1, epsilon=1000.0, sigma=40.0, softening_length=1.5)
        for potential in ('gravity', 'coulomb', 'harmonic', 'lennard_jones'):
            K = eng.pot_manager.get_fourier_kernel(potential, params)
            assert K.shape == (s, s // 2 + 1) and not K.is_complex() and K.dtype == torch.float32


@pytest.mark.parametrize("potential", ["gravity", "harmonic", "lennard_jones"])
@pytest.mark.parametrize("chunk", [1, 1 << 22])
def test_the_kernel_is_the_transform_of_the_whole_sampled_grid(potential, chunk, monkeypatch):
    """It is built from a quarter of the grid and mirrored, in chunks of rows (chunk 1: one row at a time)."""
    monkeypatch.setattr(potentials, "_SAMPLE_CHUNK", chunk)
    pm = PotentialsManager(GridSpec(48, 64, 4.0), DEVICE)
    params = dict(G=1.0, force_range=300.0, spring_k=1.0, epsilon=1.0, sigma=20.0, softening_length=1.5)
    kernel = pm.get_fourier_kernel(potential, params)
    offsets = pm._offsets(128)
    assert offsets.abs().max() == 64 * 4.0
    table, spacing = pm._radial_potential(potential, params, math.hypot(256.0, 256.0))
    whole = torch.fft.rfft2(pm._sample_rows(table, spacing, offsets, offsets[None, :] ** 2).double())
    assert whole.imag.abs().max() < 1e-6 * whole.real.abs().max()
    assert kernel.shape == (128, 65) and (kernel - whole.real).abs().max() < 1e-6 * whole.real.abs().max()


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


def test_slider_kernel_rebuild_is_debounced(make_engine, centre):
    """AUDIT 3.6: a slider change rebuilds the kernel only after it has been still for KERNEL_REBUILD_DELAY."""
    eng = make_engine(1)
    eng.precompute_kernel()
    eng.pos[0] = torch.tensor(centre)
    before = eng.pm_solver.kernel_version
    eng.step(1e-4)
    depth = float(eng.pm_solver.phi.min())
    eng.softening_length *= 4.0
    eng.request_kernel_rebuild()
    eng.step(1e-4)
    assert eng.pm_solver.kernel_version == before                       # still dragging: no rebuild yet
    assert float(eng.pm_solver.phi.min()) == pytest.approx(depth, rel=1e-3)
    time.sleep(E.KERNEL_REBUILD_DELAY + 0.05)
    eng.step(1e-4)
    assert eng.pm_solver.kernel_version == before + 1
    assert float(eng.pm_solver.phi.min()) > depth + 1e-3 * abs(depth)   # the softer well is shallower
