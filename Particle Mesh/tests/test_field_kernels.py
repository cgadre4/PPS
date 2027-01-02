"""The Fourier kernels of the force laws: how they are stored, what they are the transform of, and when they are rebuilt."""
import gc
import math
import weakref

import pytest
import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.physics import kernel_build, potentials
from particle_mesh.physics.kernel_build import STAGES, KernelBuild
from particle_mesh.physics.potentials import PotentialsManager
from support import DEVICE, FIELD_FORCES, force_params


def test_kernels_are_half_spectrum_and_real_where_possible(make_engine):
    """AUDIT 3.1: kernels live in (padded) rfft2 layout, and all of them are real: the signed-offset sample grid is
    even (AUDIT §9)."""
    eng = make_engine()
    s = eng.solver.pot_manager.isolated_size
    for force_range in (100.0, math.inf):
        params = force_params(force_range=force_range)
        for potential in FIELD_FORCES.values():
            K = KernelBuild(eng.solver.pot_manager, potential, params).finish()
            assert K.shape == (s, s // 2 + 1) and not K.is_complex() and K.dtype == torch.float32


@pytest.mark.parametrize("potential", FIELD_FORCES)
@pytest.mark.parametrize("chunk", [1, 1 << 22])
def test_the_kernel_is_the_transform_of_the_whole_sampled_grid(potential, chunk, monkeypatch):
    """It is built from a quarter of the grid and mirrored, in chunks of rows (chunk 1: one row at a time)."""
    monkeypatch.setattr(potentials, "_SAMPLE_CHUNK", chunk)
    pm = PotentialsManager(GridSpec(48, 64, 4.0), DEVICE)
    params, potential = force_params(force_range=300.0, sigma=20.0).unit(), FIELD_FORCES[potential]
    kernel = KernelBuild(pm, potential, params).finish()
    offsets = pm._offsets(128)
    assert offsets.abs().max() == 64 * 4.0
    whole = torch.fft.rfft2(pm._interpolate(pm.radial_potential(potential, params), offsets, offsets[None, :] ** 2).double())
    assert whole.imag.abs().max() < 1e-6 * whole.real.abs().max()
    assert kernel.shape == (128, 65) and (kernel - whole.real).abs().max() < 1e-6 * whole.real.abs().max()


# ---- following a slider

def _depth(eng):
    return float(eng.solver.phi.min())


def test_a_changed_parameter_acts_when_its_kernel_is_ready(make_engine, centre):
    """One stage of building the kernel per step; until the last one the old kernel stays in use."""
    eng = make_engine(1)
    eng.precompute_kernel()
    eng.pos[0] = torch.tensor(centre)
    before = eng.solver.kernel_version
    eng.step(1e-4)
    depth = _depth(eng)
    eng.set_param("softening_length", 6.0)
    for _ in range(STAGES - 1):
        eng.step(1e-4)
        assert eng.solver.kernel_version == before and _depth(eng) == pytest.approx(depth, rel=1e-3)
    eng.step(1e-4)
    assert eng.solver.kernel_version == before + 1 and eng.solver.kernel_params.softening_length == 6.0
    assert _depth(eng) > depth + 1e-3 * abs(depth)          # the softer well is shallower
    for _ in range(STAGES + 2):
        eng.step(1e-4)
    assert eng.solver.kernel_version == before + 1       # and that was all


def _kernel(eng):
    """The one in use, as the convolution keeps it."""
    return eng.solver.convolution._kernel


@pytest.mark.parametrize("potential", ["gravity", "lennard_jones"])
def test_a_kernel_built_in_stages_is_the_same(make_engine, potential):
    staged, at_once = make_engine(1), make_engine(1)
    for eng in (staged, at_once):
        eng.set_potential(potential)
        eng.precompute_kernel()
        eng.set_param("gravity_range", 700.0)
        eng.set_param("sigma", 90.0)
    for _ in range(STAGES):
        staged.step(1e-4)
    at_once.precompute_kernel()
    assert staged.solver.kernel_version == at_once.solver.kernel_version
    assert torch.equal(_kernel(staged), _kernel(at_once))


@pytest.mark.skipif(DEVICE.type != "cuda", reason="only on CUDA")
@pytest.mark.parametrize("free,asks", [(9 << 30, True), (7 << 30, False)])
def test_the_memory_of_a_build_is_there_before_the_first_one(make_engine, monkeypatch, free, asks):
    engine = make_engine(0)
    asked = []
    monkeypatch.setattr(kernel_build.torch.cuda, "mem_get_info", lambda device: (free, 24 << 30))
    monkeypatch.setattr(kernel_build.torch, "empty", lambda shape, device: asked.append(shape))
    kernel_build.reserve_memory(engine.solver.pot_manager)
    size = engine.solver.pot_manager.isolated_size
    assert asked == ([(size, size // 2 + 1), (size // 2 + 1, size // 2 + 1)] * 2 if asks else [])


def test_a_drag_ends_with_the_last_value(make_engine):
    eng = make_engine(1)
    eng.precompute_kernel()
    before = eng.solver.kernel_version
    for k in range(2 * STAGES + 2):
        eng.set_param("gravity_range", 100.0 + k)
        eng.step(1e-4)
    assert eng.solver.kernel_version == before + 2       # shown while it is dragged
    for _ in range(2 * STAGES):
        eng.step(1e-4)
    assert eng.solver.kernel_params.force_range == 101.0 + 2 * STAGES
    # Whatever the potential does not depend on needs no kernel
    version = eng.solver.kernel_version
    for key in ("sigma", "gravity", "epsilon", "friction"):
        eng.set_param(key, 7.0)
    for _ in range(STAGES + 1):
        eng.step(1e-4)
    assert eng.solver.kernel_version == version


def test_another_potential_ends_a_build(make_engine):
    eng = make_engine(1)
    eng.precompute_kernel()
    eng.set_param("softening_length", 9.0)
    eng.step(1e-4)
    assert eng.solver._build is not None
    eng.set_potential("coulomb")
    assert eng.solver._build is None and eng.solver.kernel_params == eng.potential.shape(eng.force_params)


def test_back_from_springs_the_kernel_is_still_there(make_engine):
    """They need none. Another one is only built if what it depends on has changed meanwhile."""
    eng = make_engine(500)
    eng.precompute_kernel()
    version = eng.solver.kernel_version
    for softening, builds in ((1.5, 0), (4.0, 1)):
        eng.set_potential("springs")
        eng.step(1e-4)
        eng.set_param("softening_length", softening)
        eng.set_potential("gravity")
        assert eng.solver.kernel_version == version + builds and eng.solver.is_ready(eng.law)
        assert not eng.solver.field_valid and eng.solver._build is None, "the field is that of before"
        eng.step(1e-4)
        other = make_engine(0)
        other.set_param("softening_length", softening)
        other.precompute_kernel()
        assert torch.equal(_kernel(eng), _kernel(other)) and eng.solver.field_valid


def test_a_build_that_is_dropped_halfway_is_gone_at_once(make_engine):
    """With its grids, 0.5 GB on the desktop's mesh, while the next kernel is being built."""
    eng = make_engine(1)
    eng.precompute_kernel()
    gc.disable()
    try:
        for end in (lambda: eng.set_potential("coulomb"), lambda: eng.set_physics_multiplier(2)):
            eng.set_param("softening_length", eng.softening_length + 1.0)
            eng.step(1e-4)
            build = weakref.ref(eng.solver._build)
            assert build() is not None
            end()
            assert build() is None
    finally:
        gc.enable()


def test_an_empty_scene_follows_too(make_engine):
    eng = make_engine(0)
    eng.precompute_kernel()
    eng.set_param("softening_length", 9.0)
    for _ in range(STAGES):
        eng.step(1e-4)
    assert eng.solver.kernel_params.softening_length == 9.0
