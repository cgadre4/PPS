"""The field solve's free-space convolution (kernels.convolution) against a float64 zero-padded reference."""
import math

import pytest
import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels import taichi_launch
from particle_mesh.kernels.convolution import (
    COLUMNS_FROM,
    TaichiConvolution,
    TaichiConvolution4096,
    TorchConvolution,
    make_convolution,
)
from particle_mesh.kernels.grid_ops import neg_gradient
from particle_mesh.physics.kernel_build import KernelBuild
from particle_mesh.physics.potentials import PotentialsManager
from particle_mesh.physics.registry import POTENTIALS
from support import DEVICE, force_params, machine_settings, make_engine

PARAMS = force_params(sigma=5.0).unit()
# rms force error allowed, relative to the rms force. This is float32 rounding in phi, whose range grows with the mesh:
# measured 4e-6 (gravity) to 1.0e-5 (harmonic) at 64 cells and 1.9e-5 to 3.5e-5 at 256, the same on CPU and CUDA and
# the same as rfft2 / irfft2 in float32.
MAX_ERROR = {64: 1.5e-5, 256: 5e-5}
DEVICES = sorted({'cpu', DEVICE.type})


def _kernel(w, h, device, potential):
    """The potential's kernel with the inverse FFT's 1 / S^2 folded in, as the solver hands it over."""
    manager = PotentialsManager(GridSpec(w, h, 1.0), device)
    return KernelBuild(manager, POTENTIALS[potential], PARAMS, 1.0 / manager.isolated_size ** 2).finish()


def _density(w, h, device):
    """A clumpy random density in the row-padded (H, S) layout."""
    g = torch.Generator().manual_seed(1)
    rho = torch.zeros(h, 2 * max(w, h))
    rho[:, :w] = torch.rand(h, w, generator=g) ** 6
    return rho.to(device)


def _reference(row_pad, kernel, w, h):
    s = row_pad.shape[1]
    spectrum = torch.fft.rfft2(row_pad.double(), s=(s, s))
    return torch.fft.irfft2(spectrum * kernel.double(), s=(s, s), norm='forward')[:h, :w]


def _force_error(phi, ref):
    """rms force error relative to the rms force."""
    gx, gy, rx, ry = (torch.empty_like(ref) for _ in range(4))
    neg_gradient(phi.to(ref.dtype), gx, gy, 1.0)
    neg_gradient(ref, rx, ry, 1.0)
    return float(torch.hypot(gx - rx, gy - ry).norm() / torch.hypot(rx, ry).norm())


@pytest.mark.parametrize("device", DEVICES)
@pytest.mark.parametrize("potential", POTENTIALS)
@pytest.mark.parametrize("w,h", [(64, 64), (64, 48), (48, 64), (256, 256)])
def test_torch_convolution_matches_float64(w, h, potential, device):
    kernel, row_pad = _kernel(w, h, torch.device(device), potential), _density(w, h, device)
    conv = TorchConvolution(GridSpec(w, h, 1.0))
    conv.set_kernel(kernel)
    ref = _reference(row_pad, kernel, w, h)
    before = row_pad.clone()
    first = conv.solve(row_pad)
    assert first.shape == row_pad.shape and first.is_contiguous()
    assert _force_error(first[:, :w], ref) <= MAX_ERROR[max(w, h)]
    assert torch.equal(row_pad, before)                                 # the density is left alone
    second = conv.solve(row_pad)                                        # and the buffers stay clean between calls
    assert torch.equal(second[:, :w], first[:, :w]) and second.data_ptr() != first.data_ptr()
    assert not conv._columns[:, h:].any()


@pytest.mark.parametrize("potential", POTENTIALS)
def test_kernels_are_even_in_ky(potential):
    """TaichiConvolution stores only the rows ky <= S / 2 and mirrors them."""
    kernel = _kernel(256, 256, torch.device('cpu'), potential)
    assert (kernel[1:] - kernel[1:].flip(0)).abs().max() <= 1e-6 * kernel.abs().max()


N = 8192
BIG, SMALL = GridSpec(N, N, 1.0), GridSpec(64, 64, 1.0)
needs_taichi_fft = pytest.mark.skipif(not TaichiConvolution.supports(machine_settings().grid, DEVICE),
                                      reason="needs torch and Taichi on CUDA, and a profile with the 8192 mesh")


@pytest.mark.machine
@needs_taichi_fft
@pytest.mark.parametrize("potential", POTENTIALS)
def test_taichi_convolution_matches_torch(potential):
    """The fused column kernel against the torch path on the full-size mesh, twice (it sums into a reused buffer)."""
    kernel, row_pad = _kernel(N, N, DEVICE, potential), _density(N, N, DEVICE)
    torch_path, taichi_path = TorchConvolution(BIG), TaichiConvolution(DEVICE)
    torch_path.set_kernel(kernel)
    taichi_path.set_kernel(kernel)
    del kernel
    ref = torch_path.solve(row_pad)[:, :N]
    for _ in range(2):
        phi = taichi_path.solve(row_pad)
        assert phi.shape == row_pad.shape and phi.is_contiguous()
        assert (phi[:, :N] - ref).abs().max() <= 2e-6 * ref.abs().max()
    assert not row_pad[:, N:].any()


@pytest.mark.machine
@needs_taichi_fft
def test_the_rows_come_back_as_torch_transforms_them(monkeypatch):
    """The own kernel for the inverse of the rows against torch's, which stands in for it until it is loaded: so the change from
    one to the other in the middle of a run is not to be seen. The rest of its result is never written."""
    conv = TaichiConvolution(DEVICE)
    conv.set_kernel(_kernel(N, N, DEVICE, "gravity"))
    list(conv.warm_up())
    single = torch.zeros((N, 2 * N), device=DEVICE)
    single[5000, 3000] = 1.0
    for row_pad in (_density(N, N, DEVICE), single):
        phi = conv.solve(row_pad)
        assert conv.inverse_ready
        with monkeypatch.context() as patch:
            patch.setattr(TaichiConvolution, "inverse_ready", False)
            ref = conv.solve(row_pad)[:, :N]
        assert (phi[:, :N] - ref).abs().max() <= 1e-6 * ref.abs().max()
        del phi, ref
    assert not conv.solve(torch.zeros_like(single))[:, :N].any()


@pytest.mark.machine
@needs_taichi_fft
def test_the_faster_way_on_the_4096_mesh(monkeypatch):
    """It is torch's until the kernel has been asked for, and after that the potential is the same."""
    monkeypatch.setattr(taichi_launch, "_COMPILED", set())
    n, grid = N // 2, GridSpec(N // 2, N // 2, 2.0)
    conv, kernel, row_pad = TaichiConvolution4096(grid, DEVICE), _kernel(n, n, DEVICE, "gravity"), _density(n, n, DEVICE)
    single = torch.zeros_like(row_pad)
    single[3000, 1000] = 1.0
    list(conv.warm_up())
    conv.set_kernel(kernel)
    assert (conv.name, conv.faster_from) == ("torch", COLUMNS_FROM)
    refs = [conv.solve(density)[:, :n] for density in (row_pad, single)]
    conv.prepare_faster()
    assert (conv.name, conv.faster_from) == ("taichi", math.inf)
    late = TaichiConvolution4096(grid, DEVICE)          # another one knows that it is there
    late.set_kernel(kernel)
    assert late.name == "taichi" and torch.equal(late._kernel, conv._kernel)
    for density, ref in zip((row_pad, single), refs, strict=True):
        phi = conv.solve(density)
        assert phi.shape == row_pad.shape and phi.is_contiguous()
        assert (phi[:, :n] - ref).abs().max() <= 1e-6 * ref.abs().max()
    assert not conv.solve(torch.zeros_like(single))[:, :n].any()


@needs_taichi_fft
def test_without_the_faster_way_torch_goes_on(monkeypatch):
    def fail(*args):
        raise RuntimeError("no")
    monkeypatch.setattr(taichi_launch, "_COMPILED", set())
    monkeypatch.setattr("particle_mesh.kernels.convolution.compile_kernel", fail)
    conv = TaichiConvolution4096(SMALL, DEVICE)
    conv.set_kernel(_kernel(64, 64, DEVICE, "gravity"))
    before = conv.solve(_density(64, 64, DEVICE))
    with pytest.raises(RuntimeError):
        conv.prepare_faster()
    assert conv.faster_from == math.inf and torch.equal(conv.solve(_density(64, 64, DEVICE))[:, :64], before[:, :64])


@pytest.mark.machine
@needs_taichi_fft
def test_warm_up_only_compiles(capsys, monkeypatch):
    """And it says so, because that can take a while, but only if there is something to compile."""
    monkeypatch.setattr(taichi_launch, "_COMPILED", set())
    conv = TaichiConvolution(DEVICE)
    list(conv.warm_up())
    assert "FFT kernel" in capsys.readouterr().out
    list(conv.warm_up())
    list(TaichiConvolution(DEVICE).warm_up())
    assert not capsys.readouterr().out
    assert conv._kernel is None and not conv._columns.any()


def test_choice():
    """Only the 8192 mesh on CUDA gets a Taichi kernel, and the 4096 one later; asking for it anywhere else is an error, not a
    fallback."""
    cpu = torch.device('cpu')
    auto = 'taichi' if TaichiConvolution.supports(BIG, DEVICE) else 'torch'
    assert make_convolution(BIG, DEVICE).name == auto
    assert make_convolution(BIG, DEVICE, 'torch').name == 'torch'
    medium = GridSpec(N // 2, N // 2, 2.0)
    assert make_convolution(medium, DEVICE, "torch").faster_from == make_convolution(medium, cpu).faster_from == math.inf
    if auto == "taichi":
        assert isinstance(make_convolution(medium, DEVICE), TaichiConvolution4096)
        assert make_convolution(medium, DEVICE, "taichi").faster_from in (0, math.inf)         # inf: another test has loaded it
    assert make_convolution(BIG, cpu).name == make_convolution(SMALL, DEVICE).name == 'torch'
    for args in ((SMALL, DEVICE, 'taichi'), (BIG, cpu, 'taichi'), (BIG, DEVICE, 'cufft')):
        with pytest.raises(ValueError, match="FFT_KERNEL"):
            make_convolution(*args)


@pytest.mark.machine
def test_the_torch_backend_never_gets_the_taichi_fft():
    """KERNEL_BACKEND "torch" (for machines where Taichi cannot see torch's memory) covers the FFT too."""
    assert make_engine(settings=machine_settings(), kernel_backend="torch").solver.convolution.name == 'torch'


@pytest.mark.parametrize("built", [True, False])
def test_the_present_way_stays_if_the_faster_one_finds_no_memory(monkeypatch, built):
    """Its kernel is as large as the mesh, and another program may have the rest of the memory."""
    def full(*args):
        raise torch.OutOfMemoryError("no memory")
    monkeypatch.setattr(taichi_launch, "_COMPILED", set())
    monkeypatch.setattr("particle_mesh.kernels.convolution.compile_kernel", lambda *args: None)
    monkeypatch.setattr("particle_mesh.kernels.taichi_fft.thread_kernel" if built else
                        "particle_mesh.kernels.taichi_fft.twiddles", full)
    conv, density = TaichiConvolution4096(SMALL, DEVICE), _density(64, 64, DEVICE)
    conv.set_kernel(_kernel(64, 64, DEVICE, "gravity"))
    before = conv.solve(density)
    with pytest.raises(torch.OutOfMemoryError):
        conv.prepare_faster()
    assert conv.name == "torch" and torch.equal(conv.solve(density)[:, :64], before[:, :64])
