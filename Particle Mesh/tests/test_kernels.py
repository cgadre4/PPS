"""The torch and Taichi particle-kernel backends must agree, and torch on the accelerator must match torch on CPU.
(The fused particle pass has its own file, test_particle_pass.py.)
Taichi kernels are fed CPU tensors, which every Taichi arch accepts (copied when memory isn't shared)."""
import math
from types import SimpleNamespace

import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.geometry import GridSpec
from particle_mesh.kernels import torch_impl as KT
from particle_mesh.kernels.interface import PARKED
from particle_mesh.view_state import ViewWindow
from support import DEVICE

W, H, CS = 64, 48, 2.0
UW, UH = W * CS, H * CS
N = 20000


def _inputs():
    g = torch.Generator().manual_seed(1)
    pos = torch.rand(N, 2, generator=g) * torch.tensor([UW, UH])
    # Edge cases: exactly 0, just inside the far edge, exactly at it, slightly negative, slightly beyond
    edge = torch.tensor([[0.0, 0.0], [UW - 1e-4, UH - 1e-4], [UW, UH], [-0.3, 5.0], [UW + 0.4, UH * 0.5], [1.0, UH]])
    pos[:len(edge)] = edge
    mass = torch.randint(0, 2, (N,), dtype=torch.int8, generator=g) * 2 - 1
    phi = torch.zeros(H, 2 * W)
    phi[:, :W] = torch.randn(H, W, generator=g) * 0.5
    gas = K.Gas(torch.rand(H, W, generator=g), CS, 2.0, 1.4, 0.2, 0.8, 1.05)
    return pos, mass, phi, gas


def _run(backend, device):
    pos, mass, phi, gas = _inputs()
    p = SimpleNamespace(pos=pos.to(device), vel=torch.zeros(N, 2, device=device), masses=mass.to(device), num_active=N,
                        grid=GridSpec(W, H, CS), tile=1, held_from=math.inf,
                        escaped=torch.zeros(1, dtype=torch.int32, device=device))
    dens = torch.zeros(H, 2 * W, device=device)
    backend.deposit(p.pos, p.masses, N, dens, CS, W)
    deposited = dens[:, :W].cpu().clone()
    view = backend.splat_view(p.pos, N, ViewWindow(3.0, -2.0, 0.85, 80, 60))
    assert view.shape == (80, 60)                               # (view_w, view_h), x-major
    # Charge and strength scale the field; gas pressure and uniform gravity take neither
    backend.advance(p, phi.to(device), dens, CS, K.Push(0.37, 0.9, True, 1.6, (0.3, -0.2)),
                    gas._replace(density=gas.density.to(device)))
    return deposited, p.pos.cpu(), p.vel.cpu(), view.cpu().long(), mass


def test_torch_matches_taichi():
    """Clamped CIC (open boundary): particles past the edge deposit onto and gather from the edge cells."""
    d_t, p_t, v_t, s_t, mass = _run(K.TorchBackend(), "cpu")
    d_a, p_a, v_a, s_a, _ = _run(K.TaichiBackend(block_local=False), "cpu")
    assert (d_t - d_a).abs().max() < 1e-4
    assert abs(float(d_t.sum()) - float(mass.float().sum())) < 1e-2      # charge conserved by CIC
    left = ((p_t < 0) | (p_t >= torch.tensor([UW, UH]))).any(1)
    assert 0 < int(left.sum()) < N // 4 and bool((p_a[left] == PARKED).all())
    assert (v_t - v_a)[~left].abs().max() < 1e-4
    assert (p_t - p_a)[~left].abs().max() < 1e-3
    assert torch.equal(s_t, s_a)


@pytest.mark.parametrize("backend", [K.TorchBackend(), K.TaichiBackend()], ids=["torch", "taichi"])
def test_deposit_into_a_row_padded_buffer(backend):
    """The PM solver deposits into an (H, S) buffer whose columns >= W are its FFT padding: the (H, W) part matches
    the plain deposit, and the padding columns are never touched (overwrites in place, twice)."""
    pos0, mass, _, _ = _inputs()
    plain = torch.zeros(H, W)
    backend.deposit(pos0, mass, N, plain, CS, W)
    wide = torch.full((H, 2 * W), 7.0)
    wide[:, :W] = -1.0
    for _ in range(2):
        backend.deposit(pos0, mass, N, wide, CS, W)
    assert (wide[:, :W] - plain).abs().max() < 1e-4
    assert bool((wide[:, W:] == 7.0).all())


@pytest.mark.skipif(not (torch.cuda.is_available() or (hasattr(torch, "xpu") and torch.xpu.is_available())),
                    reason="no GPU torch device")
def test_torch_gpu_matches_cpu():
    device = "cuda" if torch.cuda.is_available() else "xpu"
    d_c, p_c, v_c, s_c, _ = _run(K.TorchBackend(), "cpu")
    d_g, p_g, v_g, s_g, _ = _run(K.TorchBackend(), device)
    assert (d_g - d_c).abs().max() < 1e-4
    assert (v_g - v_c).abs().max() < 1e-4
    assert (p_g - p_c).abs().max() < 1e-3
    assert torch.equal(s_g, s_c)


def test_torch_stencil_is_shared_but_never_stale(monkeypatch):
    """The torch backend builds the CIC stencil once per step (deposits + gather), and again after any write to the
    positions."""
    pos, mass, phi, _ = _inputs()
    backend, built = K.TorchBackend(), []
    build = KT.cic_stencil
    monkeypatch.setattr(KT, "cic_stencil", lambda *a: (built.append(1), build(*a))[1])
    p = SimpleNamespace(pos=pos, vel=torch.zeros(N, 2), masses=mass, num_active=N,
                        grid=GridSpec(W, H, CS), held_from=math.inf)
    dens = torch.zeros(H, 2 * W)
    for step in range(2):
        backend.deposit(p.pos, p.masses, N, dens, CS, W)
        backend.deposit(p.pos, p.masses.abs(), N, dens, CS, W)      # Coulomb with pressure
        backend.advance(p, phi, dens, CS, K.Push(1e-3))
        assert len(built) == step + 1
    backend.deposit(p.pos, p.masses, N, dens, CS, W)
    p.pos[0] = 1.0
    backend.deposit(p.pos, p.masses, N, dens, CS, W)
    assert len(built) == 4
    assert backend.fused is False and backend.advance(p, phi, dens, CS, K.Push(1e-3)) is None


def test_backend_selection_never_hands_taichi_unshared_tensors():
    backend = K.make_backend(DEVICE, "auto")
    if K.taichi_shares_memory(DEVICE):
        assert backend.name == "taichi"
    else:
        assert backend.name == "torch"


def test_unknown_backend_is_an_error():
    """A typo must not silently turn the fused kernels off."""
    assert K.make_backend(torch.device("cpu"), "Torch").name == "torch"
    with pytest.raises(ValueError, match="KERNEL_BACKEND"):
        K.make_backend(torch.device("cpu"), "tachi")
