"""The torch and Taichi particle-kernel backends must agree, and torch on the accelerator must match torch on CPU.
Taichi kernels are fed CPU tensors, which every Taichi arch accepts (copied when memory isn't shared)."""
import pytest
import torch

from particle_mesh import kernels as K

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
    fx = torch.randn(H, W, generator=g)
    fy = torch.randn(H, W, generator=g)
    return pos, mass, fx, fy


def _run(backend, device):
    pos0, mass, fx, fy = _inputs()
    pos = pos0.to(device)
    vel = torch.zeros(N, 2, device=device)
    m = mass.to(device)
    dens = torch.zeros(H, W, device=device)
    stencil = backend.prepare(pos, N, CS, W, H)
    backend.deposit(stencil, pos, m, N, dens, CS)
    # Charge and strength scale the field; the extra (pressure) acceleration and uniform gravity take neither
    accel_x, accel_y = fy.to(device) * 0.5, fx.to(device) * 0.5
    backend.gather_integrate(stencil, pos, vel, m, N, fx.to(device), fy.to(device), CS, 0.37, 0.9, True, 1.6,
                             accel_x, accel_y, (0.3, -0.2))
    view = backend.splat_view(pos, N, 3.0, -2.0, 1.7, 80, 60, 2.0)
    assert view.shape == (80, 60)                               # (view_w, view_h), x-major
    return dens.cpu(), pos.cpu(), vel.cpu(), view.cpu().long(), mass


def test_torch_matches_taichi():
    """Clamped CIC (open boundary): particles past the edge deposit onto and gather from the edge cells."""
    d_t, p_t, v_t, s_t, mass = _run(K.TorchBackend(), "cpu")
    d_a, p_a, v_a, s_a, _ = _run(K.TaichiBackend(), "cpu")
    assert (d_t - d_a).abs().max() < 1e-4
    assert abs(float(d_t.sum()) - float(mass.float().sum())) < 1e-2      # charge conserved by CIC
    assert (v_t - v_a).abs().max() < 1e-4
    assert (p_t - p_a).abs().max() < 1e-3
    assert torch.equal(s_t, s_a)


@pytest.mark.parametrize("backend", [K.TorchBackend(), K.TaichiBackend()], ids=["torch", "taichi"])
def test_deposit_into_a_row_padded_buffer(backend):
    """The PM solver deposits into an (H, S) buffer whose columns >= W are its FFT padding: the (H, W) part matches
    the plain deposit, and the padding columns are never touched (overwrites in place, twice)."""
    pos0, mass, _, _ = _inputs()
    plain = torch.zeros(H, W)
    stencil = backend.prepare(pos0, N, CS, W, H)
    backend.deposit(stencil, pos0, mass, N, plain, CS)
    wide = torch.full((H, 2 * W), 7.0)
    wide[:, :W] = -1.0
    for _ in range(2):
        backend.deposit(stencil, pos0, mass, N, wide, CS)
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


def test_backend_selection_never_hands_taichi_unshared_tensors():
    from particle_mesh.physics import engine as E
    backend = K.make_backend(E.DEVICE, "auto")
    if K.taichi_shares_memory(E.DEVICE):
        assert backend.name == "taichi"
    else:
        assert backend.name.startswith("torch")
