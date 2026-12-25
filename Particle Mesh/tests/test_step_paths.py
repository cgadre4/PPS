"""Step-path behaviour from the performance work (AUDIT §8: F02, F03, F04, F27, F32)."""
import pytest
import torch

from particle_mesh.physics import engine as E
from particle_mesh import kernels as K
from particle_mesh.kernels.grid_ops import neg_gradient


def test_neg_gradient_matches_reference():
    """F03: slice-based differences equal torch.gradient (one-sided at the open edges)."""
    g = torch.Generator().manual_seed(5)
    phi = torch.randn(48, 64, generator=g)
    cs = 2.0
    fx, fy = torch.empty_like(phi), torch.empty_like(phi)
    neg_gradient(phi, fx, fy, cs)
    gy, gx = torch.gradient(phi)
    rx, ry = -gx / cs, -gy / cs
    assert torch.allclose(fx, rx, atol=1e-6) and torch.allclose(fy, ry, atol=1e-6)


def test_neg_gradient_writes_into_padded_interiors():
    """The torch backend's force buffers are non-contiguous interiors of a padded buffer."""
    phi = torch.randn(32, 40)
    buf = torch.zeros(2, 34, 42)
    fx, fy = buf[0, 1:-1, 1:-1], buf[1, 1:-1, 1:-1]
    neg_gradient(phi, fx, fy, 1.0)
    ref_x = -torch.gradient(phi, dim=1)[0]
    assert torch.allclose(buf[0, 1:-1, 1:-1], ref_x, atol=1e-6)
    assert float(buf[:, 0, :].abs().max()) == 0.0               # halo untouched


@pytest.mark.parametrize("backend", ["torch", "taichi"])
def test_deposit_overwrites(backend):
    """Backends overwrite the density grid (no accumulation across calls)."""
    b = K.TorchBackend() if backend == "torch" else K.TaichiBackend()
    pos = torch.rand(5000, 2) * torch.tensor([128.0, 96.0])
    mass = torch.ones(5000, dtype=torch.int8)
    dens = torch.full((48, 64), 7.0)
    st = b.prepare(pos, 5000, 2.0, 64, 48)
    b.deposit(st, pos, mass, 5000, dens, 2.0)
    first = dens.clone()
    b.deposit(st, pos, mass, 5000, dens, 2.0)
    assert torch.allclose(dens, first) and abs(float(dens.sum()) - 5000) < 1e-2


def test_field_interval_skips_solves(make_engine, monkeypatch):
    """F32: with FIELD_INTERVAL 2 the field is rebuilt every other step (and immediately after a spawn)."""
    eng = make_engine(20000)
    eng.field_interval = 2
    eng.precompute_kernel()
    calls = []
    real = eng.pm_solver.solve_field
    monkeypatch.setattr(eng.pm_solver, "solve_field", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    for _ in range(6):
        eng.step(1e-3)
    assert len(calls) == 3              # steps 0 (dirty and due), 2 and 4; steps 1, 3, 5 reuse the field
    eng.add_galaxy(E.UNIVERSE_W / 2, E.UNIVERSE_H / 2, 50.0, count=1000, vel_mult=1.0)
    before = len(calls)
    eng.step(1e-3)                      # step 6 is due anyway; spawn also forces a rebuild
    eng.step(1e-3)                      # step 7: skipped
    assert len(calls) == before + 1


def test_spawn_then_erase_flushes_orbit_speeds(make_engine):
    """F04: if particles are erased before the next step, pending orbit speeds are applied first."""
    eng = make_engine(0)
    eng.precompute_kernel()
    cx, cy = E.UNIVERSE_W / 2, E.UNIVERSE_H / 2
    eng.add_galaxy(cx, cy, 200.0, count=5000, vel_mult=1.0)
    assert eng._pending_orbits
    eng.remove_particles(10.0, 10.0, 5.0)               # erase far away (nothing there)
    assert not eng._pending_orbits
    speed = eng.vel[:eng.num_active].norm(dim=1)
    assert float(speed.median()) > 0.0


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_uniform_gravity_folded_into_kick(make_engine, centre, solver):
    """F27: uniform gravity is applied in the kick of both solvers."""
    eng = make_engine(1, solver)
    eng.G = 1e-6
    eng.precompute_kernel()
    eng.friction = 0.0
    eng.pos[0] = torch.tensor(centre)
    eng.vel[0] = 0.0
    eng.uniform_gravity_mag = 100.0
    eng.uniform_gravity_angle = 270.0                   # straight down
    eng.step(0.01)
    assert eng.vel[0, 1].item() == pytest.approx(-1.0, abs=1e-3)
    assert abs(eng.vel[0, 0].item()) < 1e-3


def test_neg_gradient_prescaled_skips_the_scale():
    """AUDIT §9 B1: with prescaled=True the caller has folded 1 / (2 dx) into the source."""
    g = torch.Generator().manual_seed(7)
    phi = torch.randn(40, 56, generator=g)
    cs = 4.0
    fx, fy = torch.empty_like(phi), torch.empty_like(phi)
    neg_gradient(phi, fx, fy, cs)
    px, py = torch.empty_like(phi), torch.empty_like(phi)
    neg_gradient(phi * (0.5 / cs), px, py, cs, prescaled=True)
    assert torch.allclose(fx, px, atol=1e-6) and torch.allclose(fy, py, atol=1e-6)


def test_phi_is_the_true_potential(make_engine):
    """The solver keeps phi / (2 dx * strength); phi (property) undoes that, and the forces are -grad(phi)."""
    eng = make_engine(5000)
    eng.G = 0.5                                         # a power of two: rescaling phi is then exact
    eng.step(1e-6)
    s = eng.pm_solver
    assert s.strength == 0.5
    assert torch.allclose(s.phi, s.phi_scaled * (2.0 * E.PHYSICS_CELL_SIZE * eng.G))
    fx, fy = torch.empty_like(s.phi), torch.empty_like(s.phi)
    neg_gradient(s.phi, fx, fy, E.PHYSICS_CELL_SIZE)
    # At cell centres sample_forces reads one grid value: every 7th cell, edges included
    j, i = torch.meshgrid(torch.arange(0, s.grid_h, 7, device=eng.device),
                          torch.arange(0, s.grid_w, 7, device=eng.device), indexing='ij')
    ax, ay = s.sample_forces((torch.stack((i, j), -1).view(-1, 2) + 0.5) * E.PHYSICS_CELL_SIZE)
    scale = float(fx.abs().max())
    assert (fx[j, i].flatten() - ax).abs().max().item() <= 1e-5 * scale + 1e-12
    assert (fy[j, i].flatten() - ay).abs().max().item() <= 1e-5 * scale + 1e-12


def _pair_velocity(eng, centre, **params):
    """x-velocity given to particle 0 by one step next to particle 1, a quarter mesh to the right, after setting
    params. That far, so that float32 rounding in the harmonic potential (~r^2) is well below the force."""
    x, y = centre
    for name, value in params.items():
        setattr(eng, name, value)
    eng.pos[:2] = torch.tensor([[x, y], [x + E.UNIVERSE_W / 4, y]])
    eng.vel[:2] = 0.0
    eng.step(1e-3)
    return eng.vel[0, 0].item()


@pytest.mark.parametrize("potential,name", [("gravity", "G"), ("coulomb", "G"), ("harmonic", "spring_k")])
@pytest.mark.parametrize("field_interval", [1, 2])
def test_strength_acts_on_the_next_step_without_a_rebuild(make_engine, centre, potential, name, field_interval):
    """G, the Coulomb constant and spring_k scale the gathered force: no kernel rebuild, no debounce, and they act
    even on a step that reuses the field (FIELD_INTERVAL 2)."""
    eng = make_engine(2)
    eng.friction = 0.0
    eng.field_interval = field_interval
    eng.set_potential(potential)
    eng.masses[:2] = 1
    v1 = _pair_velocity(eng, centre, **{name: 1.0})
    version = eng.pm_solver.kernel_version
    v2 = _pair_velocity(eng, centre, **{name: 2.5})
    assert eng.pm_solver.kernel_version == version
    assert v1 != 0.0 and v2 == pytest.approx(2.5 * v1, rel=1e-5)


def test_harmonic_mean_field_scale_follows_n(make_engine, centre):
    """The harmonic 1/N is part of the strength: it follows the particle count without a kernel rebuild."""
    eng = make_engine(2)
    eng.friction = 0.0
    eng.set_potential('harmonic')
    v2 = _pair_velocity(eng, centre)
    version = eng.pm_solver.kernel_version
    # Two more particles on top of particle 0: the pull on it is unchanged, but shared among 4 instead of 2
    eng.num_active = 4
    eng.pos[2:4] = torch.tensor(centre)
    eng.vel[2:4] = 0.0
    eng.masses[2:4] = 1
    v4 = _pair_velocity(eng, centre)
    assert eng.pm_solver.kernel_version == version
    assert eng.pm_solver.strength == pytest.approx(eng.spring_k / 4)
    assert v4 == pytest.approx(0.5 * v2, rel=1e-2)
