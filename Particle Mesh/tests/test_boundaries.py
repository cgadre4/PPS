"""Open boundary (deletion + isolated, zero-padded square FFT), the only boundary, and the shared PM / N-body force
law."""
import math

import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.physics import engine as E
from particle_mesh.physics.potentials import attraction

CS = E.PHYSICS_CELL_SIZE
CY = E.UNIVERSE_H / 2.0 + CS / 2
# LJ checks scale with the grid: PM resolves the core only to about the CIC width (sigma = 20 cells here)
LJ_SIGMA = 20 * CS


def _pair_accel(make_engine, solver, potential, x0, x1, force_range=8192.0, **params):
    """x-acceleration of particle 0 (at x0) from particle 1 (at x1), both at rest, after one tiny step."""
    eng = make_engine(2, solver)
    eng.potential_type = potential
    eng.G = params.get('G', 1.0)
    eng.spring_k = params.get('spring_k', 0.1)
    eng.epsilon = params.get('epsilon', 1000.0)
    eng.sigma = params.get('sigma', 40.0)
    eng.gravity_range = force_range
    eng.friction = 0.0
    eng.precompute_kernel()
    eng.pos[0] = torch.tensor([x0, CY])
    eng.pos[1] = torch.tensor([x1, CY])
    eng.vel[:2] = 0.0
    eng.masses[:2] = 1
    dt = 1e-3
    eng.step(dt)
    assert eng.num_active == 2
    return eng.vel[0, 0].item() / dt


def _law(potential, sep, force_range=math.inf, **params):
    p = {'G': 1.0, 'spring_k': 0.1, 'epsilon': 1000.0, 'sigma': 40.0, 'softening_length': 1.5,
         'force_range': force_range, **params}
    return float(attraction(potential, p, torch.tensor(float(sep), dtype=torch.float64)))


def test_open_boundary_deletes_escaped_particles(make_engine):
    eng = make_engine(3)
    eng.G = 1e-6
    eng.friction = 0.0
    eng.precompute_kernel()
    eng.pos[:3] = torch.tensor([[1.0, CY], [E.UNIVERSE_W / 2, CY], [E.UNIVERSE_W - 1.0, CY]])
    eng.vel[:3] = torch.tensor([[-2000.0, 0.0], [0.0, 0.0], [5.0, 3.0]])
    eng.step(1.0 / 120.0)
    assert eng.num_active == 2                                   # the first one left through x = 0
    assert eng.pos[0, 0].item() == pytest.approx(E.UNIVERSE_W / 2, abs=1e-2)
    assert eng.vel[1, 1].item() == pytest.approx(3.0, abs=1e-3)  # survivors keep their state, compacted in order
    for _ in range(60):
        eng.step(1.0 / 120.0)
    assert eng.num_active == 1                                   # the third crossed x = universe_w


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_nothing_wraps_around_at_any_edge(make_engine, solver):
    """A particle leaving through any edge is gone: it never reappears at the opposite edge."""
    W, H = E.UNIVERSE_W, E.UNIVERSE_H
    eng = make_engine(5, solver)
    eng.G = 1e-6
    eng.friction = 0.0
    eng.precompute_kernel()
    eng.pos[:5] = torch.tensor([[1.0, H / 2], [W - 1.0, H / 2], [W / 2, 1.0], [W / 2, H - 1.0], [W / 2, H / 2]])
    v = 600.0
    eng.vel[:5] = torch.tensor([[-v, 0.0], [v, 0.0], [0.0, -v], [0.0, v], [0.0, 0.0]])
    for _ in range(3):
        eng.step(1.0 / 60.0)
    assert eng.num_active == 1
    assert eng.pos[0].tolist() == pytest.approx([W / 2, H / 2], abs=1e-2)   # only the resting one is left


def test_periodic_mode_is_gone(make_engine):
    """The periodic torus was removed (and reflective walls before it): open is the only boundary."""
    eng = make_engine(1)
    assert not hasattr(E, 'BOUNDARY_MODES')
    for name in ('boundary_mode', 'periodic', 'toggle_boundary'):
        assert not hasattr(eng, name), name
    for backend in (K.TorchBackend(), K.TaichiBackend()):
        assert not hasattr(backend, 'wrap')


def test_open_spawn_outside_the_mesh_is_dropped(make_engine):
    eng = make_engine(0)
    eng.add_galaxy(0.0, CY, 50.0, count=10000, vel_mult=0.0)     # disk centred on the left edge
    assert 3500 < eng.num_active < 6500
    assert bool((eng.pos[:eng.num_active, 0] >= 0).all())


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_no_attraction_through_the_edge(make_engine, solver):
    """Two particles near opposite edges attract across the mesh, never through the edge (no periodic images)."""
    x0, x1 = 100.0 + CS / 2, E.UNIVERSE_W - 100.0 + CS / 2
    a = _pair_accel(make_engine, solver, 'gravity', x0, x1)
    assert a > 0
    assert a == pytest.approx(1.0 / (x1 - x0), rel=0.05)         # free-space |a| = G m / r


def test_pressure_smoothing_does_not_wrap(make_engine):
    """Gas pressure smooths the density on the zero-padded spectrum: a clump at the left edge exerts no pressure
    at the right edge (an unpadded FFT smoothing leaked it across)."""
    eng = make_engine(0)
    n = 20000
    g = torch.Generator(device=eng.device).manual_seed(3)
    pos = torch.rand(n, 2, device=eng.device, generator=g) * torch.tensor([2 * CS, E.UNIVERSE_H / 4],
                                                                          device=eng.device)
    pos[:, 1] += E.UNIVERSE_H * 3 / 8
    eng.load_particles_from_array(pos.cpu().numpy())
    eng.G = 1e-6
    eng.softening_length = 4 * CS                                 # smoothing length: 4 cells
    eng.set_pressure_model('isothermal')
    eng.pressure_strength = 1000.0
    eng.precompute_kernel()
    eng.step(1e-6)
    px = eng.pm_solver._px
    assert float(px[:, :8].abs().max()) > 0
    assert float(px[:, -8:].abs().max()) <= 1e-4 * float(px[:, :8].abs().max())


@pytest.mark.parametrize("potential,sep,force_range,rel", [
    ("gravity", 20 * CS, 8192.0, 0.05),
    ("gravity", 1500 * CS, 8192.0, 0.05),
    ("gravity", 200 * CS, 300.0, 0.05),       # screened: same exp(-r/range) form in both solvers
    ("coulomb", 20 * CS, 8192.0, 0.05),
    ("harmonic", 300 * CS, 8192.0, 0.05),
    ("harmonic", 300 * CS, 100.0, 0.05),      # beyond 2 x range: still attractive
    ("lennard_jones", 0.75 * LJ_SIGMA, 8192.0, 0.6),   # inside sigma: repulsive core (steep: CIC smooths it, ~1.4x)
    ("lennard_jones", 1.5 * LJ_SIGMA, 8192.0, 0.25),   # beyond the minimum: attractive tail
])
def test_open_pm_matches_nbody_force_law(make_engine, potential, sep, force_range, rel):
    cx = E.UNIVERSE_W / 2.0 + CS / 2
    x0, x1 = cx - sep / 2, cx + sep / 2
    params = {"sigma": LJ_SIGMA} if potential == "lennard_jones" else {}
    a_pm = _pair_accel(make_engine, "pm", potential, x0, x1, force_range, **params)
    a_nb = _pair_accel(make_engine, "nbody", potential, x0, x1, force_range, **params)
    expected = _law(potential, x1 - x0, force_range if force_range < 8192.0 else math.inf, **params)
    if potential == 'harmonic':
        expected *= 0.5                                            # mean-field 1/N with N = 2
    assert a_nb == pytest.approx(expected, rel=1e-3)
    assert math.copysign(1, a_pm) == math.copysign(1, expected)
    assert a_pm == pytest.approx(expected, rel=rel)


def test_lennard_jones_core_repels_in_nbody(make_engine):
    """N-body LJ had the sign flipped (core attracted, tail repelled)."""
    cx = E.UNIVERSE_W / 2.0
    assert _pair_accel(make_engine, 'nbody', 'lennard_jones', cx - 15.0, cx + 15.0) < 0
    assert _pair_accel(make_engine, 'nbody', 'lennard_jones', cx - 30.0, cx + 30.0) > 0


def test_harmonic_springs_stay_attractive(make_engine):
    """The PM spring potential was screened instead of the force, so springs pushed apart beyond 2 x range."""
    cx = E.UNIVERSE_W / 2.0 + CS / 2
    assert _pair_accel(make_engine, 'pm', 'harmonic', cx - 300.0, cx + 300.0, 100.0) > 0


def test_isolated_kernel_is_square(make_engine):
    eng = make_engine(0)
    eng.precompute_kernel()
    s = 2 * max(E.GRID_W, E.GRID_H)
    assert eng.pm_solver.K_k.shape == (s, s // 2 + 1)
    assert eng.pm_solver.phi.shape == (E.GRID_H, E.GRID_W) or eng.pm_solver.field_valid is False


def test_force_range_at_max_means_no_screening(make_engine):
    eng = make_engine(0)
    eng.gravity_range = E.FORCE_RANGE_OFF
    assert eng._physics_params()['force_range'] == math.inf
    eng.gravity_range = 100.0
    assert eng._physics_params()['force_range'] == 100.0


@pytest.mark.parametrize("potential", ["gravity", "coulomb"])
@pytest.mark.parametrize("sep_cells,force_range", [(30, 300.0), (60, 300.0), (200, 300.0), (20, 1000.0)])
def test_screened_pm_matches_nbody(make_engine, potential, sep_cells, force_range):
    """Gravity/Coulomb with a finite force range use the N-body law exp(-r/range) / r in both solvers."""
    cx = E.UNIVERSE_W / 2.0 + CS / 2
    sep = sep_cells * CS
    x0, x1 = cx - sep / 2, cx + sep / 2
    a_pm = _pair_accel(make_engine, "pm", potential, x0, x1, force_range)
    a_nb = _pair_accel(make_engine, "nbody", potential, x0, x1, force_range)
    expected = _law(potential, sep, force_range)
    assert a_nb == pytest.approx(expected, rel=1e-3)
    assert a_pm == pytest.approx(expected, rel=0.05)


def test_sample_forces_matches_the_cic_gather_at_the_edge(make_engine):
    """Spawn orbit speeds sample the field like the gather does: clamped (edge-replicated) at the mesh edge."""
    eng = make_engine(0)
    solver = eng.pm_solver
    w = solver.grid_w
    cols = torch.arange(w, device=eng.device)
    solver.fx.copy_((cols == w - 1).float().expand(solver.grid_h, w))   # fx = 1 in the last column only, fy = 0
    solver.fy.zero_()
    x = torch.tensor([[0.1 * CS, CY], [(w - 0.2) * CS, CY], [5.5 * CS, CY]], device=eng.device)
    ax, ay = solver.sample_forces(x)
    # 0.1 cell from the left edge: all weight on cell 0; 0.2 cell from the right edge: all on cell w-1
    assert ax.tolist() == pytest.approx([0.0, 1.0, 0.0], abs=1e-3)
    assert ay.abs().max().item() == 0.0


def test_rho_k_is_the_padded_spectrum_subsampled(make_engine):
    """The minimap's density spectrum comes from the solve's zero-padded FFT (no FFT of its own) and equals the
    unpadded rfft2 of the deposited density."""
    eng = make_engine(50000)
    eng.precompute_kernel()
    eng.step(1e-6)
    s = eng.pm_solver
    rho_k = s.rho_k
    ref = torch.fft.rfft2(s.density_grid)
    assert rho_k.shape == ref.shape
    if s._spectrum_stride is not None:
        assert rho_k.data_ptr() == s._rho_k_padded.data_ptr()     # a view, not a new transform
    assert float((rho_k - ref).abs().max()) <= 1e-4 * float(ref.abs().max())


def test_bandpass_view_does_not_wrap(make_engine):
    """The band-passed main view filters the zero-padded spectrum: a clump at the right edge leaves no ghost at the
    left edge (an unpadded irfft2 filter put 20-40% of it there)."""
    from particle_mesh.render.mesh_renderer import _radial_bandpass
    eng = make_engine(0)
    n = 20000
    g = torch.Generator(device=eng.device).manual_seed(4)
    pos = torch.rand(n, 2, device=eng.device, generator=g) * torch.tensor([2 * CS, E.UNIVERSE_H / 4],
                                                                          device=eng.device)
    pos[:, 0] += E.UNIVERSE_W - 2 * CS
    pos[:, 1] += E.UNIVERSE_H * 3 / 8
    eng.load_particles_from_array(pos.cpu().numpy())
    eng.G = 1e-6
    eng.precompute_kernel()
    eng.step(1e-6)
    s = eng.pm_solver
    mask = _radial_bandpass(s.pot_manager.padded_k_sq(), 0.0, 0.5 / CS, 0.1 / CS)     # low-pass
    filtered = s.filtered_density(mask)
    assert filtered.shape == s.density_grid.shape
    right = float(filtered[:, -4:].abs().max())
    assert right > 0
    assert float(filtered[:, :4].abs().max()) <= 1e-4 * right
    # An all-pass mask gives the density back
    ones = torch.ones_like(mask)
    assert torch.allclose(s.filtered_density(ones), s.density_grid, atol=1e-3 * float(s.density_grid.max()))
