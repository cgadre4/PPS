"""Open boundary (deletion + isolated, zero-padded square FFT), which is the default, and the shared PM / N-body force
law."""
import math

import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.grid_ops import gaussian_smooth, gaussian_weights, pressure_acceleration
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.pm_solver import ParticleMeshSolver
from particle_mesh.physics.potentials import PotentialsManager
from support import CS, DEVICE, GRID, WORLD_H, WORLD_W, add_all, add_disk, force_law, force_params, machine_settings

CENTRE_Y = WORLD_H / 2.0 + CS / 2
# LJ checks scale with the grid: PM resolves the core only to about the CIC width (sigma = 20 cells here)
LJ_SIGMA = 20 * CS


def _pair_accel(make_engine, solver, potential, x0, x1, force_range=8192.0, **params):
    """x-acceleration of particle 0 (at x0) from particle 1 (at x1), both at rest, after one tiny step."""
    eng = make_engine(2, solver)
    eng.potential_type = potential
    eng.G = eng.coulomb = params.get('G', 1.0)
    if potential == 'harmonic':
        eng.spring_k = 0.1
    eng.epsilon = params.get('epsilon', 1000.0)
    eng.sigma = params.get('sigma', 40.0)
    eng.gravity_range = force_range
    eng.friction = 0.0
    eng.precompute_kernel()
    y = eng.grid.world_h / 2.0 + eng.grid.cell_size / 2
    eng.pos[0] = torch.tensor([x0, y])
    eng.pos[1] = torch.tensor([x1, y])
    eng.vel[:2] = 0.0
    eng.masses[:2] = 1
    dt = 1e-3
    eng.step(dt)
    eng.settle()
    assert eng.num_active == 2
    return eng.vel[0, 0].item() / dt


def test_open_boundary_deletes_escaped_particles(make_engine):
    eng = make_engine(3)
    eng.G = 1e-6
    eng.friction = 0.0
    eng.precompute_kernel()
    eng.pos[:3] = torch.tensor([[1.0, CENTRE_Y], [WORLD_W / 2, CENTRE_Y], [WORLD_W - 1.0, CENTRE_Y]])
    eng.vel[:3] = torch.tensor([[-2000.0, 0.0], [0.0, 0.0], [5.0, 3.0]])
    eng.step(1.0 / 120.0)
    eng.settle()                                                 # escapes are parked first
    assert eng.num_active == 2                                   # the first one left through x = 0
    assert eng.pos[0, 0].item() == pytest.approx(WORLD_W / 2, abs=1e-2)
    assert eng.vel[1, 1].item() == pytest.approx(3.0, abs=1e-3)  # survivors keep their state, compacted in order
    for _ in range(60):
        eng.step(1.0 / 120.0)
    eng.settle()
    assert eng.num_active == 1                                   # the third crossed x = universe_w


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_nothing_wraps_around_at_any_edge(make_engine, solver):
    """A particle leaving through any edge is gone: it never reappears at the opposite edge."""
    W, H = WORLD_W, WORLD_H
    eng = make_engine(5, solver)
    eng.G = 1e-6
    eng.friction = 0.0
    eng.precompute_kernel()
    eng.pos[:5] = torch.tensor([[1.0, H / 2], [W - 1.0, H / 2], [W / 2, 1.0], [W / 2, H - 1.0], [W / 2, H / 2]])
    v = 600.0
    eng.vel[:5] = torch.tensor([[-v, 0.0], [v, 0.0], [0.0, -v], [0.0, v], [0.0, 0.0]])
    for _ in range(3):
        eng.step(1.0 / 60.0)
    eng.settle()
    assert eng.num_active == 1
    assert eng.pos[0].tolist() == pytest.approx([W / 2, H / 2], abs=1e-2)   # only the resting one is left


def test_open_spawn_outside_the_mesh_is_dropped(make_engine):
    eng = make_engine(0)
    add_disk(eng, 0.0, CENTRE_Y, 50.0, count=10000, vel_mult=1.0)     # disk centred on the left edge
    add_disk(eng, -51.0, CENTRE_Y, 50.0, count=10000)                 # all of it is outside
    assert eng.num_active <= 10000
    eng.step(1e-6)
    eng.settle()
    assert 3500 < eng.num_active < 6500
    assert bool((eng.pos[:eng.num_active, 0] >= 0).all())


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_no_attraction_through_the_edge(make_engine, solver):
    """Two particles near opposite edges attract across the mesh, never through the edge (no periodic images)."""
    x0, x1 = 100.0 + CS / 2, WORLD_W - 100.0 + CS / 2
    a = _pair_accel(make_engine, solver, 'gravity', x0, x1)
    assert a > 0
    assert a == pytest.approx(1.0 / (x1 - x0), rel=0.05)         # free-space |a| = G m / r


def test_pressure_smoothing_does_not_wrap(make_engine):
    """Gas pressure smooths the density with zeros around the mesh: a clump at the left edge exerts no pressure at
    the right edge (an unpadded FFT smoothing leaked it across)."""
    eng = make_engine(0)
    n = 20000
    g = torch.Generator(device=eng.device).manual_seed(3)
    pos = torch.rand(n, 2, device=eng.device, generator=g) * torch.tensor([2 * CS, WORLD_H / 4],
                                                                          device=eng.device)
    pos[:, 1] += WORLD_H * 3 / 8
    add_all(eng, pos)
    eng.G = 1e-6
    eng.softening_length = 4 * CS                                 # smoothing length: 4 cells
    eng.set_pressure_model('isothermal')
    eng.sound_speed = 30.0 / math.sqrt(eng.G * n)
    eng.precompute_kernel()
    eng.step(1e-6)
    gas = eng.solver.gas
    px, _ = pressure_acceleration(gas, *(torch.empty_like(gas.density) for _ in range(2)))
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
    cx = WORLD_W / 2.0 + CS / 2
    x0, x1 = cx - sep / 2, cx + sep / 2
    params = {"sigma": LJ_SIGMA} if potential == "lennard_jones" else {}
    a_pm = _pair_accel(make_engine, "pm", potential, x0, x1, force_range, **params)
    a_nb = _pair_accel(make_engine, "nbody", potential, x0, x1, force_range, **params)
    expected = force_law(potential, x1 - x0, force_params(
        force_range=force_range if force_range < 8192.0 else math.inf, **params))
    if potential == 'harmonic':
        expected *= 0.5                                            # mean-field 1/N with N = 2
    assert a_nb == pytest.approx(expected, rel=1e-3)
    assert math.copysign(1, a_pm) == math.copysign(1, expected)
    assert a_pm == pytest.approx(expected, rel=rel)


@pytest.mark.machine
def test_force_law_on_this_machines_mesh(make_machine_engine):
    grid = machine_settings().grid
    sep = 20 * grid.cell_size
    x0 = grid.world_w / 2.0 + grid.cell_size / 2 - sep / 2
    expected = force_law("gravity", sep, force_params())
    assert _pair_accel(make_machine_engine, "nbody", "gravity", x0, x0 + sep) == pytest.approx(expected, rel=1e-3)
    assert _pair_accel(make_machine_engine, "pm", "gravity", x0, x0 + sep) == pytest.approx(expected, rel=0.05)


def test_lennard_jones_core_repels_in_nbody(make_engine):
    """N-body LJ had the sign flipped (core attracted, tail repelled)."""
    cx = WORLD_W / 2.0
    assert _pair_accel(make_engine, 'nbody', 'lennard_jones', cx - 15.0, cx + 15.0) < 0
    assert _pair_accel(make_engine, 'nbody', 'lennard_jones', cx - 30.0, cx + 30.0) > 0


def test_harmonic_springs_stay_attractive(make_engine):
    """The PM spring potential was screened instead of the force, so springs pushed apart beyond 2 x range."""
    cx = WORLD_W / 2.0 + CS / 2
    assert _pair_accel(make_engine, 'pm', 'harmonic', cx - 300.0, cx + 300.0, 100.0) > 0


def test_isolated_kernel_is_square(make_engine):
    eng = make_engine(0)
    s = GRID.isolated_size
    assert eng.solver.effective_kernel(eng.potential, eng.force_params).shape == (s, s // 2 + 1)
    assert eng.solver.phi.shape == (GRID.height, GRID.width)


def test_force_range_at_max_means_no_screening(make_engine):
    eng = make_engine(0)
    eng.gravity_range = eng.force_range_off
    assert eng.force_params.force_range == math.inf
    eng.gravity_range = 100.0
    assert eng.force_params.force_range == 100.0


@pytest.mark.parametrize("potential", ["gravity", "coulomb"])
@pytest.mark.parametrize("sep_cells,force_range", [(30, 300.0), (60, 300.0), (200, 300.0), (20, 1000.0)])
def test_screened_pm_matches_nbody(make_engine, potential, sep_cells, force_range):
    """Gravity/Coulomb with a finite force range use the N-body law exp(-r/range) / r in both solvers."""
    cx = WORLD_W / 2.0 + CS / 2
    sep = sep_cells * CS
    x0, x1 = cx - sep / 2, cx + sep / 2
    a_pm = _pair_accel(make_engine, "pm", potential, x0, x1, force_range)
    a_nb = _pair_accel(make_engine, "nbody", potential, x0, x1, force_range)
    expected = force_law(potential, sep, force_params(force_range=force_range))
    assert a_nb == pytest.approx(expected, rel=1e-3)
    assert a_pm == pytest.approx(expected, rel=0.05)


@pytest.mark.parametrize("backend", ["torch", "taichi"])
@pytest.mark.parametrize("gamma,stride", [(None, 1), (1.0, 1), (1.67, 1), (1.67, 2)],
                         ids=["no gas", "isothermal", "polytropic", "coarse gas"])
def test_sample_forces_matches_the_cic_gather(backend, gamma, stride):
    """Spawn orbit speeds and arrows sample the field, and the gas pressure, exactly like the particle gather of both
    backends, including within half a cell of every mesh edge (clamped CIC, one-sided differences)."""
    kernels = K.TorchBackend() if backend == "torch" else K.TaichiBackend(block_local=False)
    w, h, cs, cpu = 64, 48, 2.0, torch.device('cpu')
    grid = GridSpec(w, h, cs)
    solver = ParticleMeshSolver(grid, cpu, PotentialsManager(grid, cpu), kernels)
    g = torch.Generator().manual_seed(4)
    phi_pad = torch.zeros(h, 2 * w)
    phi_pad[:, :w] = torch.randn(h, w, generator=g)
    solver.phi_scaled = phi_pad[:, :w]
    solver.strength = 0.7
    if gamma is not None:
        solver.gas_grid.gas = K.Gas(torch.rand(h // stride, w // stride, generator=g), stride * cs, 2.0, gamma, 0.2, 0.7, 1.1)
    edges = torch.tensor([[0.1, 20.0], [0.9, 20.2], [w * cs - 0.1, 31.0], [w * cs - 0.9, 30.0], [50.0, 0.1],
                          [50.3, h * cs - 0.1], [0.2, 0.3], [w * cs - 0.2, h * cs - 0.3], [w * cs - 0.2, 0.3]])
    x = torch.cat((edges, torch.rand(2000, 2, generator=g) * torch.tensor([w * cs, h * cs])))
    n = len(x)
    store = ParticleStore(n, grid, cpu, kernels)
    store.append(x, torch.zeros(n, 2), torch.ones(n, dtype=torch.int8))
    dt = 2.0 ** -10                                                     # short enough that nobody leaves the mesh
    kernels.advance(store, phi_pad, torch.zeros(h, 2 * w), cs, K.Push(dt, strength=solver.strength), solver.gas)
    assert int(store.escaped) == 0
    vel = store.vel / dt
    ax, ay = solver.sample_forces(solver.corners(x), solver.gas_corners(x))
    assert (torch.stack((ax, ay), 1) - vel).abs().max() <= 1e-4     # the backends' own parity (test_kernels)
    assert float(vel[:len(edges)].abs().min()) > 0.0                    # the edge points do feel a force


@pytest.mark.parametrize("sigma", [1.0, 1.5, 4.0, 10.0])
def test_gaussian_smoothing_is_a_free_space_gaussian(sigma):
    """The pressure's real-space smoothing against the exact zero-padded convolution in float64, with mass on the
    edges and corners: nothing wraps, nothing goes negative."""
    n, s = 96, 256
    g = torch.Generator().manual_seed(6)
    grid = torch.rand(n, n, generator=g) ** 8
    grid[0, 0] = grid[n // 2, n - 1] = grid[n - 1, 3] = 5.0
    # Transform of the untruncated sampled Gaussian. Above 1.4 cells it equals exp(-k^2 sigma^2 / 2) to 1e-4; at 1
    # cell the band limit of that formula alone would ring at 2e-3 of the peak.
    x = torch.fft.fftfreq(s, 1.0 / s, dtype=torch.float64)
    line = torch.exp(-0.5 * (x / sigma) ** 2)
    window = torch.fft.fft(line / line.sum()).real
    ref = torch.fft.ifft2(torch.fft.fft2(grid.double(), s=(s, s)) * window[:, None] * window[None, :]).real[:n, :n]
    for device in {torch.device('cpu'), DEVICE}:
        out = gaussian_smooth(grid.to(device), gaussian_weights(sigma, device)).cpu()
        assert (out - ref).abs().max() <= 1e-4 * ref.max()
        assert float(out.min()) >= 0.0


def test_fft_padding_stays_zero(make_engine):
    """The padding of the persistent buffers is never written: after field solves, pressure and potential switches it
    is still exactly zero."""
    eng = make_engine(20000)
    s = eng.solver
    eng.set_pressure_model('isothermal')
    for potential in ('gravity', 'coulomb', 'lennard_jones', 'gravity'):
        eng.set_potential(potential)
        for _ in range(2):
            eng.step(1e-3)
        assert not s._row_pad[:, s.grid.width:].any()
        if s.convolution.name == 'torch':
            assert not s.convolution._columns[:, s.grid.height:].any()
    assert s.gas_grid._number is not None                                        # the Coulomb pressure path ran
    assert s.density_grid.data_ptr() == s._row_pad.data_ptr()
