"""CIC deconvolution of the PM kernel (capped 1 / W(k)^2): closer to the exact pair force a few cells out, no extra
direction error in the far field, no self-force."""
import math

import pytest
import torch

from particle_mesh.physics import engine as E
from particle_mesh.physics.pm_solver import CIC_DECONV_MAX_GAIN
from particle_mesh.physics.potentials import attraction, unit_params
from particle_mesh.settings import SETTINGS

CS = E.PHYSICS_CELL_SIZE
CX, CY = E.UNIVERSE_W / 2.0, E.UNIVERSE_H / 2.0


@pytest.fixture(scope="module")
def eng():
    torch.manual_seed(0)
    e = E.SimulationEngine(initial_particles=2)
    e.uniform_gravity_mag = 0.0
    e.sort_interval = 0
    e.G = 1.0
    e.gravity_range = E.FORCE_RANGE_OFF
    e.friction = 0.0
    e.precompute_kernel()
    return e


def _accel(eng, points):
    """Acceleration of particle 0 among `points` (all at rest, unit mass) from one tiny PM step."""
    n = len(points)
    eng.num_active = n
    eng.pos[:n] = torch.tensor(points)
    eng.vel[:n] = 0.0
    eng.masses[:n] = 1
    dt = 1e-4
    eng.step(dt)
    eng.settle()
    assert eng.num_active == n
    return eng.vel[0].cpu() / dt


def _pair_errors(eng, sep_cells, deconvolve, trials=12):
    """(mean radial bias, max tangential error), both relative to the exact force, over random orientations and
    sub-cell offsets of a pair sep_cells apart near the mesh centre."""
    eng.pm_solver.cic_deconvolve = deconvolve
    gen = torch.Generator().manual_seed(1)
    sep = sep_cells * CS
    exact = float(attraction('gravity', eng._physics_params(), torch.tensor(sep, dtype=torch.float64)))
    bias, tang = 0.0, 0.0
    for _ in range(trials):
        ang = float(torch.rand(1, generator=gen)) * 2 * math.pi
        ox, oy = (torch.rand(2, generator=gen) * CS).tolist()
        u = (math.cos(ang), math.sin(ang))
        a = _accel(eng, [[CX + ox, CY + oy], [CX + ox + u[0] * sep, CY + oy + u[1] * sep]])
        bias += (float(a[0] * u[0] + a[1] * u[1]) / exact - 1.0) / trials
        tang = max(tang, abs(float(a[0] * u[1] - a[1] * u[0])) / exact)
    return bias, tang


def test_deconvolution_is_on_by_default_and_reaches_the_solver(eng):
    assert SETTINGS.cic_deconvolve is True
    fresh = E.SimulationEngine(initial_particles=0)
    assert fresh.pm_solver.cic_deconvolve is SETTINGS.cic_deconvolve


def test_deconvolution_window_is_capped(eng):
    d = eng.pot_manager.cic_deconvolution(CIC_DECONV_MAX_GAIN)
    s = eng.pot_manager.isolated_size
    assert d.shape == (s, s // 2 + 1) and d.dtype == torch.float32
    assert d[0, 0].item() == pytest.approx(1.0)
    assert float(d.max()) == pytest.approx(CIC_DECONV_MAX_GAIN)
    # Below the cap it is 1 / (sinc^2(f_x) sinc^2(f_y))^2: at a quarter of the Nyquist frequency on one axis
    m = s // 8
    f = m / s
    assert d[0, m].item() == pytest.approx((math.pi * f / math.sin(math.pi * f)) ** 4, rel=1e-4)


def test_deconvolution_reduces_the_near_field_bias(eng):
    """CIC deposit + gather smooth the field twice, so the PM force is too weak a few cells out."""
    bias_off, _ = _pair_errors(eng, 2, False)
    bias_on, _ = _pair_errors(eng, 2, True)
    assert bias_off < 0
    assert abs(bias_on) < abs(bias_off)
    bias3_on, _ = _pair_errors(eng, 3, True)
    assert abs(bias3_on) <= 0.03


@pytest.mark.parametrize("sep_cells,max_tan", [(5, 0.02), (10, 0.01)])
def test_deconvolution_keeps_the_far_field_isotropic(eng, sep_cells, max_tan):
    """Uncapped, 1 / W^2 (~37x at the corner) amplified aliasing into 8-12% direction errors at 5-10 cells on a
    coarse mesh; the cap keeps them at the level of the plain CIC force."""
    _, tang = _pair_errors(eng, sep_cells, True)
    assert tang <= max_tan


def test_single_particle_feels_no_self_force(eng):
    eng.pm_solver.cic_deconvolve = True
    gen = torch.Generator().manual_seed(2)
    a2 = float(attraction('gravity', eng._physics_params(), torch.tensor(2 * CS, dtype=torch.float64)))
    for _ in range(8):
        ox, oy = (torch.rand(2, generator=gen) * CS).tolist()
        assert float(_accel(eng, [[CX + ox, CY + oy]]).norm()) <= 1e-3 * a2


def test_lennard_jones_kernel_is_not_deconvolved(eng):
    """The boosted high frequencies ring LJ's steep core out past sigma (on the 2048^2 / cell-4 mesh the attractive
    tail turned repulsive), so LJ keeps the plain kernel."""
    from particle_mesh.physics.pm_solver import CIC_DECONV_POTENTIALS
    assert 'lennard_jones' not in CIC_DECONV_POTENTIALS and 'gravity' in CIC_DECONV_POTENTIALS
    s = eng.pm_solver
    s.cic_deconvolve = True
    params = unit_params(eng._physics_params())
    scale = 1.0 / s.isolated_size ** 2 / s.phi_unit
    for potential in ('lennard_jones', 'gravity'):
        plain = eng.pot_manager.get_fourier_kernel(potential, params).mul_(scale)
        assert torch.allclose(s.effective_kernel(potential, params), plain) == (potential == 'lennard_jones')


def test_toggling_deconvolution_applies_on_the_next_solve(eng):
    s = eng.pm_solver
    pair = [[CX, CY], [CX + 2 * CS, CY]]
    s.cic_deconvolve = False
    off = float(_accel(eng, pair)[0])
    version = s.kernel_version
    s.cic_deconvolve = True
    on = float(_accel(eng, pair)[0])
    assert s.kernel_version == version + 1 and on > off * 1.01
