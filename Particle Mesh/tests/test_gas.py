"""The gas: its sound speed in units of the scene's own, and the smoothing length and speed limit that keep it stable."""
import math

import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.grid_ops import gaussian_smooth, gaussian_weights, sample_pressure, smoothing_stride
from particle_mesh.physics import pm_solver
from support import CS, DEVICE, GRID

DT = 1.0 / 120.0


def _gas_after_a_step(make_engine, n, model="isothermal", dt=DT, speed=0.5, **values):
    eng = make_engine(n)
    eng.set_pressure_model(model)
    eng.sound_speed = speed
    for name, value in values.items():
        setattr(eng, name, value)
    eng.step(dt)
    return eng, eng.pm_solver.gas


def _median_radius(eng):
    p = eng.pos[:eng.num_active]
    return float((p - p.mean(0)).norm(dim=1).median())


def test_gas_holds_the_scene_up(make_engine):
    """100k particles for half a second: with gas they have fallen together less, and nothing has been thrown out."""
    radius = {}
    for model in ("none", "isothermal", "polytropic"):
        eng = make_engine(100000)
        eng.set_pressure_model(model)
        for _ in range(60):
            eng.step(DT)
        eng.settle()
        assert eng.num_active == 100000
        radius[model] = _median_radius(eng)
    assert min(radius["isothermal"], radius["polytropic"]) > 1.002 * radius["none"]


def test_the_sound_speed_is_relative_to_the_scene(make_engine):
    """Half of sqrt(G N), squared; with springs half of 1000 sqrt(k)."""
    eng, gas = _gas_after_a_step(make_engine, 20000)
    assert gas.strength == pytest.approx(0.25 * eng.G * 20000)
    assert eng.pm_solver.sound_speed == pytest.approx((math.sqrt(gas.strength),) * 2)
    eng.set_potential("harmonic")
    eng.step(DT)
    assert eng.pm_solver.sound_speed[1] == pytest.approx(500.0 * math.sqrt(eng.spring_k))


@pytest.mark.parametrize("model,room", [("isothermal", 1.0), ("polytropic", 1.5)])
def test_a_fast_gas_is_smoothed_more(make_engine, model, room):
    """At least 1.5 (2.25) times the way of the sound in a step, and never more than a quarter octave above it."""
    for speed in (1.0, 2.0, 5.0):
        eng, gas = _gas_after_a_step(make_engine, 100000, model, speed=speed)
        travel = 1.5 * room * speed * math.sqrt(eng.G * 100000) * DT
        length = eng.pm_solver._smoothing
        assert max(travel, CS) * 0.9999 <= length <= max(travel, CS) * 2 ** 0.25 * 1.0001
        assert gas.strength == pytest.approx((speed * math.sqrt(eng.G * 100000)) ** 2)
        assert gas.cell_size == CS * smoothing_stride(length / CS, GRID.width, GRID.height)


def test_a_gas_that_is_too_fast_for_the_step_is_slowed_down(make_engine):
    eng, gas = _gas_after_a_step(make_engine, 20000, speed=200.0)
    used, wanted = eng.pm_solver.sound_speed
    assert wanted == pytest.approx(200.0 * math.sqrt(eng.G * 20000))
    assert used == pytest.approx(pm_solver.MAX_SMOOTHING * CS / (1.5 * DT)) and used < wanted
    assert gas.strength == pytest.approx(used ** 2)
    eng.step(DT / 100)
    assert eng.pm_solver.sound_speed == pytest.approx((wanted, wanted))     # a shorter step allows it


def test_a_polytropic_gas_stays_below_the_same_limit(make_engine):
    """Its own sound speed is sqrt(gamma P / rho), which the cap keeps at the speed the smoothing length allows."""
    for speed in (0.5, 2.0, 200.0):
        eng, gas = _gas_after_a_step(make_engine, 20000, "polytropic", speed=speed)
        fastest = math.sqrt(gas.gamma * gas.cap * gas.strength)
        assert fastest == pytest.approx(eng.pm_solver._smoothing / (1.5 * DT))
        assert gas.reference == pytest.approx(8.0 * 20000 / (GRID.world_w * GRID.world_h))


def test_a_step_without_time_has_no_limit(make_engine):
    eng, gas = _gas_after_a_step(make_engine, 2000, "polytropic", dt=0.0)
    assert gas.cap == math.inf and bool(torch.isfinite(eng.vel[:2000]).all())


def test_the_stride_divides_the_mesh():
    assert [smoothing_stride(s, 2048, 1024) for s in (1.0, 4.0, 4.8, 9.0, 9.6, 12.0)] == [1, 1, 2, 2, 4, 4]
    assert smoothing_stride(12.0, 2048, 1022) == 2 and smoothing_stride(12.0, 2047, 1024) == 1


def test_a_coarse_density_gives_nearly_the_same_pressure():
    """With as few cells per standard deviation as smoothing_stride allows. Random particles on every second or fourth
    cell would be far too kind, so they lie anywhere."""
    w, h, sigma = 256, 192, 9.6
    g = torch.Generator(device=DEVICE).manual_seed(3)
    x = torch.randn((20000, 2), device=DEVICE, generator=g) * 25.0 + torch.tensor([w / 2, h / 2], device=DEVICE)
    x = x[((x > 0.0) & (x < torch.tensor([w, h], device=DEVICE))).all(1)]
    rho = torch.zeros((h, w), device=DEVICE)
    K.TorchBackend().deposit(x, torch.ones(len(x), device=DEVICE), len(x), rho, 1.0, w)
    accelerations = []
    for stride in (1, 2, 4):
        gas = K.Gas(gaussian_smooth(rho, gaussian_weights(sigma, DEVICE, stride), stride), stride, 1.0, 5.0 / 3.0, 0.05, 2.0)
        assert float(gas.density.sum()) * stride ** 2 == pytest.approx(len(x), rel=1e-2)
        grid = GridSpec(w // stride, h // stride, float(stride))
        corners = pm_solver.cic_corners(x, grid.cell_size, grid.width, grid.height)
        accelerations.append(torch.stack(sample_pressure(gas, corners)))
    full = accelerations[0]
    for coarse in accelerations[1:]:
        assert float((coarse - full).norm() / full.norm()) < 0.03
