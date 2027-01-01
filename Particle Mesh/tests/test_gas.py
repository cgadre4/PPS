"""The gas: its sound speed in units of the scene's own, and the smoothing length and speed limit that keep it stable."""
import math

import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.grid_ops import gaussian_smooth, gaussian_weights, sample_pressure, smoothing_stride
from particle_mesh.physics import gas_law, pm_solver
from particle_mesh.physics.orbits import turn_with
from particle_mesh.physics.registry import CALM_COUNT
from particle_mesh.physics.scene_table import SceneChoice, fill_scene, load_scene
from support import CS, DEVICE, GRID, TEST_SETTINGS, WORLD_H, WORLD_W, add_all, add_disk

DT = 1.0 / 120.0


def _gas_after_a_step(make_engine, n, model="isothermal", dt=DT, speed=0.5, **values):
    eng = make_engine(n)
    eng.set_pressure_model(model)
    eng.sound_speed = speed
    for name, value in values.items():
        setattr(eng, name, value)
    eng.step(dt)
    return eng, eng.solver.gas


def _median_radius(eng):
    p = eng.pos[:eng.num_active]
    return float((p - p.mean(0)).norm(dim=1).median())


def test_gas_holds_the_scene_up(make_engine):
    """100k particles for half a second: with gas they have fallen together less, and nothing has been thrown out."""
    radius = {}
    for model in ("none", "isothermal", "polytropic"):
        eng = make_engine(100000)
        eng.set_pressure_model(model)
        eng.sound_speed = 0.5
        for _ in range(60):
            eng.step(DT)
        eng.settle()
        assert eng.num_active == 100000
        radius[model] = _median_radius(eng)
    assert min(radius["isothermal"], radius["polytropic"]) > 1.002 * radius["none"]


# ---- at its default sound speed the gas holds together what is there, and can be seen to act

MODELS = pytest.mark.parametrize("model", ["isothermal", "polytropic"])


def _radii(eng, seconds, every=0.25):
    """The median radius now and every so many seconds."""
    def radius():
        p = eng.pos[:eng.num_active]
        return float((p - p.median(0).values).norm(dim=1).median())
    radii = [radius()]
    for _ in range(round(seconds / every)):
        for _ in range(round(every / DT)):
            eng.step(DT)
        radii.append(radius())
    return radii


@MODELS
@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_a_painted_disk_keeps_its_size(make_engine, model, backend):
    """Its orbit speeds carry what the pressure does not: within 15 % for three seconds, or one with torch, which is slow."""
    eng = make_engine(0, kernel_backend=backend)
    eng.set_pressure_model(model)
    assert eng.sound_speed == TEST_SETTINGS.params["sound_speed"].default == 0.25
    add_disk(eng, WORLD_W / 2, WORLD_H / 2, 400.0, count=500_000 if backend == "auto" else 50_000, vel_mult=1.0)
    radii = _radii(eng, 3.0 if backend == "auto" else 1.0)
    assert max(abs(r / radii[0] - 1.0) for r in radii) < 0.15


@MODELS
def test_the_start_scene_keeps_its_gas(make_engine, model):
    eng = make_engine(0)
    fill_scene(eng, SceneChoice("two_disks", 1_000_000))
    eng.set_pressure_model(model)
    for _ in range(720):
        eng.step(DT)
    eng.settle()
    assert eng.live_count >= 0.99 * 1_000_000


def test_the_gas_is_seen_in_the_even_sheet(make_engine):
    """After one and a half seconds of falling together it is at least 5 % larger than without: 5.0 % and 5.9 % when this
    was written, and the same every time."""
    radius = {}
    for model in ("none", "isothermal", "polytropic"):
        eng = make_engine(0)
        fill_scene(eng, SceneChoice("rectangle", 1_000_000))
        eng.set_pressure_model(model)
        radius[model] = _radii(eng, 1.5, 1.5)[-1]
    assert min(radius["isothermal"], radius["polytropic"]) >= 1.05 * radius["none"]


def test_the_balanced_cloud_keeps_its_size(make_engine):
    eng = make_engine(0)
    load_scene(eng, SceneChoice("star_cloud", 200_000))
    radii = _radii(eng, 5.0)
    assert max(abs(r / radii[0] - 1.0) for r in radii) < 0.10


@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_a_gas_without_sound_leaves_the_orbits_alone(make_engine, backend):
    speeds = {}
    for name, model, speed in (("none", "none", 0.25), ("still", "isothermal", 0.0), ("gas", "isothermal", 0.25)):
        eng = make_engine(0, kernel_backend=backend)
        eng.set_pressure_model(model)
        eng.sound_speed = speed
        add_disk(eng, WORLD_W / 2, WORLD_H / 2, 300.0, count=30_000, vel_mult=1.0)
        eng.solver.apply_orbits(eng.particles, eng.law, eng.orbits)
        speeds[name] = eng.vel[:30_000].clone()
    assert torch.allclose(speeds["none"], speeds["still"], rtol=1e-4, atol=1e-2)       # the GPU adds in any order
    assert 0.80 < float(speeds["gas"].norm(dim=1).mean() / speeds["none"].norm(dim=1).mean()) < 0.99


def test_both_backends_set_the_same_orbits_in_a_gas(make_engine):
    eng = make_engine(0)
    eng.set_pressure_model("polytropic")
    add_disk(eng, WORLD_W / 2, WORLD_H / 2, 300.0, count=30_000, vel_mult=1.0)
    eng.solver.apply_orbits(eng.particles, eng.law, eng.orbits)
    fused, gas = eng.vel[:30_000].clone(), eng.solver.gas_grid.for_orbits()
    turn_with(eng.particles, lambda where: eng.solver.field_at(eng.particles, where, gas))(
        slice(0, 30_000), (WORLD_W / 2, WORLD_H / 2), 1.0, (0.0, 0.0), 0.0)
    assert float((eng.vel[:30_000] - fused).norm() / fused.norm()) < 1e-3


def test_a_large_scene_has_a_calmer_gas(make_engine):
    """Up to a million particles the setting is relative to sqrt(G N). With 64 times as many, half of that."""
    eng = make_engine(0)
    for count, share in ((1000, 1.0), (CALM_COUNT, 1.0), (64 * CALM_COUNT, 0.5)):
        assert eng.potential.sound(eng.force_params, 0.25, count) == pytest.approx(0.25 * share * math.sqrt(eng.G * count))


def test_the_reference_follows_the_particles(make_engine):
    """The mean density at them: at once in a new scene, then within half a second, however long the steps are."""
    grid, shape = gas_law.GasGrid(GRID, DEVICE, None), (64, 64)
    for steps in (12, 48):
        grid.forget()
        for value, times in ((1.0, 1), (4.0, steps)):
            for _ in range(times):
                reference = grid._follow_reference(torch.full(shape, value, device=DEVICE), 1.0, value * 64 * 64, 0.1 / steps)
            assert value == 4.0 or float(reference) == 1.0
        assert float(reference) == pytest.approx(1.0 + 3.0 * (1.0 - math.exp(-0.2)), rel=1e-3)


# ---- what keeps it stable

def test_the_sound_speed_is_relative_to_the_scene(make_engine):
    """Half of sqrt(G N), squared; with charges half of sqrt(C N)."""
    eng, gas = _gas_after_a_step(make_engine, 20000)
    assert gas.strength == pytest.approx(0.25 * eng.G * 20000)
    assert eng.solver.sound_speed == pytest.approx((math.sqrt(gas.strength),) * 2)
    eng.coulomb = 3.0 * eng.G
    eng.set_potential("coulomb")
    eng.step(DT)
    assert eng.solver.sound_speed[1] == pytest.approx(0.5 * math.sqrt(eng.coulomb * 20000))


@pytest.mark.parametrize("model,room", [("isothermal", 1.0), ("polytropic", 1.5)])
def test_a_fast_gas_is_smoothed_more(make_engine, model, room):
    """At least 1.5 (2.25) times the way of the sound in a step, and never more than a quarter octave above it."""
    for speed in (1.0, 2.0, 5.0):
        eng, gas = _gas_after_a_step(make_engine, 100000, model, speed=speed)
        travel = 1.5 * room * speed * math.sqrt(eng.G * 100000) * DT
        length = eng.solver.gas_grid.smoothing
        assert max(travel, CS) * 0.9999 <= length <= max(travel, CS) * 2 ** 0.25 * 1.0001
        assert gas.strength == pytest.approx((speed * math.sqrt(eng.G * 100000)) ** 2)
        assert gas.cell_size == CS * smoothing_stride(length / CS, GRID.width, GRID.height)


def test_a_gas_that_is_too_fast_for_the_step_is_slowed_down(make_engine):
    eng, gas = _gas_after_a_step(make_engine, 20000, speed=200.0)
    used, wanted = eng.solver.sound_speed
    assert wanted == pytest.approx(200.0 * math.sqrt(eng.G * 20000))
    assert used == pytest.approx(gas_law.MAX_SMOOTHING * CS / (1.5 * DT)) and used < wanted
    assert gas.strength == pytest.approx(used ** 2)
    eng.step(DT / 100)
    assert eng.solver.sound_speed == pytest.approx((wanted, wanted))     # a shorter step allows it


def test_a_polytropic_gas_stays_below_the_same_limit(make_engine):
    """Its own sound speed is sqrt(gamma P / rho), which the cap keeps at the speed the smoothing length allows."""
    for speed in (0.5, 2.0, 200.0):
        eng, gas = _gas_after_a_step(make_engine, 20000, "polytropic", speed=speed)
        fastest = math.sqrt(gas.gamma * gas.cap * gas.strength)
        assert fastest == pytest.approx(eng.solver.gas_grid.smoothing / (1.5 * DT))
        assert float(gas.reference) == pytest.approx(float((gas.density ** 2).sum() / gas.density.sum()), rel=1e-3)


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


# ---- at the walls

def _gas_in_a_box(make_engine, places, speed, model="isothermal", side=1000.0):
    """An engine with a gas whose own gravity counts for nothing, in a box. places: (n, 2), 0 to 1 across the box."""
    eng = make_engine(0)
    eng.set_pressure_model(model)
    eng.walls = True
    eng.set_param("box_size", side)
    corner = torch.tensor([WORLD_W / 2, WORLD_H / 2]) - side / 2
    add_all(eng, corner + places * (side - 0.01))
    eng.box.enclose(eng)
    eng.G, eng.sound_speed = 0.64e-6, 1000.0 * speed           # which is relative to what gravity does
    return eng


@pytest.mark.parametrize("speed, stride", [(0.5, 1), (2.0, 2), (30.0, 4)])
def test_the_density_of_an_even_gas_is_even_up_to_the_walls(make_engine, speed, stride):
    """And to the corners, with every smoothing length. Without the correction half of it is missing there."""
    row = (torch.arange(1000) + 0.5) / 1000
    eng = _gas_in_a_box(make_engine, torch.stack(torch.meshgrid(row, row, indexing="ij"), dim=2).view(-1, 2), speed)
    eng.step(DT)
    gas, (left, bottom, right, top) = eng.solver.gas, eng.particles.bounds
    assert gas.cell_size == stride * CS
    x, y = ((torch.arange(size, device=DEVICE) + 0.5) * gas.cell_size for size in reversed(gas.density.shape))
    inside = gas.density[(y > bottom) & (y < top)][:, (x > left) & (x < right)]
    assert float((inside - 1.0).abs().max()) < 0.05 and len(inside) >= 1000 / gas.cell_size - 1


@MODELS
def test_an_even_gas_in_a_box_stays_even(make_engine, model, monkeypatch):
    """Otherwise it piles up at the walls: it is pressed against them from one side."""
    def at_the_wall():
        """The density within 5 units of a wall, and in the corners, relative to that of all, over a second."""
        places = torch.rand((200_000, 2), generator=torch.Generator().manual_seed(1))
        eng, wall, corner = _gas_in_a_box(make_engine, places, 0.5, model), [], []
        for step in range(300):
            eng.step(DT)
            if step >= 150 and step % 5 == 0:
                x = (eng.pos[:eng.num_active] - torch.tensor(eng.particles.bounds[:2], device=DEVICE)) / 1000.0
                from_wall = torch.minimum(x, 1.0 - x)
                wall.append((from_wall < 0.005).float().mean() / 0.01)
                corner.append((from_wall < 0.03).all(1).float().mean() / 0.06 ** 2)
        assert eng.live_count == 200_000
        return float(torch.stack(wall).mean()), float(torch.stack(corner).mean())
    assert at_the_wall() == pytest.approx((1.0, 1.0), abs=0.05)
    monkeypatch.setattr(gas_law, "within", lambda count, cell, low, high, smoothing, device: torch.ones(count, device=device))
    wall, corner = at_the_wall()
    assert wall > 1.3 and corner > 1.08
