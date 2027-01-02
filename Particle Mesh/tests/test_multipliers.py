"""The cell size multipliers at run time: another physics mesh under the same particles."""
import dataclasses
import gc
import math

import pytest
import torch

from particle_mesh.physics import solver as SO
from particle_mesh.render.arrows import ForceArrows
from particle_mesh.view_state import ViewWindow
from support import DEVICE, FIELD_FORCES, GRID, TEST_SETTINGS, VIEW, WORLD_H, WORLD_W, add_disk, dense_disk, machine_settings

MULTIPLIERS = GRID.multipliers()
BACKENDS = pytest.mark.parametrize("backend", ["auto", "torch"])
needs_gpu_memory = pytest.mark.skipif(DEVICE.type == "cpu", reason="counts GPU memory")
MB = 2 ** 20


@pytest.fixture(autouse=True)
def no_leftovers():
    """Engines of failed tests hang in their tracebacks. Let them not go while a test here counts memory."""
    gc.collect()


def _allocated():
    accelerator = getattr(torch, DEVICE.type)
    accelerator.synchronize()
    return accelerator.memory_allocated()


def _state(eng):
    n = eng.num_active
    return eng.pos[:n].clone(), eng.vel[:n].clone(), eng.masses[:n].clone(), n, eng.live_count, int(eng.particles.escaped)


def _same_state(eng, before):
    return all(torch.equal(a, b) if torch.is_tensor(a) else a == b for a, b in zip(_state(eng), before, strict=True))


def test_it_starts_with_the_configured_multiplier(make_engine):
    assert MULTIPLIERS == (1, 2, 4, 8)
    eng = make_engine(100, physics_multiplier=4)
    assert eng.physics_multiplier == 4 and eng.grid == GRID.coarsened(4) and eng.base_grid == GRID
    assert eng.solver.density_grid.shape == (GRID.height // 4, GRID.width // 4)
    eng.set_physics_multiplier(1)
    assert eng.grid == GRID


@BACKENDS
def test_everything_has_the_size_of_the_new_mesh(make_engine, backend):
    eng = make_engine(5000, kernel_backend=backend)
    world = eng.universe_w, eng.universe_h, eng.particles.size
    for version, m in enumerate((2, 4, 8, 1), start=1):
        eng.set_physics_multiplier(m)
        w, h = GRID.width // m, GRID.height // m
        solver, particles = eng.solver, eng.particles
        assert (eng.physics_multiplier, eng.grid_version) == (m, version)
        assert eng.grid == GRID.coarsened(m) == solver.grid == particles.grid
        assert (eng.universe_w, eng.universe_h, particles.size) == world
        assert solver.density_grid.shape == (h, w) and solver.phi_pad.shape == (h, 2 * max(w, h))
        assert eng.solver.pot_manager.isolated_size == GRID.isolated_size // m == eng.grid.isolated_size
        assert particles.tiles_x * particles.tile == w and particles.tiles_x * particles.tiles_y <= 1 << 16
        eng.step(1e-3)
        if eng.kernels.fused:                               # the density the step leaves behind
            assert float(solver.density_grid.double().sum()) == pytest.approx(eng.num_active, rel=1e-5)
        else:
            assert {tuple(b.shape[-2:]) for b in eng.kernels._buffers._tensors.values()} == {(h + 2, w + 2)}


@BACKENDS
def test_the_particles_do_not_notice(make_engine, backend):
    eng = make_engine(20000, kernel_backend=backend)
    eng.set_potential("coulomb")
    eng.vel[:200] = 1e5                                     # they leave the mesh: parked, where the backend does that
    for _ in range(10):
        eng.step(1e-2)
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()                        # so that the host has seen them leave, however busy it is
    eng.editor.remove_particles(WORLD_W / 2, WORLD_H / 2, 100.0)
    before = _state(eng)
    assert before[3] > before[4] or not eng.kernels.fused
    for m in (2, 8, 4, 1):
        eng.set_physics_multiplier(m)
        assert _same_state(eng, before)
    eng.settle()
    assert eng.num_active == before[4] - (before[5] - (before[3] - before[4]))


@BACKENDS
def test_a_switch_does_not_forget_the_orbit_speeds(make_engine, backend):
    eng = make_engine(0, kernel_backend=backend)
    add_disk(eng, WORLD_W / 2, WORLD_H / 2, 400.0, count=20000, vel_mult=1.0)
    assert not eng.vel[:20000].any()
    eng.set_physics_multiplier(2)
    assert not eng.orbits.disks
    d = eng.pos[:20000] - torch.tensor([WORLD_W / 2, WORLD_H / 2], device=DEVICE)
    r, speed = d.norm(dim=1), eng.vel[:20000].norm(dim=1)
    outer = r > 200.0
    inside = (r[outer, None] >= r[None]).sum(1)             # |a| = G M(<r) / r, so v^2 = G M(<r)
    assert torch.allclose(speed[outer], (eng.G * inside).sqrt(), rtol=0.1)
    assert float((d * eng.vel[:20000]).sum(1).abs().max()) < 1e-2 * float((r * speed).max())


@BACKENDS
@pytest.mark.parametrize("potential", [key for key in FIELD_FORCES if key != "lennard_jones"])
def test_the_force_of_a_pair_on_every_mesh(make_engine, backend, potential):
    """Against N-body, 20 cells apart."""
    def attraction(eng, sep):
        x0, y = WORLD_W / 2 + GRID.cell_size / 2 - sep / 2, WORLD_H / 2 + GRID.cell_size / 2
        eng.pos[:2] = torch.tensor([[x0, y], [x0 + sep, y]])
        eng.vel[:2] = 0.0
        eng.masses[:2] = torch.tensor((1, -1 if potential == "coulomb" else 1), dtype=torch.int8)
        eng.friction = 0.0
        eng.step(1e-3)
        return float(eng.vel[0, 0]) / 1e-3
    pm, nbody = make_engine(2, kernel_backend=backend), make_engine(2, "nbody")
    for eng in (pm, nbody):
        eng.G = eng.coulomb = 2.0
        eng.set_potential(potential)
    for m in (1, 2, 4, 8, 1):
        pm.set_physics_multiplier(m)
        sep = 20 * pm.grid.cell_size
        expected = attraction(nbody, sep)
        assert expected > 0.0 and attraction(pm, sep) == pytest.approx(expected, rel=0.05), m


def test_the_arrows_sample_the_new_mesh(make_engine):
    eng = make_engine(20000)
    window = ViewWindow(0.0, 0.0, VIEW.width / WORLD_W, VIEW.width, VIEW.height)
    arrows = ForceArrows(VIEW, TEST_SETTINGS)
    eng.step(1e-3)
    arrows.vertices(eng, window)
    for m in (4, 1, 2):
        eng.set_physics_multiplier(m)
        eng.step(1e-3)
        others = ForceArrows(VIEW, TEST_SETTINGS)
        others.range = arrows.range
        assert torch.equal(*(some.vertices(eng, window, automatic=False) for some in (arrows, others)))


@BACKENDS
@pytest.mark.parametrize("potential", ["gravity", "coulomb", "lennard_jones"])
def test_steps_go_on_whatever_is_switched_on(make_engine, backend, potential):
    """Gas pressure and a field that is reused by several steps, whose grids must not outlive the mesh."""
    eng = make_engine(20000, kernel_backend=backend, field_interval=4, sort_interval=3)
    eng.set_potential(potential)
    eng.set_pressure_model("isothermal")
    for m in (1, 2, 8, 4, 1):
        eng.set_physics_multiplier(m)
        for _ in range(3):                                  # not a multiple of field_interval
            eng.step(1e-3)
        gas, grid = eng.solver.gas, eng.grid
        assert gas.density.shape == (grid.world_h / gas.cell_size, grid.world_w / gas.cell_size)
        assert gas.cell_size in {m * grid.cell_size for m in (1, 2, 4)}
        eng.settle()
        assert eng.num_active == 20000 and bool(torch.isfinite(eng.vel[:20000]).all())
    vel = eng.vel[:20000].clone()
    eng.step(1e-3)
    assert not torch.equal(vel, eng.vel[:20000])


def test_the_crowding_is_kept(make_engine):
    eng = make_engine(0)
    eng.set_potential("lennard_jones")
    dense_disk(eng, WORLD_W / 2, WORLD_H / 2, 200.0, 100000)
    eng.step(1e-6)
    held = float(eng.crowding._held)
    eng.set_physics_multiplier(2)
    eng.pos[:100000] = torch.rand((100000, 2), device=DEVICE) * WORLD_W         # spread out
    eng.step(1e-6)
    assert float(eng.crowding._held) == held > 10.0


@BACKENDS
def test_a_visit_to_a_coarse_mesh_does_not_weaken_lennard_jones(make_engine, backend):
    """A tile is at least one cell, so with a small sigma the tiles of a coarse mesh are far larger and fuller."""
    eng = make_engine(200000, kernel_backend=backend)
    eng.sigma = 6.0
    eng.set_potential("lennard_jones")

    def step():
        eng.step(1e-6)
        return float(eng.crowding._held), torch.stack(eng.solver.field_at(eng.particles, slice(0, eng.num_active)))
    held, force = step()
    eng.set_physics_multiplier(8)
    assert step()[0] > 10.0 * held
    eng.set_physics_multiplier(1)
    held_again, force_again = step()
    assert held_again == pytest.approx(held, rel=0.01)
    assert float((force_again - force).norm()) <= 0.01 * float(force.norm())


# ---------------------------------------------------------------------- memory

@needs_gpu_memory
@BACKENDS
def test_twenty_switches_leave_no_memory_behind(make_engine, backend):
    eng = make_engine(20000, kernel_backend=backend, sort_interval=1)
    eng.set_pressure_model("isothermal")

    def round_trip():
        for m in (2, 4, 8, 1):
            eng.set_physics_multiplier(m)
            eng.step(1e-3)
    round_trip()
    after_one = _allocated()
    for _ in range(4):
        round_trip()
    assert abs(_allocated() - after_one) <= MB


@pytest.mark.machine
@needs_gpu_memory
def test_the_old_mesh_goes_before_the_new_one_comes(make_machine_engine, monkeypatch):
    accelerator = getattr(torch, DEVICE.type)

    def peak_above_particles(call):
        accelerator.reset_peak_memory_stats()
        call()
        accelerator.synchronize()
        return accelerator.max_memory_allocated() - arrays
    before = _allocated()
    eng = make_machine_engine(20000, sort_interval=1)
    eng.step(1e-3)                                          # allocates the spare arrays
    arrays = 2 * sum(t.nbytes for t in (eng.pos, eng.vel, eng.masses)) + before
    # The solver and its kernel at multiplier 1, made anew: precompute_kernel() would keep the one that is there
    start = peak_above_particles(lambda: eng.solver.update_kernel(eng.law.potential, eng.law.params))
    eng.step(1e-3)

    between = []
    make = SO.PotentialsManager
    monkeypatch.setattr(SO, "PotentialsManager", lambda *a: (between.append(_allocated() - arrays), make(*a))[1])
    eng.set_physics_multiplier(2)
    eng.step(1e-3)
    assert peak_above_particles(lambda: eng.set_physics_multiplier(1)) <= 1.05 * start
    assert len(between) == 2 and all(rest <= 50 * MB for rest in between), between


@needs_gpu_memory
@BACKENDS
def test_running_out_of_memory_brings_the_old_mesh_back(make_engine, monkeypatch, backend):
    eng = make_engine(20000, kernel_backend=backend, sort_interval=1)
    eng.step(1e-3)
    before, memory = _state(eng), _allocated()
    make, released, restored = SO.make_convolution, [], []

    def fails_when_coarse(grid, device, choice):
        if grid == GRID:
            restored.append(_allocated())
            return make(grid, device, choice)
        released.append(_allocated())
        hog = torch.zeros(300 * MB, dtype=torch.int8, device=device)
        raise torch.OutOfMemoryError(f"no room for {hog.shape}")
    monkeypatch.setattr(SO, "make_convolution", fails_when_coarse)
    assert eng.set_physics_multiplier(2) == (2, 1, "No 1024 x 1024 mesh: not enough memory", None)
    assert restored[0] <= released[0] + MB < memory         # nothing half-made is left when the old mesh comes back
    assert eng.physics_multiplier == 1 and eng.grid == GRID == eng.particles.grid == eng.solver.grid
    assert _same_state(eng, before)
    eng.step(1e-3)                                          # which allocates the last buffers, as before
    assert abs(_allocated() - memory) <= MB
    assert eng.num_active == before[3] and not torch.equal(eng.pos[:before[3]], before[0])
    monkeypatch.undo()
    eng.set_physics_multiplier(2)
    assert eng.physics_multiplier == 2


def test_an_fft_kernel_that_cannot_run_keeps_the_mesh(make_engine, monkeypatch):
    """Whatever keeps a mesh from being made: FFT_KERNEL "taichi" insists on one that exists for the finest mesh only."""
    eng = make_engine(1000)
    monkeypatch.setattr(eng, "settings", dataclasses.replace(eng.settings, fft_kernel="taichi"))
    make = SO.make_convolution
    monkeypatch.setattr(SO, "make_convolution",
                        lambda grid, device, choice: make(grid, device, "auto" if grid == GRID else choice))
    outcome = eng.set_physics_multiplier(2)
    assert outcome.done == 1 and "FFT_KERNEL" in outcome.reason
    eng.step(1e-3)
    assert eng.grid == GRID and eng.num_active == 1000


# ---------------------------------------------------------------------- where there is nothing to do

def test_nbody_has_no_mesh_to_rebuild(make_engine):
    eng = make_engine(300, "nbody")
    before = _state(eng)
    eng.set_physics_multiplier(4)
    assert eng.physics_multiplier == 4 and not eng.solver.has_field and _same_state(eng, before)
    assert (eng.universe_w, eng.universe_h) == (WORLD_W, WORLD_H)
    add_disk(eng, WORLD_W / 2, WORLD_H / 2, 100.0, count=200, vel_mult=1.0)
    eng.step(1e-3)
    assert eng.num_active == 500


@pytest.mark.parametrize("multiplier", [3, 0, -1, 16, None])
def test_only_offered_multipliers_are_accepted(make_engine, multiplier):
    eng = make_engine(10)
    solver = eng.solver
    with pytest.raises(ValueError):
        eng.set_physics_multiplier(multiplier)
    eng.set_physics_multiplier(1)                           # the current one: nothing happens
    assert eng.solver is solver and eng.grid_version == 0


@pytest.mark.machine
def test_this_machines_mesh_on_every_level(make_machine_engine):
    """Each level has the convolution that is fastest there, and all of them give the same field a few cells away."""
    eng = make_machine_engine(2)
    finest = eng.solver.convolution.name
    accelerations = []
    for m in (*machine_settings().base_grid.multipliers(), 1):
        eng.set_physics_multiplier(m)
        assert eng.solver.convolution.name == (finest if m == 1 else "torch")
        eng.pos[:2] = torch.tensor([[2000.0, 4000.0], [6000.0, 4000.0]])
        eng.vel[:2] = 0.0
        eng.step(1e-3)
        accelerations.append(float(eng.vel[0, 0]))
    assert accelerations == pytest.approx([accelerations[0]] * len(accelerations), rel=0.01)
    assert math.isfinite(accelerations[0]) and accelerations[0] > 0.0
