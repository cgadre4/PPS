"""Step-path behaviour from the performance work (AUDIT §8: F02, F03, F04, F27, F32)."""
import math

import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.kernels.grid_ops import neg_gradient
from particle_mesh.physics import particles, sorting
from particle_mesh.physics.sorting import PARKED_CLEANUP_INTERVAL
from particle_mesh.runtime import device
from support import CS, DEVICE, WORLD_H, WORLD_W, SlowEvent, add_all, add_disk, dense_disk, let_it_arrive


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
    b.deposit(pos, mass, 5000, dens, 2.0, 64)
    first = dens.clone()
    b.deposit(pos, mass, 5000, dens, 2.0, 64)
    assert torch.allclose(dens, first) and abs(float(dens.sum()) - 5000) < 1e-2


def test_field_interval_skips_solves(make_engine, monkeypatch):
    """F32: with FIELD_INTERVAL 2 the field is rebuilt every other step (and immediately after a spawn)."""
    eng = make_engine(20000)
    eng.solver.field_interval = 2
    eng.precompute_kernel()
    calls = []
    real = eng.solver.solve_field
    monkeypatch.setattr(eng.solver, "solve_field", lambda *a, **k: (calls.append(1), real(*a, **k))[1])
    for _ in range(6):
        eng.step(1e-3)
    assert len(calls) == 3              # steps 0 (dirty and due), 2 and 4; steps 1, 3, 5 reuse the field
    add_disk(eng, WORLD_W / 2, WORLD_H / 2, 50.0, count=1000, vel_mult=1.0)
    before = len(calls)
    eng.step(1e-3)                      # step 6 is due anyway; spawn also forces a rebuild
    eng.step(1e-3)                      # step 7: skipped
    assert len(calls) == before + 1


def test_spawn_then_erase_flushes_orbit_speeds(make_engine):
    """F04: if particles are erased before the next step, pending orbit speeds are applied first."""
    eng = make_engine(0)
    eng.precompute_kernel()
    cx, cy = WORLD_W / 2, WORLD_H / 2
    add_disk(eng, cx, cy, 200.0, count=5000, vel_mult=1.0)
    assert eng.orbits.disks
    eng.editor.remove_particles(10.0, 10.0, 5.0)               # erase far away (nothing there)
    assert not eng.orbits.disks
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
    s = eng.solver
    assert s.strength == 0.5
    assert torch.allclose(s.phi, s.phi_scaled * (2.0 * CS * eng.G))
    fx, fy = torch.empty_like(s.phi), torch.empty_like(s.phi)
    neg_gradient(s.phi, fx, fy, CS)
    # At cell centres sample_forces reads one grid value: every 7th cell, edges included
    j, i = torch.meshgrid(torch.arange(0, s.grid.height, 7, device=eng.device),
                          torch.arange(0, s.grid.width, 7, device=eng.device), indexing='ij')
    ax, ay = s.sample_forces(s.corners((torch.stack((i, j), -1).view(-1, 2) + 0.5) * CS))
    scale = float(fx.abs().max())
    assert (fx[j, i].flatten() - ax).abs().max().item() <= 1e-5 * scale + 1e-12
    assert (fy[j, i].flatten() - ay).abs().max().item() <= 1e-5 * scale + 1e-12


def _pair_velocity(eng, centre, **params):
    """x-velocity given to particle 0 by one step next to particle 1, a quarter mesh to the right, after setting
    params. That far, so that float32 rounding in the harmonic potential (~r^2) is well below the force."""
    x, y = centre
    for name, value in params.items():
        setattr(eng, name, value)
    eng.pos[:2] = torch.tensor([[x, y], [x + WORLD_W / 4, y]])
    eng.vel[:2] = 0.0
    eng.step(1e-3)
    return eng.vel[0, 0].item()


@pytest.mark.parametrize("potential,name", [("gravity", "G"), ("coulomb", "coulomb"), ("harmonic", "spring_k")])
@pytest.mark.parametrize("field_interval", [1, 2])
def test_strength_acts_on_the_next_step_without_a_rebuild(make_engine, centre, potential, name, field_interval):
    """G, the Coulomb constant and spring_k scale the gathered force: no kernel rebuild, no delay, and they act
    even on a step that reuses the field (FIELD_INTERVAL 2)."""
    eng = make_engine(2)
    eng.friction = 0.0
    eng.solver.field_interval = field_interval
    eng.set_potential(potential)
    eng.masses[:2] = 1
    v1 = _pair_velocity(eng, centre, **{name: 1.0})
    version = eng.solver.kernel_version
    v2 = _pair_velocity(eng, centre, **{name: 2.5})
    assert eng.solver.kernel_version == version
    assert v1 != 0.0 and v2 == pytest.approx(2.5 * v1, rel=1e-5)


def test_pressure_settings_act_on_steps_that_reuse_the_field(make_engine, centre):
    """FIELD_INTERVAL 2: like G, the gas's sound speed does not wait for the next solve, and neither does turning it
    off."""
    eng = make_engine(2)
    eng.friction = 0.0
    eng.G = 1e-6
    eng.solver.field_interval = 1000
    eng.set_pressure_model('isothermal')
    eng.precompute_kernel()
    x, y = centre
    cs = CS

    def kick():
        eng.pos[:2] = torch.tensor([[x, y], [x + 2 * cs, y]])
        eng.vel[:2] = 0.0
        eng.step(1e-6)
        return eng.vel[0, 0].item()
    eng.sound_speed = 2000.0
    v1 = kick()
    eng.sound_speed *= math.sqrt(2.5)
    assert v1 < 0.0 and kick() == pytest.approx(2.5 * v1, rel=1e-3)     # pushed away from its neighbour
    eng.set_pressure_model('none')
    assert abs(kick()) < 1e-3 * abs(v1) and eng.solver.gas is None


def test_harmonic_mean_field_scale_follows_n(make_engine, centre):
    """The harmonic 1/N is part of the strength: it follows the particle count without a kernel rebuild."""
    eng = make_engine(2)
    eng.friction = 0.0
    eng.set_potential('harmonic')
    v2 = _pair_velocity(eng, centre)
    version = eng.solver.kernel_version
    # Two more particles on top of particle 0: the pull on it is unchanged, but shared among 4 instead of 2
    eng.num_active = 4
    eng.pos[2:4] = torch.tensor(centre)
    eng.vel[2:4] = 0.0
    eng.masses[2:4] = 1
    v4 = _pair_velocity(eng, centre)
    assert eng.solver.kernel_version == version
    assert eng.solver.strength == pytest.approx(eng.spring_k / 4)
    assert v4 == pytest.approx(0.5 * v2, rel=1e-2)


# ---------------------------------------------------------------- the density left behind by the fused particle pass

def _count_deposits(eng, monkeypatch):
    """Counts deposits into the solver's own density grid."""
    calls, real = [], eng.kernels.deposit
    monkeypatch.setattr(eng.kernels, "deposit", lambda *a: (calls.append(1), real(*a))[1])
    return calls


def _fresh_density(eng):
    n, s = eng.num_active, eng.solver
    out = torch.zeros_like(s.density_grid).contiguous()
    K.make_backend(eng.device, eng.kernels.name).deposit(eng.pos, eng.masses, n, out, s.grid.cell_size, s.grid.width)
    return out


def test_plain_steps_need_no_deposit(make_engine, monkeypatch):
    """Fused kernels leave the density of the moved particles behind. Sorting does not invalidate it."""
    eng = make_engine(20000)
    eng.sorting.interval = 3
    eng.precompute_kernel()
    calls = _count_deposits(eng, monkeypatch)
    for _ in range(8):
        eng.step(1e-3)
    assert len(calls) == (1 if eng.kernels.fused else 8)
    if eng.kernels.fused:
        assert eng.solver.density_is_current(eng.particles)
        assert (eng.solver.density_grid - _fresh_density(eng)).abs().max() < 1e-4


CX, CY = WORLD_W / 2, WORLD_H / 2


def _set_first_half(eng):
    eng.pos[:eng.num_active // 2, 0] = CX + 500.0


# Everything that can change the particles between two steps
CHANGES = {
    "write positions": _set_first_half,
    "write through a view": lambda e: e.pos[:e.num_active][:, 1].mul_(0.9),
    "write one row": lambda e: e.pos.__setitem__(0, torch.tensor([CX - 700.0, CY])),
    "write masses": lambda e: e.masses[:e.num_active:2].mul_(-1),
    "spawn": lambda e: add_disk(e, CX, CY, 200.0, count=3000, vel_mult=0.0),
    "spawn with orbit speeds": lambda e: add_disk(e, CX, CY, 200.0, count=3000, vel_mult=1.0),
    "spawn, then erase": lambda e: (add_disk(e, CX, CY, 200.0, count=3000, vel_mult=1.0),
                                    e.editor.remove_particles(CX, CY, 100.0)),
    "erase": lambda e: e.editor.remove_particles(CX, CY, 300.0),
    "erase and refill to the same count": lambda e: (
        e.editor.remove_particles(CX, CY, 300.0), e.settle(),
        add_all(e, torch.rand(20000 - e.num_active, 2) * 50 + 1000)),
    "load an image": lambda e: add_all(e, torch.rand(500, 2) * 100 + 900),
    "shrink": lambda e: (e.settle(), setattr(e, "num_active", 5000)),
    "random charges": lambda e: e.set_potential("coulomb"),
    "sort": lambda e: e.particles.sort(),
    "settle": lambda e: e.settle(),
    "write the density": lambda e: e.solver.density_grid.mul_(3.0),
    "nothing": lambda e: None,
}


@pytest.mark.parametrize("change", CHANGES)
def test_the_field_never_uses_a_stale_density(make_engine, change, monkeypatch):
    """After a step the solver holds the density of the moved particles. Whatever changes the particles before the next
    step has to be in that step's field: the density it solves for is a fresh deposit of what is there."""
    eng = make_engine(20000)
    eng.precompute_kernel()
    escaper = torch.tensor([[1.0, CY]])
    eng.pos[7], eng.vel[7] = escaper, torch.tensor([-2000.0, 0.0])      # one parked particle in the arrays
    for _ in range(2):
        eng.step(1e-2)
    CHANGES[change](eng)

    solved, real = [], eng.solver.convolution.solve
    monkeypatch.setattr(eng.solver.convolution, "solve", lambda rho: (solved.append(rho.clone()), real(rho))[1])
    expected = _fresh_density(eng)
    eng.step(1e-3)
    assert (solved[-1][:, :eng.grid.width] - expected).abs().max() < 1e-4
    assert not solved[-1][:, eng.grid.width:].any()


def test_written_positions_change_the_next_force(make_engine, centre):
    """The stale-density guard, seen from the physics: move the attractor, and the pull follows at once."""
    eng = make_engine(2)
    eng.friction = 0.0
    eng.precompute_kernel()
    x, y = centre
    eng.pos[:2] = torch.tensor([[x, y], [x + 400.0, y]])
    eng.vel[:2] = 0.0
    eng.step(1e-4)
    assert eng.vel[0, 0].item() > 0
    eng.pos[:2] = torch.tensor([[x, y], [x - 400.0, y]])
    eng.vel[:2] = 0.0
    eng.step(1e-4)
    assert eng.vel[0, 0].item() < 0


def test_sort_is_due_not_scheduled(make_engine, monkeypatch):
    """A sort that comes due while spawned disks wait for their orbit speeds happens right after the step that sets them:
    painting without a pause must not put it off, and the sort must not invalidate the density."""
    eng = make_engine(1000)
    eng.sorting.interval = 4
    eng.precompute_kernel()
    sorts, real = [], eng.particles.begin_sort
    monkeypatch.setattr(eng.particles, "begin_sort", lambda: (sorts.append(eng.step_count), real())[1])
    for i in range(12):
        if i >= 3:
            add_disk(eng, CX, CY, 50.0, count=100, vel_mult=1.0)
        eng.step(1e-3)
        let_it_arrive()
        assert eng.solver.density_is_current(eng.particles) == eng.kernels.fused
    assert sorts == [4, 8]                  # the start scene is in order


@pytest.mark.parametrize("potential", ["gravity", "coulomb"])
def test_added_particles_are_added_to_the_density(make_engine, monkeypatch, potential):
    """Fused: the deposit of all the others does not have to be repeated for a few new ones, some of them off the mesh."""
    eng = make_engine(5000)
    if not eng.kernels.fused:
        pytest.skip("needs the fused kernels")
    eng.set_potential(potential)
    eng.step(1e-3)
    deposits, real = [], eng.kernels.deposit
    monkeypatch.setattr(eng.kernels, "deposit", lambda *a: deposits.append(1) or real(*a))
    for x in (CX, 10.0):
        add_disk(eng, x, CY, 100.0, count=1000, charge="-")
        assert eng.solver.density_is_current(eng.particles)
        assert (eng.solver.density_grid - _fresh_density(eng)).abs().max() < 1e-3
    del deposits[:]
    eng.step(1e-3)
    assert not deposits
    eng.masses[:10] = 1                 # anything else that writes to them still counts
    eng.step(1e-3)
    assert deposits


@pytest.mark.parametrize("potential", ["gravity", "coulomb"])
@pytest.mark.parametrize("x,radius", [(CX, 300.0), (CX + 1.3, 3.0), (60.0, 200.0), (WORLD_W - 5.0, 40.0)])
def test_erased_particles_are_taken_out_of_the_density(make_engine, monkeypatch, potential, x, radius):
    """Fused: the deposit of all the others does not have to be repeated, also in the middle of a dense scene and at the edge
    of the mesh. Where only erased particles were there is nothing left, and nowhere less than nothing: the gas takes a
    power of the density, and Lennard-Jones takes what is left over for particles."""
    eng = make_engine(5000)
    if not eng.kernels.fused:
        pytest.skip("needs the fused kernels")
    eng.set_potential(potential)
    for _ in range(3):
        dense_disk(eng, x, CY, 1.3 * radius, 30000)
    eng.masses[:eng.num_active:3] = 1
    eng.step(1e-5)
    deposits, real = [], eng.kernels.deposit
    monkeypatch.setattr(eng.kernels, "deposit", lambda *a: deposits.append(1) or real(*a))
    before, peak = eng.solver.density_grid.abs().sum(), float(eng.solver.density_grid.abs().max())
    eng.editor.remove_particles(x, CY, radius)
    density, expected = eng.solver.density_grid.clone(), _fresh_density(eng)
    assert eng.solver.density_is_current(eng.particles) and float(density.abs().sum()) < float(before) - 1000
    assert float((density - expected).abs().max()) < 2e-5 * peak            # either is a sum of up to 28,000 floats
    dx, dy = ((torch.arange(n, device=DEVICE) + 0.5) * eng.grid.cell_size - at
              for n, at in ((eng.grid.width, x), (eng.grid.height, CY)))
    inside = torch.hypot(dx, dy[:, None]) <= radius - 1.5 * eng.grid.cell_size
    assert not density[inside].any()
    if potential == "gravity":
        assert float(density.min()) == 0.0
    eng.step(1e-5)
    assert not deposits


@pytest.mark.skipif(DEVICE.type != "cuda", reason="only here a sort has an event to poll")
def test_a_sort_is_spread_over_steps(make_engine, monkeypatch):
    """It begins when it is due and ends in the first step that finds the GPU done, here the third one after that."""
    eng = make_engine(5000)
    if not eng.kernels.fused:
        pytest.skip("needs the fused kernels")
    monkeypatch.setattr(particles, "record_event", lambda device: (torch.cuda.synchronize(), SlowEvent(2))[1])
    eng.sorting.interval = 6
    eng.precompute_kernel()
    eng.pos[:9, 0], eng.vel[:9, 0] = 0.5, torch.arange(9, device=DEVICE) * -60.0        # they leave one after the other
    sorting = []
    for i in range(16):
        if i in (7, 14):            # held up by orbit speeds, a step looks at the sort at its end
            add_disk(eng, CX, CY, 50.0, count=100, vel_mult=1.0)
        eng.step(1e-3)
        sorting.append(eng.particles.sorting)
        assert eng.solver.density_is_current(eng.particles)
        assert (eng.solver.density_grid - _fresh_density(eng)).abs().max() < 1e-3
        alive = int((eng.pos[:eng.num_active, 0] > 0).sum())
        assert alive == eng.num_active - int(eng.particles.escaped)
    assert [i for i, under_way in enumerate(sorting) if under_way] == [6, 7, 8, 12, 13, 14]
    eng.settle()
    assert eng.live_count == eng.num_active == alive == 5200 - 8


def test_nobody_reads_the_unused_half_of_the_potential(make_engine, monkeypatch):
    """A convolution need not write the columns beyond the mesh."""
    eng = make_engine(2000)
    eng.precompute_kernel()
    solve, w = eng.solver.convolution.solve, eng.grid.width

    def solve_only_the_mesh(row_pad):
        phi = solve(row_pad)
        phi[:, w:] = math.nan
        return phi
    monkeypatch.setattr(eng.solver.convolution, "solve", solve_only_the_mesh)
    eng.set_pressure_model("isothermal")
    n = eng.num_active
    eng.pos[n - 3:n, 0] = WORLD_W - 0.01
    eng.pos[n - 3:n, 1] = torch.tensor([CY, WORLD_H - 0.01, 0.01], device=DEVICE)
    for _ in range(3):
        add_disk(eng, WORLD_W - 60.0, CY, 50.0, count=100, vel_mult=1.0)
        eng.step(1e-4)
    assert torch.isfinite(eng.pos[:eng.num_active]).all() and torch.isfinite(eng.vel[:eng.num_active]).all()


def test_many_particles_that_are_a_gas_are_sorted_more_often(make_engine, monkeypatch):
    monkeypatch.setattr(sorting, "SORT_GAS_FROM", 1000)
    eng = make_engine(1000)
    eng.sorting = sorting.SortSchedule(6, 3)
    begun, begin = [], eng.particles.begin_sort
    monkeypatch.setattr(eng.particles, "begin_sort", lambda: (begun.append(eng.step_count), begin()))
    for model in ("none", "polytropic", "isothermal"):
        eng.set_pressure_model(model)
        for _ in range(12):
            eng.step(1e-4)
            let_it_arrive()
    assert begun == [6, 12, 18, 24, 27, 30, 33]
    assert eng.sorting.interval_for(999, True) == eng.sorting.interval_for(1000, False) == 6
    # Neither makes them sort who are not to be sorted at all, nor less often than the others
    assert [sorting.SortSchedule(*both).interval_for(1000, True) for both in ((0, 3), (6, 0), (2, 3))] == [0, 6, 2]


@pytest.mark.skipif(DEVICE.type != "cuda", reason="only here a sort has an event to poll")
def test_the_first_sort_on_a_mesh_is_waited_for(make_engine, monkeypatch):
    """No more than one step goes over particles in no order. A start scene is made in order, so it needs no sort at all."""
    eng = make_engine(5000)
    if not eng.kernels.fused:
        pytest.skip("needs the fused kernels")
    monkeypatch.setattr(particles, "record_event", lambda device: (torch.cuda.synchronize(), SlowEvent(2))[1])
    eng.sorting.interval = 50
    eng.precompute_kernel()
    sorts, take = [], eng.particles._take
    monkeypatch.setattr(eng.particles, "_take", lambda order: sorts.append(1) or take(order))
    for begin, expected in ((lambda: None, 0), (lambda: eng.set_physics_multiplier(2), 1), (eng.restart, 0)):
        begin()
        del sorts[:]
        eng.step(1e-4)
        assert len(sorts) == expected and not eng.particles.sorting
        for _ in range(5):
            eng.step(1e-4)
        assert len(sorts) == expected


def test_step_returns_the_splat_of_the_moved_particles(make_engine):
    from particle_mesh.view_state import ViewWindow
    eng = make_engine(20000)
    eng.precompute_kernel()
    window = ViewWindow(eng.universe_w / 4, eng.universe_h / 4, 0.1, 300, 200)
    counts = eng.step(1e-2, window)
    if eng.kernels.fused:
        assert torch.equal(counts, eng.kernels.splat_view(eng.pos, eng.num_active, window)) and int(counts.sum()) > 0
        assert eng.step(1e-2) is None
    else:
        assert counts is None


def test_rows_cannot_be_filled_while_particles_are_parked(make_engine):
    """Growing num_active after writing rows by hand must not lose them to a compaction."""
    eng = make_engine(100)
    eng.precompute_kernel()
    eng.pos[7], eng.vel[7] = torch.tensor([1.0, CY]), torch.tensor([-2000.0, 0.0])
    eng.step(1e-2)
    if eng.kernels.fused:
        with pytest.raises(RuntimeError, match="settle"):
            eng.num_active = 110
    eng.settle()
    eng.pos[99:110] = CX
    eng.num_active = 110
    assert bool((eng.pos[99:110] == CX).all())


def test_a_nearly_full_engine_reuses_the_slots_of_particles_that_left(make_engine, monkeypatch):
    """An image or a brush stroke that does not fit next to the parked particles gets their slots."""
    eng = make_engine(1000)
    eng.precompute_kernel()
    monkeypatch.setattr(eng, "capacity", lambda: 1010)
    eng.pos[:400], eng.vel[:400] = torch.tensor([1.0, CY]), torch.tensor([-2000.0, 0.0])
    eng.step(1e-2)
    add_all(eng, torch.rand(300, 2) * 100 + 900)
    eng.settle()
    assert eng.num_active == 900
    add_disk(eng, CX, CY, 100.0, count=300, vel_mult=1.0)
    assert eng.num_active == 1010


def test_erased_particles_are_gone_at_once(make_engine):
    """From the physics, the picture and (within a few steps) the count, also when they are only parked."""
    from particle_mesh.view_state import ViewWindow
    eng = make_engine(20000)
    eng.precompute_kernel()
    eng.step(1e-3)
    inside = int(((eng.pos[:20000] - torch.tensor([CX, CY], device=eng.device)).norm(dim=1) <= 300.0).sum())
    eng.editor.remove_particles(CX, CY, 300.0)
    assert 0 < inside < 20000
    assert float(_fresh_density(eng).sum()) == pytest.approx(20000 - inside, abs=1e-1)
    window = ViewWindow(0.0, 0.0, 0.25, int(eng.universe_w / 4), int(eng.universe_h / 4))
    assert int(eng.kernels.splat_view(eng.pos, eng.num_active, window).sum()) == 20000 - inside
    eng.settle()
    assert eng.num_active == eng.live_count == 20000 - inside


def test_a_field_that_is_dragged_leaves_nothing_behind(make_engine):
    """device.const_tensor keeps whatever it is asked for, so it is not for what a slider can change."""
    eng = make_engine(100, kernel_backend="torch")
    eng.precompute_kernel()
    eng.uniform_gravity_mag = 1.0
    eng.step(1e-3)
    kept = len(device._CONSTS)
    for angle in range(20):
        eng.uniform_gravity_angle = 10.0 * angle
        eng.step(1e-3)
    assert len(device._CONSTS) == kept


def test_live_count_and_settle(make_engine):
    """Particles that leave are gone from the physics at once, from live_count within a few steps, and from the arrays at
    the next sort, clean-up or settle()."""
    eng = make_engine(100)
    eng.G = 1e-6
    eng.precompute_kernel()
    eng.pos[:10] = torch.tensor([1.0, CY])
    eng.vel[:10] = torch.tensor([-1000.0, 0.0])
    eng.step(1e-2)
    assert float(_fresh_density(eng).sum()) == pytest.approx(90, abs=1e-3)
    for _ in range(PARKED_CLEANUP_INTERVAL - 1):              # up to just before the clean-up
        eng.step(1e-4)
        torch.zeros(1, device=eng.device).item()                # waits for the GPU, so the count can arrive
    assert eng.live_count == 90
    assert eng.num_active == (100 if eng.kernels.fused else 90)
    eng.settle()
    assert eng.num_active == eng.live_count == 90 and int(eng.particles.escaped) == 0
    assert bool(eng.particles.inside(eng.pos[:90]).all())


def test_parked_particles_are_cleaned_up_without_sorting(make_engine):
    eng = make_engine(100)
    eng.precompute_kernel()
    eng.pos[0], eng.vel[0] = torch.tensor([1.0, CY]), torch.tensor([-1000.0, 0.0])
    for _ in range(PARKED_CLEANUP_INTERVAL + 1):
        eng.step(1e-3)
        torch.zeros(1, device=eng.device).item()                # let the escape count arrive
    assert eng.num_active == 99
