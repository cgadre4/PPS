"""Pinned masses: how they pull with either solver, that nothing is thrown out, and that nothing else sees them."""
import math

import pytest
import torch

from particle_mesh.physics.pins import CELLS, Pin, Pins
from particle_mesh.physics.registry import POTENTIALS
from support import CS, DEVICE, FIELD_FORCES, GRID, WORLD_H, WORLD_W, add_disk, depths, make_session

DT = 1.0 / 120.0
X, Y = WORLD_W / 2 + 0.3 * CS, WORLD_H / 2 - 0.2 * CS
G = 0.64


def drop(engine, count=2000, inner=100.0, outer=400.0):
    """Particles at rest around (X, Y). They have no mass, so that only the pin counts."""
    g = torch.Generator(DEVICE).manual_seed(3)
    angle, r = torch.rand((2, count), device=DEVICE, generator=g)
    angle, r = angle * 2.0 * math.pi, inner + (outer - inner) * r
    pos = torch.stack((X + r * torch.cos(angle), Y + r * torch.sin(angle)), dim=1)
    engine.particles.append(pos, torch.zeros_like(pos), torch.zeros(count, dtype=torch.int8, device=DEVICE))
    engine.solver.changed()
    return r


def pot_of(radius, softening):
    """The potential of a pin at some distances, for strength * mass = 1: the integral of its law."""
    r = torch.logspace(-3, 5, 200_001, dtype=torch.float64)
    share = 1.0 - (1.0 - (r / radius) ** 2).clamp(min=0.0) ** 3
    table = torch.cumulative_trapezoid(r / (r * r + softening ** 2) * share, r)
    table = torch.cat((torch.zeros(1, dtype=torch.float64), table))

    def at(d):
        place = (torch.log10(d.double().cpu().clamp(min=1e-3)) + 3.0) / 8.0 * 200_000
        low = place.long().clamp(max=199_999)
        return torch.lerp(table[low], table[low + 1], place - low)
    return at


@pytest.mark.parametrize("solver", ["pm", "nbody"])
@pytest.mark.parametrize("mass", [1e5, 1e7])
@pytest.mark.parametrize("time_scale", [1.0, 4.0])
def test_nothing_is_thrown_out(make_engine, solver, mass, time_scale):
    """As a point, a pin throws away 23 % of what starts at rest near it, or 99 %."""
    engine = make_engine(0, solver)
    engine.set_param("gravity", G)
    engine.pins.add(Pin(X, Y, mass), engine.potential)
    start = drop(engine)
    dt = DT * time_scale
    for _ in range(480):
        engine.step(dt)
    n = engine.num_active
    assert engine.live_count == n == 2000
    # Not in the order of the start any more: compared with the potential at the start, sorted by energy
    d = (engine.pos[:n] - torch.tensor([X, Y], device=DEVICE)).norm(dim=1)
    assert float(d.max()) <= 2.0 * 400.0
    phi = pot_of(engine.pins.radii(G, CS, dt)[0], engine.softening_length)
    before = phi(start).sort().values
    after = (phi(d) + 0.5 * engine.vel[:n].double().square().sum(dim=1).cpu() / (G * mass)).sort().values
    assert float((after - before).median().abs()) <= 0.02
    assert float((after[-1] - before[-1]).abs()) < math.log(2.0)            # nobody can get twice as far away


@pytest.mark.parametrize("kind", [key for key in FIELD_FORCES if key != "lennard_jones"])
def test_both_solvers_have_the_same_law(make_engine, kind):
    """On circles around a pin. The field of springs grows with the distance from everything, so in single precision it scatters
    by 1 % at 20 cells, that of a pin no more than that of particles: there only the mean of a circle can be held to 2 %."""
    engine = make_engine(0)
    engine.set_potential(kind)
    drop(engine, 10)
    engine.pins.add(Pin(X, Y, 3e6 if kind != "coulomb" else -3e6), engine.potential)
    engine.refresh(DT, need_field=True)
    params, strength = engine.force_params, engine.field.strength
    radius = engine.pins.radii(strength, CS, DT)[0]
    assert radius >= CELLS * CS
    angle = torch.arange(256, device=DEVICE) * (2.0 * math.pi / 256)
    for cells in (20.0, 30.0, 60.0, 120.0, 240.0, 480.0):
        d = max(cells * CS, radius)
        pos = torch.stack((X + d * torch.cos(angle), Y + d * torch.sin(angle)), dim=1)
        ax, ay = engine.field.sample_forces(engine.field.corners(pos))
        px, py = engine.pins.pull(pos, engine.potential, params, strength, CS, DT)
        size = torch.hypot(px, py)
        assert float(size.min()) > 0.999 * float(size.max()) > 0.0
        inwards = -(ax * torch.cos(angle) + ay * torch.sin(angle)) / size
        across = (ay * torch.cos(angle) - ax * torch.sin(angle)) / size
        wanted = -(px * torch.cos(angle) + py * torch.sin(angle)) / size
        assert abs(float((inwards - wanted).mean())) < 5e-3 and abs(float(across.mean())) < 5e-3
        if kind != "harmonic" or cells >= 60.0:
            assert float((torch.hypot(ax - px, ay - py) / size).max()) < 0.02
        assert bool((wanted > 0.0).all())       # a negative charge pulls a positive one


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_a_disk_turns_around_a_pin(make_engine, solver):
    engine = make_engine(0, solver)
    engine.set_param("gravity", G)
    engine.pins.add(Pin(X, Y, 1e6), engine.potential)
    add_disk(engine, X, Y, 400.0, count=5000, vel_mult=1.0)

    def radius():
        n = engine.num_active
        return float((engine.pos[:n] - torch.tensor([X, Y], device=DEVICE)).norm(dim=1).median())
    before = radius()
    for _ in range(240):
        engine.step(DT)
    assert radius() == pytest.approx(before, rel=0.05) and engine.live_count == 5000
    speed = float(engine.vel[:engine.num_active].norm(dim=1).median())
    assert speed == pytest.approx(math.sqrt(G * 1e6), rel=0.05)


@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_the_density_does_not_know_them(make_engine, backend):
    """Two that overlap, one that is partly beyond a corner. The next step need not deposit again."""
    engine = make_engine(3000, kernel_backend=backend)
    engine.step(DT)
    solver, particles = engine.solver, engine.particles
    solver.refresh(particles, engine.law, DT, engine.orbits, True)
    solver._deposit(particles)
    before = solver._row_pad.clone()
    engine.pins.items = Pin(X, Y, 1e6), Pin(X + CS, Y, -3e5), Pin(1.0, WORLD_H - 1.0, 1e5)
    engine.refresh(DT, need_field=True)
    assert torch.equal(solver._row_pad, before) and solver.density_is_current(particles)
    seen = []
    with engine.pins.on_mesh(solver._row_pad, GRID, 1.0, DT):
        seen.append(float((solver._row_pad - before).double().sum()))
        assert not solver._row_pad[:, GRID.width:].any()
    assert seen[0] == pytest.approx(1e6 - 3e5 + 1e5, rel=1e-3)
    with pytest.raises(RuntimeError, match="the solve"), engine.pins.on_mesh(solver._row_pad, GRID, 1.0, DT):
        raise RuntimeError("the solve")
    assert torch.equal(solver._row_pad, before)


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_without_pins_nothing_is_done(make_engine, monkeypatch, solver):
    def fail(*args):
        raise AssertionError("there are none")
    results = []
    for had_some in (False, True):
        engine = make_engine(3000, solver)
        if had_some:
            engine.pins.add(Pin(X, Y, 1e5), engine.potential)
            assert engine.pins.remove(X + 10.0, Y, 5.0) == 0 and engine.pins.remove(X + 10.0, Y, 11.0) == 1
        with monkeypatch.context() as patch:
            for name in ("on_mesh", "pull", "radii"):
                patch.setattr(Pins, name, fail)
            for _ in range(5):
                engine.step(DT)
        engine.settle()
        results.append(engine.pos[:engine.num_active].clone())
    assert torch.equal(*results)


def test_a_change_acts_while_paused(make_engine):
    engine = make_engine(3000)
    engine.step(DT)
    point = torch.tensor([[X + 300.0, Y]], device=DEVICE)
    pulls = []
    for change in (lambda: None, lambda: engine.pins.add(Pin(X, Y, 1e6), engine.potential), engine.pins.clear):
        change()
        engine.refresh(DT, need_field=True)
        pulls.append(float(engine.field.sample_forces(engine.field.corners(point))[0]))
    assert pulls[1] < pulls[0] - 0.9 * engine.G * 1e6 / 300.0 and pulls[2] == pytest.approx(pulls[0], abs=1e-3 * abs(pulls[1]))


def test_the_width_follows_the_speed_in_steps():
    pins = Pins()
    pins.items = Pin(0.0, 0.0, 1e6), Pin(0.0, 0.0, -1e6), Pin(0.0, 0.0, 1.0)
    heavy, charge, light = pins.radii(1.0, 1.0, DT)
    assert heavy == charge and 4.0 * 1000.0 * DT <= heavy < 4.0 * 1000.0 * DT * 2 ** 0.25 and 3.0 <= light < 3.6
    assert pins.radii(1.0, 1.0, 0.0)[0] == heavy                            # as in the last step
    assert len({pins.radii(1.0 + 0.001 * i, 1.0, DT)[0] for i in range(100)}) <= 2
    assert pins.radii(1.0, 16.0, DT)[2] >= 48.0


def test_who_gets_none(make_engine):
    pins, gravity = Pins(), POTENTIALS["gravity"]
    assert "long range" in pins.add(Pin(0.0, 0.0, 1.0), POTENTIALS["lennard_jones"]).reason and not pins
    for i in range(Pins.MOST):
        assert pins.add(Pin(float(i), 0.0, 1.0), gravity)[:3] == (1, 1, "")
    assert "Remove one first" in pins.add(Pin(0.0, 0.0, 1.0), gravity).reason and len(pins) == Pins.MOST
    pins.items = (Pin(0.0, 0.0, -5.0),)
    pins.suit(POTENTIALS["coulomb"])
    assert pins.items[0].mass == -5.0
    pins.suit(gravity)
    assert pins.items[0].mass == 5.0
    pins.suit(POTENTIALS["lennard_jones"])
    assert not pins


def test_undo_knows_them(make_engine):
    """A pin alone moves no particle. Another scene, another force and clearing take them away, and undo brings them back."""
    session = make_session(make_engine(2000))
    engine, pins = session.engine, session.engine.pins
    engine.step(DT)
    session.pin(X, Y, 1e5)
    session.pin(X + 500.0, Y, 2e5)
    both = pins.items
    assert len(both) == 2 and depths(session.history) == (2, 0)
    engine.step(DT)
    time = engine.sim_time
    session.undo()
    assert pins.items == both[:1] and engine.sim_time == time and "back to 1 pin" in session.notices.current.text
    session.redo()
    assert pins.items == both
    assert session.unpin(X, Y, 20.0) == 1 and session.unpin(X, Y, 20.0) == 0 and depths(session.history) == (3, 0)
    session.undo()
    for change in (session.clear, session.clear, session.restart, lambda: session.load_scene("crystal"),
                   lambda: (session.set_potential("lennard_jones"), session.finish_change())):
        assert pins.items == both
        change()
        assert not pins
        session.undo()
        session.finish_change()
        engine.step(DT)
    session.reset_settings()
    assert pins.items == both
    for _ in range(Pins.MOST):
        session.pin(X, Y, 1.0)
    assert len(pins) == Pins.MOST and "Remove one first" in session.notices.current.text


def test_pins_come_along_to_another_solver(make_engine):
    """They pull the thinned particles as they pulled all of them."""
    engine = make_engine(100_000, nbody_initial_particles=10_000)
    session = make_session(engine)
    session.pin(X, Y, 1e6)
    pull = engine.G * 1e6
    session.set_solver("nbody")
    session.finish_change()
    assert engine.pins.items == (Pin(X, Y, pytest.approx(1e5)),) and engine.G * engine.pins.items[0].mass == pytest.approx(pull)
    session.undo()
    session.finish_change()
    assert engine.pins.items == (Pin(X, Y, 1e6),) and engine.solver.has_field
