"""Momentum and energy of the whole scene: against exact values, and what counts as a change made on purpose."""
import itertools
import math

import numpy as np
import pytest
import torch

from particle_mesh.kernels.interface import NO_FORCE, Push, ToolForce
from particle_mesh.physics import conservation, measurement
from particle_mesh.physics.conservation import INTERVAL, SETTLING_STEPS, Conservation
from particle_mesh.physics.measurement import measure, stride_for, with_torch
from particle_mesh.physics.pins import Pin
from particle_mesh.physics.registry import POTENTIALS
from particle_mesh.physics.snapshots import restore, snapshot
from support import CS, DEVICE, WORLD_H, WORLD_W, add_disk, let_it_arrive

DT = 1.0 / 120.0
CX, CY = WORLD_W / 2, WORLD_H / 2
BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])


def bodies(make_engine, solver, places, velocities, masses=None, potential="gravity", shift=(0.0, 0.0), **params):
    """An engine with these particles, relative to the middle of the world plus `shift`, that has made one step."""
    engine = make_engine(0, solver)
    engine.set_potential(potential)
    for key, value in params.items():
        engine.set_param(key, value)
    engine.precompute_kernel()
    n = len(places)
    engine.pos[:n] = torch.tensor(places, device=DEVICE) + torch.tensor([CX + shift[0], CY + shift[1]], device=DEVICE)
    engine.vel[:n] = torch.tensor(velocities, device=DEVICE)
    engine.masses[:n] = 1 if masses is None else torch.tensor(masses, dtype=torch.int8, device=DEVICE)
    engine.num_active = n
    engine.step(DT)
    return engine


def totals(engine, dt=DT, stride=1):
    return measure(engine, dt, stride)


def end_of_table(engine):
    """Where the potential is zero."""
    return engine.grid.isolated_size // 2 * engine.grid.cell_size * math.sqrt(2.0)


def average(make_engine, solver, *args, **values):
    """The Totals of bodies() averaged over four places within a cell. On the mesh a particle's pull on itself is a quadratic
    function of its place, along either axis, and these are the places that give the exact mean of one."""
    found = []
    for shift in itertools.product((-CS / math.sqrt(12.0), CS / math.sqrt(12.0)), repeat=2):
        engine = bodies(make_engine, solver, *args, shift=shift, **values)
        found.append(totals(engine))
        if solver == "nbody":
            break
    return engine, found[0]._replace(potential=np.mean([one.potential for one in found]))


@BOTH
def test_two_bodies(make_engine, solver):
    """At the start of the step: d = 400 apart, and half a step of their pull faster than they were made."""
    g, d, soft = 50.0, 400.0, 1.5
    engine, found = average(make_engine, solver, [[-200.0, 0.0], [200.0, 0.0]], [[0.0, 30.0], [0.0, -10.0]], gravity=g)
    pull = g * d / (d * d + soft * soft)
    assert found.particles == 2
    assert found.momentum == pytest.approx((0.0, 20.0), abs=1e-3)
    assert found.angular == pytest.approx(-200.0 * 30.0 - 200.0 * 10.0, rel=0.02)       # not exactly about the middle
    speeds = [math.hypot(pull * DT / 2.0, v) for v in (30.0, 10.0)]
    assert found.kinetic == pytest.approx(sum(v * v for v in speeds) / 2.0, rel=1e-4)
    assert found.motion == pytest.approx(sum(speeds), rel=1e-4)
    exact = g * 0.5 * math.log((d * d + soft * soft) / (end_of_table(engine) ** 2 + soft * soft))
    assert found.potential == pytest.approx(exact, rel=1e-3)
    assert (found.fastest, found.typical) == pytest.approx((10.0, 10.0), rel=0.01)        # of two, the lower one


@BOTH
def test_two_charges(make_engine, solver):
    """Opposite charges attract each other, so together they have less energy than apart; equal ones have more."""
    for sign in (1, -1):
        engine, found = average(make_engine, solver, [[-200.0, 0.0], [200.0, 0.0]], [[0.0, 0.0]] * 2, [1, sign], "coulomb",
                                coulomb=50.0)
        assert found.potential == pytest.approx(sign * 50.0 * math.log(end_of_table(engine) / 400.0), rel=1e-3)
        assert found.kinetic == pytest.approx((50.0 / 400.0 * DT / 2.0) ** 2, rel=0.01)


@pytest.mark.parametrize("potential", ["gravity", "harmonic", "coulomb"])
def test_a_lone_particle_has_no_energy(make_engine, potential):
    """Its pull on itself is taken off: exactly, on average over its places in a cell."""
    engine, found = average(make_engine, "pm", [[0.0, 0.0]], [[0.0, 0.0]], None, potential)
    solver = engine.solver
    own = 0.5 * solver.phi_unit * solver.strength * float(solver.phi_scaled.abs().max())
    assert abs(found.potential) < 2e-4 * own


def test_the_solvers_agree(make_engine):
    found = {}
    for solver in ("pm", "nbody"):
        engine = make_engine(3000, solver)
        engine.set_param("gravity", 100.0)
        engine.step(DT)
        found[solver] = totals(engine)
    pm, exact = found["pm"], found["nbody"]
    assert pm.potential == pytest.approx(exact.potential, rel=1e-3)
    assert pm.kinetic == pytest.approx(exact.kinetic, rel=0.02) and pm.typical == pytest.approx(exact.typical, rel=0.02)


def test_every_third_particle_is_enough(make_engine):
    engine = make_engine(100_000)
    engine.step(DT)
    some, everyone = totals(engine, stride=3), totals(engine)
    assert some.particles == everyone.particles == 100_000
    assert some.kinetic == pytest.approx(everyone.kinetic, rel=0.02)
    assert some.potential == pytest.approx(everyone.potential, rel=0.02)


@BOTH
def test_a_collapse_keeps_momentum_and_energy(make_engine, solver):
    engine = make_engine(20_000 if solver == "pm" else 2000, solver)
    engine.set_param("gravity", 0.64e6 / engine.num_active)
    engine.step(DT)
    before, fastest = totals(engine), 0.0
    for i in range(240):
        engine.step(DT)
        if i % 60 == 59:
            now = totals(engine)
            assert math.dist(now.momentum, before.momentum) < 0.01 * now.motion
            assert abs(now.kinetic + now.potential - before.kinetic - before.potential) < 0.05 * now.kinetic
            fastest = max(fastest, now.kinetic)
    assert now.particles == engine.num_active and fastest > 100.0 * before.kinetic


@pytest.mark.parametrize("potential", POTENTIALS)
@pytest.mark.parametrize("stride", [1, 7])
def test_the_kernel_adds_up_what_torch_does(make_engine, potential, stride):
    """With particles that have left, friction, a uniform field, and a corner of the mesh in the scene."""
    engine = make_engine(5000)
    engine.set_potential(potential)
    engine.set_param("friction", 0.5)
    engine.set_param("uniform_gravity_mag", 30.0)
    engine.pos[:3000] += torch.tensor([-0.3 * WORLD_W, -0.45 * WORLD_H], device=DEVICE)
    engine.vel[:5000] = 100.0 * torch.randn((5000, 2), device=DEVICE)
    engine.solver.changed()
    for _ in range(3):
        engine.step(DT)
    push = Push(DT, math.exp(-0.5 * DT), engine.potential.uses_charge, uniform=engine.uniform_acceleration)
    args = push, (CX, CY), 0.3, stride
    kernel, reference = engine.solver.measure(engine.particles, *args), with_torch(engine, *args)
    if kernel is None:
        pytest.skip("this device has no such kernel")
    size = reference.abs()
    size[:2] = size[3]                      # the momentum beside the sum of the speeds
    size[2] = size[3] * WORLD_W / 2.0
    size[5] = torch.maximum(size[5], size[4])
    assert float(((kernel - reference).abs() / size).max()) < 1e-4 and bool((reference[3:5] > 0.0).all())


@BOTH
def test_the_noise_of_a_sample(make_engine, solver):
    """What it says is about how far off different samples are, for particles in any order. Usually neighbours lie side by side,
    so that a sample is more even, and better, than it says."""
    engine = make_engine(20_000 if solver == "pm" else 2000, solver)
    engine.set_param("gravity", 0.64e6 / engine.num_active)
    for _ in range(60):
        engine.step(DT)
    order = torch.randperm(engine.num_active, device=DEVICE)
    for values in (engine.pos, engine.vel, engine.masses):
        values[:engine.num_active] = values[order]
    everyone, off, noise = totals(engine), [], []
    assert everyone.energy_noise == everyone.momentum_noise == 0.0
    for stride in range(11, 41):
        some = totals(engine, stride=stride)
        off.append((some.kinetic + some.potential - everyone.kinetic - everyone.potential) / math.sqrt(stride - 1))
        noise.append(some.energy_noise / math.sqrt(stride - 1))
    assert 0.5 * np.mean(noise) < np.sqrt(np.mean(np.square(off))) < 1.5 * np.mean(noise)
    assert (some.momentum_noise > 0.0) == (solver == "pm")


def test_a_large_scene_is_only_sampled(make_engine, monkeypatch):
    """Every particle of 100 million would take the GPU an eighth of a second."""
    monkeypatch.setattr(measurement, "SAMPLED_FROM", 1000)
    monkeypatch.setattr(measurement, "SAMPLED_BY_TORCH", 1000)
    engine, watch, looked = make_engine(4500), Conservation(), []
    kernel = engine.solver.measure
    monkeypatch.setattr(engine.solver, "measure", lambda *args: looked.append(args[-1]) or kernel(*args))
    for i in range(SETTLING_STEPS + 5):
        engine.step(DT)
        let_it_arrive()
        watch.update(engine, float(i))
    assert looked and set(looked) == {5} and stride_for(engine) == 5
    assert watch.latest.particles == 4500
    assert watch.latest.motion == pytest.approx(totals(engine).motion, rel=0.05)


def test_a_scene_that_is_cleared_while_it_is_prepared(make_engine):
    engine = make_engine(1000)
    parts = measurement.warm_up(engine)
    next(parts)
    next(parts)
    engine.clear()
    assert list(parts) == []


def test_an_empty_scene(make_engine):
    engine = make_engine(0)
    assert totals(engine) == (0, (0.0, 0.0), *[0.0] * 8)
    watch = Conservation()
    watch.update(engine, 0.0)
    assert watch.latest is None and watch.drift is None and watch.left == 0 and watch.energy_text == "not known yet"


# ---- the baseline

@pytest.fixture
def run(make_engine):
    """run(steps): lets a scene and its Conservation go on, a tenth of a second of the clock per step."""
    class Run:
        def __init__(self):
            self.engine = make_engine(2000)
            self.engine.set_param("gravity", 100.0)
            self.watch, self.now = Conservation(), 0.0

        def __call__(self, steps):
            for _ in range(steps):
                self.engine.step(DT)
                let_it_arrive()
                self.now += 0.1
                self.watch.update(self.engine, self.now)

        def settle_down(self):
            """Until there is a baseline and a later measurement."""
            self(SETTLING_STEPS + 2 * round(INTERVAL / 0.1) + 2)
            assert self.watch.drift is not None
            return self.watch._baseline
    return Run()


@pytest.mark.parametrize("percent, text", [(-0.004, "+0.00 %"), (-0.006, "-0.01 %"), (1.234, "+1.23 %")])
def test_no_change_has_no_minus(percent, text):
    assert conservation._shown(percent, 0.0, "+") == text


def test_the_comparison(run):
    baseline = run.settle_down()
    assert baseline.particles == 2000 and run.watch.latest is not baseline and run.watch.left == 0
    drift = run.watch.drift
    assert abs(drift.energy) < 1.0 and drift.momentum < 0.5
    assert run.watch.energy_text == conservation._shown(drift.energy, 0.0, "+")
    assert run.watch.momentum_text == f"{drift.momentum:.2f} %"
    run(10)
    assert run.watch._baseline is baseline


def test_it_measures_twice_a_second_and_not_while_nothing_moves(run, monkeypatch):
    run.settle_down()
    measured = []
    monkeypatch.setattr(conservation, "Measurement", lambda *a: measured.append(a) or pytest.fail("not now"))
    run.watch._measured = run.now + 0.01        # less than INTERVAL ago from here on
    run(4)
    for _ in range(100):                        # paused
        run.now += 1.0
        run.watch.update(run.engine, run.now)
    assert not measured


CHANGES = {
    "painting": lambda e, w: add_disk(e, CX, CY, 100.0, 50),
    "erasing": lambda e, w: (e.editor.remove_particles(CX, CY, 100.0), w.edited()),
    "clear": lambda e, w: (e.clear(), add_disk(e, CX, CY, 500.0, 1000)),
    "restore": lambda e, w: restore(e, snapshot(e)),
    "another force": lambda e, w: e.set_potential("harmonic"),
    "gravity": lambda e, w: e.set_param("gravity", 50.0),
    "range": lambda e, w: e.set_param("gravity_range", 500.0),
    "softening": lambda e, w: e.set_param("softening_length", 5.0),
    "gas": lambda e, w: e.set_pressure_model("isothermal"),
    "friction": lambda e, w: e.set_param("friction", 0.1),
    "uniform field": lambda e, w: e.set_param("uniform_gravity_mag", 10.0),
    "cells": lambda e, w: e.set_physics_multiplier(2),
    "walls": lambda e, w: (e.set_param("box_size", 8192.0), setattr(e, "walls", True)),
}


@pytest.mark.parametrize("change", CHANGES)
def test_changes_on_purpose_start_it_again(run, change):
    before = run.settle_down()
    CHANGES[change](run.engine, run.watch)
    run(1)
    assert run.watch._baseline is None and run.watch.drift is None and run.watch.momentum_text == "not known yet"
    run(SETTLING_STEPS - 1)
    assert run.watch._baseline is None
    run(2 * round(INTERVAL / 0.1) + 2)
    assert run.watch._baseline not in (None, before)
    drift = run.watch.drift
    if change == "walls":           # they throw everything back as fast as it came
        assert abs(drift.energy) < 2.0 and drift.momentum is None and run.watch.momentum_text == "walls change it"
        run.engine.set_param("wall_bounce", 0.5)
        run.engine.set_param("friction", 0.1)
        run.settle_down()
        assert run.watch.energy_text == run.watch.momentum_text == "friction and walls change it"
    elif change in ("gas", "friction", "uniform field"):
        assert drift.energy is None and run.watch.energy_text == f"{change} changes it"
        assert run.watch.momentum_text == (f"{drift.momentum:.2f} %" if change == "gas" else f"{change} changes it")
        assert (drift.momentum is None) == (change != "gas")
    else:
        assert abs(drift.energy) < 2.0 and drift.momentum < 1.0


@pytest.mark.parametrize("change", [
    lambda e: e.set_pressure_model(e.pressure_model), lambda e: e.set_potential(e.potential_type),
    lambda e: e.particles.sort(), lambda e: e.set_param("sigma", e.sigma), lambda e: setattr(e.sorting, "interval", 6)])
def test_other_changes_do_not(run, change):
    baseline = run.settle_down()
    change(run.engine)
    run(12)
    assert run.watch._baseline is baseline


def test_particles_that_leave(run):
    """They do not start it again, not even when a sort drops them. With too many of them gone there is no comparison."""
    engine = run.engine
    engine.sorting.interval = 6
    engine.pos[:4, 0], engine.pos[:4, 1] = 20.0, torch.tensor([1000.0, 1100.0, 1200.0, 1300.0], device=DEVICE)
    engine.vel[:4] = 0.0
    baseline = run.settle_down()
    assert baseline.particles == 2000 and run.watch.left == 0
    first = engine.pos[:engine.num_active, 0].argmin()
    engine.vel[first, 0] = -1e5
    sorts = engine.sorting.last
    run(14)
    assert engine.sorting.last > sorts + 6 and engine.num_active == 1999          # two sorts later
    assert run.watch._baseline is baseline and run.watch.left == 1
    assert run.watch.drift is not None and run.watch.left == 1 and run.watch.energy_text.endswith(" %")
    for _ in range(2):
        slot = engine.pos[:engine.num_active, 0].argmin()
        engine.vel[slot, 0] = -1e5
        run(14)
    assert run.watch._baseline is baseline and run.watch.left == 3
    assert run.watch.drift is None and run.watch.left == 3 and run.watch.energy_text == "too many have left"


@BOTH
def test_crowded_atoms_have_no_energy_to_compare(make_engine, solver):
    engine = make_engine(20_000 if solver == "pm" else 2000, solver)
    engine.set_potential("lennard_jones")
    if solver == "nbody":
        engine.pos[:2000] = (engine.pos[:2000] - CX) * 0.2 + CX
    engine.step(DT)
    let_it_arrive()
    engine.step(DT)
    let_it_arrive()
    assert engine.crowding.value > 1 and totals(engine).potential is None
    engine.clear()
    add_disk(engine, CX, CY, 300.0)
    engine.step(DT)
    let_it_arrive()
    engine.step(DT)
    let_it_arrive()
    assert engine.crowding.value == 1 and totals(engine).potential < 0.0        # they hold on to each other
    tile, _, seen = engine.crowding.save()
    engine.crowding.restore((tile, torch.tensor(1.2, device=DEVICE), seen))     # a little is enough, though it rounds to 1
    engine.step(DT)
    let_it_arrive()
    assert engine.crowding.value == 1 and totals(engine).potential is None


def test_what_a_sample_shows():
    """Nothing that could be chance."""
    shown = conservation._shown
    assert (shown(-1.234, 0.0, "+"), shown(0.02, 0.0)) == ("-1.23 %", "0.02 %")
    assert (shown(1.234, 0.1, "+"), shown(-0.2, 0.1, "+"), shown(0.04, 0.001)) == ("about +1.2 %", "about 0 %", "about 0 %")


@pytest.mark.parametrize("why,start,end", [
    ("pins change it", lambda e: e.pins.add(Pin(CX, CY, 1e4), e.potential), lambda e: e.pins.clear()),
    ("a tool changes it", lambda e: setattr(e, "tool_force", ToolForce(CX, CY, 500.0, 10.0)),
     lambda e: setattr(e, "tool_force", NO_FORCE))])
def test_nothing_is_compared_with(run, why, start, end):
    run.settle_down()
    start(run.engine)
    run(1)
    assert run.watch.energy_text == run.watch.momentum_text == why and run.watch.drift is None
    run(SETTLING_STEPS + 2 * round(INTERVAL / 0.1) + 5)
    assert run.watch.energy_text == why and run.watch.drift is None and run.watch.latest.typical > 0.0
    end(run.engine)
    run(1)
    assert run.watch._baseline is None and run.watch.energy_text == "not known yet"
    run.settle_down()
    assert run.watch.energy_text.endswith(" %")


def test_it_can_look_away(run):
    """Nobody calls it while its card is closed. What it knows stays, and the first step after that is none of its own."""
    baseline, measured = run.settle_down(), run.watch._measured
    for _ in range(100):
        run.engine.step(DT)
    let_it_arrive()
    run.now += 100.0
    run.watch.update(run.engine, run.now)
    assert run.watch._measured == measured
    run(8)
    assert run.watch._baseline is baseline and abs(run.watch.drift.energy) < 2.0


def test_an_update_never_waits(run, monkeypatch):
    """As long as the values have not arrived, nothing else happens."""
    class Slow:
        made = []

        def __init__(self, source):
            self.source, self.ready = source.clone(), False
            self.made.append(self)

        def poll(self):
            return self.source.tolist() if self.ready else None

        def wait(self):
            pytest.fail("waited for the GPU")
    monkeypatch.setattr(conservation, "Readback", Slow)
    run(40)
    assert len(Slow.made) == 1 and run.watch.latest is None and run.watch.energy_text == "not known yet"
    Slow.made[0].ready = True
    run(1)
    assert run.watch.latest.particles == 2000
    run(2)
    assert len(Slow.made) == 2


def test_the_pairs_are_summed_in_several_frames(make_engine, monkeypatch):
    """A million of them, and the particles move on meanwhile: the sum is that of the first frame."""
    monkeypatch.setattr(measurement, "PAIRS_PER_UPDATE", 100_000)
    engine, watch = make_engine(1000, "nbody"), Conservation()
    engine.set_param("gravity", 100.0)
    for i in range(SETTLING_STEPS + 1):
        engine.step(DT)
        let_it_arrive()
        watch.update(engine, float(i))
    expected, frames = totals(engine), 0
    while watch.latest is None:
        engine.step(DT)
        let_it_arrive()
        watch.update(engine, 1000.0)
        frames += 1
        assert frames < 25
    assert frames >= 10
    assert watch.latest.potential == pytest.approx(expected.potential, rel=1e-6)
    assert watch.latest.kinetic == pytest.approx(expected.kinetic, rel=1e-6)
