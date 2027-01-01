"""The table of potentials: one more row is all that a new one takes, and what the shipped ones start their particles with."""
import dataclasses
from types import MappingProxyType

import pytest
import torch

from fakes import NoPaint
from particle_mesh import settings as SM
from particle_mesh.params import PARAMS, ParamSpec
from particle_mesh.physics import registry
from particle_mesh.physics.nbody_solver import DirectNBodySolver
from particle_mesh.physics.registry import POTENTIALS, Potential
from particle_mesh.ui import commands
from particle_mesh.ui.app_ui import AppUi
from particle_mesh.ui.kit.widgets.base import Ctx
from support import (
    CS,
    DEVICE,
    FIELD_FORCES,
    TEST_SETTINGS,
    WORLD_H,
    WORLD_W,
    add_disk,
    force_law,
    force_params,
    make_engine,
    make_session,
)

EACH = pytest.mark.parametrize("potential", POTENTIALS.values(), ids=list(POTENTIALS))


@pytest.mark.parametrize("potential", FIELD_FORCES.values(), ids=list(FIELD_FORCES))
def test_the_strength_is_the_factor_of_the_law(potential):
    """attraction() with the parameters = strength() for one particle x attraction() with unit strengths."""
    params = force_params(gravity=0.7, coulomb=3.0, epsilon=50.0, force_range=900.0)
    for distance in (1.0, 30.0, 500.0):
        assert force_law(potential.key, distance, params) == pytest.approx(
            potential.strength(params, 1) * force_law(potential.key, distance, params.unit()), rel=1e-12)


@EACH
def test_every_potential_is_complete(potential):
    assert potential.label and potential.help and set(potential.params) <= set(PARAMS)
    params = force_params()
    assert potential.thermal_speed(params, 1000) >= 0.0 < potential.speed_scale(params, 1000)
    assert not potential.orbits or potential.thermal_speed(params, 1000) == 0.0     # orbit speeds replace them


DUMMY = Potential(
    "rubber", "Tired springs", "For this test", "spring",
    attraction=lambda p, d: p.gravity * d * torch.exp(-d / 300.0),
    strength=lambda p, n: p.gravity, taichi_kind=0, params=("dummy",),
    thermal_speed=lambda p, n: 10.0, speed_scale=lambda p, n: 1.0)


@pytest.fixture
def dummy(monkeypatch):
    """One more potential, and one more parameter that belongs to it, in copies of the tables."""
    monkeypatch.setattr(registry, "POTENTIALS", MappingProxyType({**POTENTIALS, "rubber": DUMMY}))
    monkeypatch.setattr(commands, "COMMANDS", commands.build())
    spec = ParamSpec("dummy", "engine", "dummy", "Dummy", 1.0, 9.0, 4.0)
    monkeypatch.setattr(SM, "PARAMS", MappingProxyType({**PARAMS, "dummy": spec}))
    return dataclasses.replace(TEST_SETTINGS, sliders={**TEST_SETTINGS.sliders, "dummy": (1.0, 9.0, 5.0)})


def test_a_new_row_is_found_by_everything(dummy):
    engine = make_engine(2, settings=dummy)
    assert engine.dummy == 5.0
    # The settings offer it and show its parameter
    session = make_session(engine, dummy)
    settings = AppUi(session).inspector
    settings.refresh()
    kinds, = (widget for widget in settings.widgets if widget.key == "force.kind")
    tired, = (option for option in kinds.options if option.label == "Tired springs")
    kinds.draw(Ctx(NoPaint(), 1.0, 0, 0))
    tired.run()
    session.finish_change()
    settings.refresh()
    slider, = (widget for widget in settings.widgets if widget.key == "dummy")
    slider.value.set(7.0)
    assert engine.potential is DUMMY and engine.dummy == 7.0 and slider.value.label == "Dummy" and tired.active()
    # The PM solver and the torch N-body one obey its law
    sep = 20 * CS
    x, y = WORLD_W / 2 + CS / 2, WORLD_H / 2 + CS / 2
    engine.pos[:2] = torch.tensor([[x, y], [x + sep, y]])
    engine.vel[:2] = 0.0
    engine.friction = 0.0
    engine.step(1e-3)
    expected = float(DUMMY.attraction(engine.force_params, torch.tensor(sep, dtype=torch.float64)))
    ax, ay = DirectNBodySolver(DEVICE, use_taichi=False).solve(
        torch.tensor([[x, y], [x + sep, y]], device=DEVICE), engine.masses[:2], DUMMY, engine.force_params)
    assert [float(ax[0]), float(ax[1]), float(ay[0])] == pytest.approx([expected, -expected, 0.0], rel=1e-4)
    assert float(engine.vel[0, 0]) / 1e-3 == pytest.approx(expected, rel=0.05)


# ---- how painted particles start

@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_a_spring_disk_turns_whether_or_not_it_is_flushed(make_engine, solver):
    """An erase stroke elsewhere measures the field on its own, and used to measure that of gravity."""
    def speeds(erase):
        torch.manual_seed(3)
        engine = make_engine(0, solver)
        engine.set_potential("harmonic")
        engine.precompute_kernel()
        add_disk(engine, WORLD_W / 2, WORLD_H / 2, 300.0, count=5000, vel_mult=1.0)
        if erase:
            engine.editor.remove_particles(WORLD_W / 2 + 1500.0, WORLD_H / 2, 100.0)
            assert not engine.orbits.disks
        engine.step(1e-7)
        r = (engine.pos[:5000] - torch.tensor([WORLD_W / 2, WORLD_H / 2], device=DEVICE)).norm(dim=1)
        return engine.vel[:5000].clone(), r, engine.spring_k ** 0.5
    waited, r, frequency = speeds(erase=False)
    flushed, _, _ = speeds(erase=True)
    assert torch.allclose(flushed, waited, rtol=1e-3, atol=0.5)      # float32, in a potential of 1e11
    assert torch.allclose(waited.norm(dim=1), frequency * r, rtol=0.05, atol=1.5)       # all turn at the same rate


@pytest.mark.parametrize("kind", ["coulomb", "lennard_jones"])
def test_the_others_start_with_a_gentle_temperature(make_engine, kind):
    engine = make_engine(0)
    engine.set_potential(kind)
    engine.sigma = 3.0                              # a crystal of 28,000
    add_disk(engine, WORLD_W / 2, WORLD_H / 2, 300.0, count=20000, vel_mult=2.0)
    assert engine.num_active >= 20000
    v = engine.vel[:engine.num_active]
    expected = 2.0 * engine.potential.thermal_speed(engine.force_params, engine.num_active)
    assert float((v * v).sum(1).mean().sqrt()) == pytest.approx(expected, rel=0.02)
    assert float(v.mean(0).abs().max()) < 0.03 * expected


def test_another_potential_first_finishes_the_orbits_of_the_old_one(make_engine):
    engine = make_engine(0)
    add_disk(engine, WORLD_W / 2, WORLD_H / 2, 300.0, count=5000, vel_mult=1.0)
    engine.set_potential("gravity")                 # nothing happens: it is the active one
    assert engine.orbits.disks and not engine.vel[:5000].any()
    engine.set_potential("lennard_jones")
    assert not engine.orbits.disks
    speed = engine.vel[:5000].norm(dim=1)
    assert float(speed.median()) == pytest.approx((engine.G * 2500) ** 0.5, rel=0.2)    # v^2 = G M(<r)
