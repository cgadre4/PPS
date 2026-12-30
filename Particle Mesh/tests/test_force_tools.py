"""The force tools: what each does to the particles under it, and the law that a kernel has to repeat."""
import functools
import math

import pytest
import torch

from particle_mesh.kernels import interface
from particle_mesh.kernels.interface import NO_FORCE, PARKED, PEAK
from particle_mesh.kernels.interface import apply_tool as apply
from particle_mesh.kernels.interface import tool_weight as weight
from particle_mesh.physics import force_tools
from particle_mesh.physics.force_tools import FORCE_TOOLS
from particle_mesh.ui.kit.icons import ICONS
from support import DEVICE

X, Y, R = 700.0, 400.0, 150.0
SPEED = 800.0
DT = 1.0 / 120.0
# Where a tool is tried: a row to the right of its middle, up to its edge and beyond
ROW = torch.tensor([0.0, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0, 1.5], device=DEVICE) * R
NEW_ICONS = {"drag"}            # still to be drawn


def tool(key, strength=1.0, velocity=(0.0, 0.0)):
    return FORCE_TOOLS[key].make(X, Y, R, velocity, strength, SPEED)


def push(force, pos=None, vel=None, dt=DT, steps=1):
    """The velocities after so many pushes of particles that stay where they are: ROW, or others."""
    if pos is None:
        pos = torch.stack((X + ROW, torch.full_like(ROW, Y)), dim=1)
    vel = torch.zeros_like(pos) if vel is None else vel.clone()
    for _ in range(steps):
        apply(pos, vel, force, dt)
    return vel


def fly(force, pos, vel, seconds, dt=DT):
    """The velocities of particles that move freely but for the tool."""
    pos, vel = pos.clone(), vel.clone()
    for _ in range(round(seconds / dt)):
        apply(pos, vel, force, dt)
        pos += vel * dt
    return vel


def test_the_weight():
    d = torch.tensor([0.0, 0.5, 1.0, 2.0], device=DEVICE) * R
    assert weight(d * d, R).tolist() == pytest.approx([1.0, 0.5625, 0.0, 0.0])
    assert weight(d, 0.0).tolist() == [0.0] * 4
    s = torch.linspace(0.0, 1.0, 100001, dtype=torch.float64)
    assert float((s * weight(s * s, 1.0)).max()) * PEAK == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("key", FORCE_TOOLS)
def test_a_row_of_the_table(key):
    spec = FORCE_TOOLS[key]
    assert spec.key == key and 0 < len(spec.label) <= 20 and spec.help and spec.icon in ICONS.keys() | NEW_ICONS
    force = tool(key, velocity=(300.0, 40.0))
    assert len(force) == 8 and all(math.isfinite(value) for value in force)
    assert tool(key, 0.0, (300.0, 40.0))[3:6] == (0.0, 0.0, 0.0)        # no strength, no force
    for idle in (spec.make(X, Y, 0.0, (0.0, 0.0), 1.0, SPEED), spec.make(X, Y, R, (0.0, 0.0), 1.0, 0.0)):
        assert all(math.isfinite(value) for value in idle)


@pytest.mark.parametrize("key,inwards", [("attract", 1.0), ("repel", -1.0)])
def test_attract_and_repel(key, inwards):
    vel = push(tool(key))
    along = -vel[:, 0] * inwards
    assert not vel[:, 1].any() and bool((along[1:6] > 0.0).all())
    assert float(along[0]) == 0.0 and not along[6:].any()               # in the middle, at the edge and beyond
    assert float(along[1:6].max()) == float(along[3])                   # of these, 0.5 is nearest to 1 / sqrt(5)
    assert float(along[3]) <= abs(tool(key).pull) * DT


def test_in_the_middle_the_force_is_proportional_to_the_distance():
    vel = push(tool("repel"), torch.tensor([[X + 0.5, Y], [X + 1.0, Y]], device=DEVICE))
    assert float(vel[1, 0] / vel[0, 0]) == pytest.approx(2.0, rel=1e-3)


def test_a_particle_reaches_the_typical_speed_on_its_way():
    """Attracted from the edge to the middle, and blown from near the middle to the edge. One particle and 8,000 small steps,
    which a GPU takes a second for."""
    pos = torch.tensor([[X + 0.97 * R, Y]])
    vel, fastest = torch.zeros_like(pos), 0.0
    for _ in range(4000):
        apply(pos, vel, tool("attract"), 1e-3)
        pos += vel * 1e-3
        fastest = max(fastest, float(vel.norm()))
        assert float((pos[0, 0] - X).abs()) < R                         # it swings to and fro
    assert fastest == pytest.approx(SPEED, rel=0.03)
    near = torch.tensor([[X + 0.03 * R, Y]])
    assert float(fly(tool("repel"), near, torch.zeros_like(near), 4.0, 1e-3).norm()) == pytest.approx(SPEED, rel=0.03)


def test_stir_turns_counterclockwise():
    vel = push(tool("stir"))
    assert bool((vel[1:6, 1] > 0.0).all()) and not vel[6:].any() and not vel[0].any()
    assert bool((vel[1:6, 0] < 0.0).all())                              # and holds together what it turns


def test_stir_keeps_the_momentum_of_a_symmetric_patch():
    angle = torch.arange(360, device=DEVICE) * (math.pi / 180.0)
    r = (torch.arange(360, device=DEVICE) % 180 % 7 + 1.0) * 18.0       # the same on opposite sides
    vel = push(tool("stir"), torch.stack((X + r * torch.cos(angle), Y + r * torch.sin(angle)), dim=1), steps=20)
    assert float(vel.sum(dim=0).norm()) < 1e-3 * float(vel.norm(dim=1).sum())
    assert float(vel.norm(dim=1).max()) > 0.05 * SPEED


def test_drag_brings_the_speed_of_the_hand():
    hand = 500.0, -200.0
    force = tool("drag", velocity=hand)
    vel = push(force, steps=240)
    for row in vel[:4].cpu().tolist():
        assert row == pytest.approx(hand, rel=1e-3)
    assert not vel[6:].any()
    for dt in (DT, 10.0):                                               # it never overshoots
        once = push(force, dt=dt)
        assert bool((once[:6, 0] > 0.0).all()) and float(once.norm(dim=1).max()) <= math.hypot(*hand) * 1.0001


def test_a_fast_hand_throws_nothing_out():
    force = tool("drag", velocity=(3e5, 4e5))
    assert math.hypot(force.vx, force.vy) == pytest.approx(force_tools.FASTEST_DRAG * SPEED)
    assert force.vx / force.vy == pytest.approx(0.75)


def test_calm_never_turns_a_velocity_round():
    vel = torch.full((len(ROW), 2), 300.0, device=DEVICE)
    for dt in (DT, 5.0):
        after = push(tool("calm"), vel=vel, dt=dt)
        assert bool((after >= 0.0).all()) and bool((after[:6] < 300.0).all()) and bool((after[6:] == 300.0).all())


def test_no_force_does_nothing():
    pos = torch.tensor([[0.0, 0.0], [X, Y]], device=DEVICE)
    vel = torch.tensor([[3.1, -7.3], [1e-3, 1e4]], device=DEVICE)
    assert torch.equal(push(NO_FORCE, pos, vel), vel)
    far = torch.tensor([[X + R, Y], [X, Y - 1.01 * R]], device=DEVICE)
    for key in FORCE_TOOLS:                                             # exactly nothing from the radius on, too
        assert torch.equal(push(tool(key, velocity=(123.4, 5.6)), far, vel), vel)


@pytest.mark.parametrize("key", FORCE_TOOLS)
def test_it_does_not_depend_on_the_time_step(key):
    """Two steps of half the length do the same within 2 %, to particles that cross the brush meanwhile."""
    g = torch.Generator(DEVICE).manual_seed(1)
    pos = torch.rand((500, 2), device=DEVICE, generator=g) * 2.0 * R + torch.tensor([X - R, Y - R], device=DEVICE)
    vel = torch.randn((500, 2), device=DEVICE, generator=g) * 100.0
    force = tool(key, velocity=(400.0, 100.0))
    whole, half = (fly(force, pos, vel, 0.1, dt) for dt in (DT, DT / 2.0))
    assert float((whole - half).norm() / half.norm()) < 0.02


@pytest.mark.parametrize("key", FORCE_TOOLS)
def test_parked_particles_stay_at_rest(key):
    huge = FORCE_TOOLS[key].make(0.0, 0.0, 1e7, (400.0, 100.0), 1.0, SPEED)     # even under a brush that covers them
    assert not push(huge, torch.full((3, 2), PARKED, device=DEVICE)).any()


def test_in_pieces_it_is_the_same(monkeypatch):
    g = torch.Generator(DEVICE).manual_seed(2)
    pos = torch.rand((1000, 2), device=DEVICE, generator=g) * 2.0 * R + torch.tensor([X - R, Y - R], device=DEVICE)
    whole = push(tool("stir"), pos)
    monkeypatch.setattr(interface, "TOOL_CHUNK", 77)
    assert torch.equal(push(tool("stir"), pos), whole)


@pytest.mark.parametrize("solver,backend", [("pm", "auto"), ("pm", "torch"), ("nbody", "auto")])
def test_the_engine_holds_it_until_it_is_let_go(make_engine, solver, backend):
    """Every tool does the same to the particles of either solver as apply() after the step, and nothing at strength 0."""
    engine = make_engine(5000, solver, kernel_backend=backend)
    engine.set_param("gravity", engine.settings.param("gravity").low)
    engine.step(DT)
    engine.settle()
    n, start = engine.num_active, engine.snapshot()
    centre = engine.pos[:n].mean(dim=0).tolist()

    def after(force):
        engine.restore(start)
        engine.tool_force = force
        engine.step(DT)
        engine.tool_force = NO_FORCE
        return engine.pos[:n].clone(), engine.vel[:n].clone()
    # Torch adds up the density in any order, so its last digit differs when another program uses the GPU
    same = functools.partial(torch.allclose, rtol=0.0, atol=1e-5 if backend == "torch" else 0.0)
    pos, vel = after(NO_FORCE)
    before = start.particles.pos[:n]
    for key in FORCE_TOOLS:
        force = FORCE_TOOLS[key].make(*centre, 300.0, (900.0, -200.0), 1.0, SPEED)
        moved, pushed = after(force)
        wanted = vel.clone()
        apply(before, wanted, force, DT)
        assert float((pushed - wanted).norm(dim=1).max()) < 1e-3 * float((wanted - vel).norm(dim=1).max())
        assert torch.allclose(moved, before + pushed * DT, atol=2e-3)
        idle = after(FORCE_TOOLS[key].make(*centre, 300.0, (900.0, -200.0), 0.0, SPEED))
        assert same(idle[1], vel)
    assert same(after(NO_FORCE)[1], vel) and same(after(NO_FORCE)[0], pos)
