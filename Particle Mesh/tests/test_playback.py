"""Pause, single steps and time scales: the logic, the keys, and what the engine still does while paused."""
import math

import pytest
import taichi as ti
import torch

from particle_mesh.ui import commands
from particle_mesh.ui.gestures import Tap
from particle_mesh.ui.playback import SPEEDS, Playback, next_speed
from particle_mesh.ui.win32 import KeyPress
from particle_mesh.view_state import ViewWindow
from support import TEST_SETTINGS, WORLD_H, WORLD_W, make_session
from test_controls import SCENE, rig  # noqa: F401  (a fixture)
from test_presenter import PublicCanvas, make_app

DT = 1e-3
LMB, RMB, SPACE = ti.ui.LMB, ti.ui.RMB, ti.ui.SPACE


# ---- the logic

def test_single_steps():
    playback = Playback()
    assert playback.steps_this_frame() == playback.steps_this_frame() == 1
    playback.single_step()                          # pauses
    playback.single_step()
    assert [playback.steps_this_frame() for _ in range(4)] == [1, 1, 0, 0] and playback.paused
    playback.single_step()
    playback.toggle()
    assert [playback.steps_this_frame() for _ in range(3)] == [1, 1, 1]
    playback.toggle()
    assert playback.steps_this_frame() == 0         # the step that was due is forgotten


@pytest.mark.parametrize("steps", range(1, 8))
def test_faster_and_back_passes_exactly_one(steps, make_engine):
    session = make_session(make_engine(0))
    for first, second in (("faster", "slower"), ("slower", "faster")):
        for _ in range(steps):
            commands.run(session, first)
        seen = []
        for _ in range(steps + 1):
            seen.append(session.param("time_scale"))
            commands.run(session, second)
        assert 1.0 in seen
        session.set_param("time_scale", 1.0)


def test_the_time_scale_stays_in_its_range(make_engine):
    session = make_session(make_engine(0))
    for command, end in (("faster", TEST_SETTINGS.param("time_scale").high), ("slower", SPEEDS[0])):
        for _ in range(20):
            commands.run(session, command)
        assert session.param("time_scale") == end
    assert next_speed(3.0, True) == 4.0 and next_speed(3.0, False) == 2.0


def test_tap():
    tap = Tap()
    assert not tap.update(True, True, False, 0.0)
    assert tap.update(False, False, False, 0.2)
    assert not tap.update(False, False, False, 0.3)         # once
    assert not tap.update(True, True, False, 1.0)
    assert not tap.update(False, False, False, 1.26)        # held for too long
    assert not tap.update(True, True, False, 2.0)
    assert not tap.update(False, True, True, 2.05)          # a drag
    assert not tap.update(False, False, False, 2.1)
    assert tap.update(True, False, False, 3.0)              # down and up again within one slow frame


# ---- the keys

def test_space_pauses_when_it_is_let_go(rig):  # noqa: F811
    def paused():
        return rig.session.playback.paused
    rig.frame(held={SPACE}, cursor=SCENE)
    assert not paused()
    rig.frame()
    assert paused()
    rig.frame(held={SPACE})
    rig.frame()
    assert not paused()
    rig.frame(held={SPACE})                         # Space + drag pans
    rig.frame(held={SPACE, LMB})
    rig.frame(held={SPACE, LMB}, cursor=(0.7, 0.6))
    rig.frame(held={SPACE})
    rig.frame()
    assert not paused()
    rig.frame(held={SPACE})
    rig.clock.t += 0.3
    rig.frame()
    assert not paused()
    rig.frame(held={LMB})                           # while painting it still pauses
    rig.frame(held={LMB, SPACE})
    rig.frame(held={LMB})
    assert paused()


def test_what_is_typed_into_a_slider_does_not_touch_the_time(rig):  # noqa: F811
    rig.frame(held={ti.ui.CTRL}, cursor=(0.05, 0.5))
    rig.frame(held={ti.ui.CTRL, LMB})
    rig.frame()
    for key in (SPACE, "j", "n", ti.ui.RETURN):
        rig.frame(held={key})
        rig.frame()
    assert not rig.session.playback.paused and rig.session.param("time_scale") == 1.0
    rig.frame(held={"j"})
    assert rig.session.param("time_scale") == 0.5


def test_the_keys_for_the_time():
    from particle_mesh.ui.keymap import command_for
    assert command_for(KeyPress("minus")) == "slower"
    assert command_for(KeyPress("plus")) == command_for(KeyPress("plus", shift=True)) == "faster"
    assert command_for(KeyPress("period")) == "single_step"


# ---- the engine while paused

def _field(engine):
    """The acceleration at a few points, gas included: what the arrows show."""
    solver = engine.solver
    points = torch.tensor([[0.3, 0.4], [0.6, 0.5], [0.8, 0.7]], device=engine.device) * torch.tensor(
        [WORLD_W, WORLD_H], device=engine.device)
    return torch.stack(solver.sample_forces(solver.corners(points), solver.gas_corners(points)))


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_nothing_moves_while_paused(make_engine, solver):
    engine = make_engine(2000, solver)
    engine.precompute_kernel()
    for _ in range(3):
        engine.step(DT)
    before = [tensor[:engine.num_active].clone() for tensor in (engine.pos, engine.vel, engine.masses)]
    time = engine.sim_time
    assert time == pytest.approx(3 * DT)
    for i in range(100):
        engine.set_param("gravity", 1.0 + i % 3)
        engine.refresh(DT, need_field=i % 2 == 0)
    after = [tensor[:engine.num_active] for tensor in (engine.pos, engine.vel, engine.masses)]
    assert all(map(torch.equal, before, after)) and engine.sim_time == time


def test_a_pause_changes_nothing_in_what_follows(make_engine):
    """The next step is the one that would have come without it."""
    ends = []
    for paused in (0, 5):
        engine = make_engine(2000)
        engine.precompute_kernel()
        engine.step(DT)
        for _ in range(paused):
            engine.refresh(DT, need_field=True)
        engine.step(DT)
        ends.append((engine.pos[:2000].clone(), engine.vel[:2000].clone()))
    (pos, vel), (pos2, vel2) = ends
    assert torch.allclose(pos, pos2, rtol=0, atol=1e-3) and torch.allclose(vel, vel2, rtol=1e-3, atol=1e-2)


def test_the_field_follows_the_sliders_while_paused(make_engine):
    engine = make_engine(5000)
    engine.precompute_kernel()
    engine.step(DT)
    engine.refresh(DT, need_field=True)
    first, pos = _field(engine), engine.pos[:5000].clone()
    engine.set_param("gravity", 2 * engine.G)
    engine.refresh(DT, need_field=True)
    assert torch.allclose(_field(engine), 2 * first, rtol=1e-5)
    engine.set_param("gravity_range", 100.0)                # needs another kernel, built in stages
    for _ in range(5):
        engine.refresh(DT, need_field=True)
    assert _field(engine).norm() < first.norm()
    assert torch.equal(engine.pos[:5000], pos)


@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_the_gas_follows_the_sliders_while_paused(make_engine, backend):
    """Exactly what a new solve gives, whatever is changed."""
    engine = make_engine(5000, kernel_backend=backend)
    engine.precompute_kernel()
    engine.step(DT)
    engine.refresh(DT, need_field=True)
    seen = [_field(engine)]
    for change in (lambda: engine.set_pressure_model("isothermal"), lambda: engine.set_param("sound_speed", 1.9),
                   lambda: engine.set_pressure_model("polytropic"), lambda: engine.set_param("softening_length", 9.0),
                   lambda: engine.set_pressure_model("none")):
        change()
        for _ in range(5):
            engine.refresh(DT, need_field=True)
        seen.append(_field(engine))
        engine._field_dirty = True
        engine.refresh(DT, need_field=True)
        assert torch.allclose(_field(engine), seen[-1], rtol=1e-3, atol=1e-3 * float(seen[-1].abs().max()))
    assert all(not torch.equal(a, b) for a, b in zip(seen, seen[1:], strict=False))


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_a_disk_painted_while_paused_turns(make_engine, solver):
    engine = make_engine(100, solver)
    engine.precompute_kernel()
    engine.step(DT)
    engine.add_galaxy(WORLD_W / 2, WORLD_H / 2, 100.0, count=3000, vel_mult=1.0)
    assert float(engine.vel[100:3100].norm()) == 0.0
    engine.refresh(DT)
    pos, vel = engine.pos[100:3100].cpu(), engine.vel[100:3100].cpu()
    x, y = pos[:, 0] - WORLD_W / 2, pos[:, 1] - WORLD_H / 2
    assert float((x * vel[:, 1] - y * vel[:, 0]).mean()) < 0.0                   # clockwise
    window = ViewWindow(0.0, 0.0, 64 / WORLD_W, 64, 64)
    assert int(engine.kernels.splat_view(engine.pos, engine.num_active, window).sum()) >= 3000


def test_the_app_steps_or_refreshes(make_engine):
    engine = make_engine(1000)
    app = make_app(engine, PublicCanvas(), overlap=False)
    calls = []
    step, refresh = engine.step, engine.refresh
    engine.step = lambda *a: calls.append("step") or step(*a)
    engine.refresh = lambda dt, need_field: calls.append(need_field) or refresh(dt, need_field=need_field)
    app.controls.time_scale = 0.5
    app.frame()
    app.session.playback.toggle()
    app.frame()
    app.view.show_field = True
    app.frame()
    app.session.playback.single_step()
    app.frame()
    app.frame()
    assert calls == ["step", False, True, "step", True]
    assert math.isclose(engine.sim_time, 2 * 0.5 / TEST_SETTINGS.fps_target)
