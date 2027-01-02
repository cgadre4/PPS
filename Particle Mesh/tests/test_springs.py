"""The force between neighbours in the program: physics.near, physics.lattice, and what the rest does with it. The law itself is
in test_near."""
import dataclasses
import math

import numpy as np
import pytest
import torch

from particle_mesh.kernels.taichi_near import FULL
from particle_mesh.physics import state_io
from particle_mesh.physics.conservation import Conservation
from particle_mesh.physics.measurement import measure
from particle_mesh.physics.pins import Pin
from particle_mesh.physics.scene_table import SceneChoice, fill_scene, load_scene
from particle_mesh.physics.solver_switch import no_room, switch
from particle_mesh.physics.step_guard import StepGuard
from particle_mesh.ui import readouts, tool_uses
from particle_mesh.ui.edits import SECTIONS
from support import DEVICE, TEST_SETTINGS, WORLD_H, WORLD_W, add_disk, choose_force, fullest_row, let_it_arrive, make_session

DT = 1.0 / 120.0
CX, CY = WORLD_W / 2.0, WORLD_H / 2.0
BOTH = pytest.mark.parametrize("solver", ["pm", "nbody"])


def one_blob(make_engine, solver="pm", radius=150.0, **settings):
    """An engine with a disk of springs at rest in the middle."""
    engine = make_engine(0, solver, **settings)
    add_disk(engine, CX, CY, radius, count=20_000)
    engine.set_potential("springs")
    return engine


def by_place(engine):
    """(positions, velocities), in the order of who they are and not of where they are in the arrays."""
    n = engine.num_active
    body, place = engine.particles.ties[:n].long().unbind(1)
    order = (body * 2 ** 32 + place).argsort()
    return engine.pos[:n][order], engine.vel[:n][order]


# ---- steps

def test_both_solvers_move_them_the_same_way(make_engine):
    """Until shortly after the small blob has hit the large one. Who comes first in a cell is not the same, so the rounding
    differs, and a collision that goes on makes more and more of that."""
    found = []
    for solver in ("pm", "nbody"):
        engine = make_engine(0, solver)
        assert load_scene(engine, SceneChoice("springs", 3000))[1:3] == (3000, "")
        for _ in range(36):
            engine.step(DT)
            let_it_arrive()                 # or the number of substeps would depend on how busy the device is
        found.append(by_place(engine)[0])
    assert len(found[0]) == 3000 and float((found[0] - found[1]).abs().max()) < 0.05


@BOTH
def test_nothing_is_lost_and_the_momentum_stays(make_engine, solver):
    engine = make_engine(0, solver)
    load_scene(engine, SceneChoice("springs", 12_000))
    before = measure(engine, 0.0)
    for _ in range(240):
        engine.step(DT)
    after = measure(engine, DT)
    assert after.particles == before.particles == 12_000 and after.potential is None and before.motion > 0.0
    assert math.dist(after.momentum, before.momentum) < 1e-4 * before.motion
    assert abs(after.angular - before.angular) < 1e-3 * before.motion * 1000.0
    assert after.kinetic < 0.9 * before.kinetic                         # the collisions and the damping have taken some


def test_a_step_that_is_too_long_is_cut(make_engine):
    """The time goes slower then, for everybody who asks how long a step is."""
    engine = one_blob(make_engine)
    session = make_session(engine)
    assert session.step_dt == engine.step_length(DT) == DT
    session.set_param("stiffness", 1e9)
    session.set_param("time_scale", 10.0)
    assert engine.stiffness == 100_000.0 and DT < session.step_dt < 10.0 * DT
    now = engine.sim_time
    engine.step(10.0 * DT)
    assert engine.sim_time - now == session.step_dt
    engine.set_potential("gravity")
    assert session.step_dt == 10.0 * DT


@pytest.mark.parametrize("thrown,times", [(False, 10.0), (True, 1.0)])
def test_who_is_fast_makes_the_time_slower_and_stays_as_fast(make_engine, thrown, times):
    """The scene with the time at its fastest, and a blob that is too fast for a whole step. Nobody is slowed down for it: that
    would change the momentum."""
    engine = make_engine(0)
    load_scene(engine, SceneChoice("springs", 12_000))
    if thrown:
        engine.clear()
        add_disk(engine, CX - 2000.0, CY, 300.0)
        engine.vel[:engine.num_active, 0] = 9000.0
        engine.near.changed()
    session = make_session(engine)
    session.set_param("time_scale", times)
    before = measure(engine, 0.0)
    for _ in range(30):
        let_it_arrive()
        engine.step(times * DT)
    after = measure(engine, 0.0)
    assert after.particles == before.particles and math.dist(after.momentum, before.momentum) < 1e-3 * before.motion
    assert engine.sim_time < 0.8 * 30 * times * DT and session.step_dt < times * DT


def test_it_knows_how_fast_they_are(make_engine):
    """At once where nobody has said so, and some steps later what has become of it."""
    engine = one_blob(make_engine)
    engine.step(DT)
    assert engine.near.speed == 0.0
    n = engine.num_active
    engine.vel[:n, 0] = 5000.0
    engine.num_active = n                   # as tests and tools do that fill the arrays
    engine.step(DT)
    assert engine.near.speed == pytest.approx(5000.0)
    engine.near.hurry(6000.0)
    engine.near.hurry(10.0)
    assert engine.near.speed == 6000.0
    for _ in range(3):
        let_it_arrive()
        engine.step(DT)
    assert engine.near.speed < 5100.0
    add_disk(engine, CX - 1000.0, CY, 50.0)
    engine.editor.spawn(torch.tensor([[CX, CY + 900.0]], device=DEVICE), drift=(0.0, 7000.0))
    assert engine.near.speed == 7000.0


def test_the_walls_hold_them(make_engine):
    engine = one_blob(make_engine, radius=300.0)
    engine.walls = True
    engine.set_param("box_size", 1500.0)
    engine.set_param("uniform_gravity_mag", 2000.0)
    engine.set_param("uniform_gravity_angle", 270.0)
    count = engine.num_active
    for _ in range(600):
        engine.step(DT)
    engine.settle()
    low = engine.pos[:count, 1].min()
    assert engine.num_active == count and float(low) >= CY - 750.0 and float(low) < CY - 700.0
    assert bool(engine.particles.inside(engine.pos[:count]).all())


@BOTH
def test_walls_press_nobody_into_his_neighbours(make_engine, solver):
    """The smallest box for a blob that is much larger: the walls stop long before a cell has more particles than the kernel looks
    at, and the blob comes to rest in there. It fell into clumps that never did."""
    engine = make_engine(0, solver)
    engine.set_potential("springs")
    add_disk(engine, CX, CY, 1000.0)
    count = engine.num_active
    engine.walls = True
    engine.set_param("box_size", 500.0)
    assert count > 20_000
    fullest = []
    for i in range(1200):
        engine.step(DT)
        if i % 100 == 99:
            fullest.append(fullest_row(engine.pos[:count], engine.force_params.springs))
    assert max(fullest) < FULL, fullest
    assert engine.num_active == count and 500.0 < engine.box.side < 1300.0
    # Who is pressed against a wall bounces there in every substep. All the others are at rest
    left, bottom, right, top = engine.particles.box
    x, y = engine.pos[:count].unbind(1)
    inner = (x > left + 6.0) & (x < right - 6.0) & (y > bottom + 6.0) & (y < top - 6.0)
    assert float(engine.vel[:count][inner].norm(dim=1).pow(2).mean().sqrt()) < 10.0
    assert readouts.BY_KEY["box"].text(make_session(engine)) == f"Full: it gets no smaller than {engine.box.side:.0f} units"
    engine.editor.remove_particles(CX, CY, 400.0)
    engine.settle()
    larger = engine.box.side
    for _ in range(60):
        engine.step(DT)
    assert engine.box.side < larger
    engine.set_potential("gravity")
    assert engine.box.goal(engine) == 500.0


@BOTH
def test_who_leaves_the_world_is_gone(make_engine, solver):
    engine = one_blob(make_engine, solver)
    count = engine.num_active
    engine.vel[:count // 2, 0] = 6000.0
    engine.near.changed()
    for _ in range(150):
        engine.step(DT)
        let_it_arrive()
    engine.settle()
    assert 0 < engine.num_active < count and bool(engine.particles.on_mesh(engine.pos[:engine.num_active]).all())


def test_what_is_erased_is_cut_out(make_engine):
    """The rest keeps its shape: no spring is left to somebody who is gone."""
    engine = one_blob(make_engine, radius=200.0)
    engine.step(DT)
    engine.editor.remove_particles(CX, CY, 60.0)
    engine.settle()
    before = engine.pos[:engine.num_active].clone()
    for _ in range(60):
        engine.step(DT)
    far = (before - torch.tensor((CX, CY), device=DEVICE)).norm(dim=1)
    assert float(far.min()) > 59.0 and float((engine.pos[:engine.num_active] - before).abs().max()) < 0.1


# ---- a scene becomes a blob

@BOTH
def test_choosing_springs_makes_one_body_of_all(make_engine, solver):
    engine = make_engine(0, solver)
    add_disk(engine, CX, CY, 400.0, count=20_000, vel_mult=1.0)
    engine.set_pressure_model("isothermal" if solver == "pm" else "none")
    engine.pins.add(Pin(CX, CY, 10.0), engine.potential)
    engine.set_potential("springs")
    n = engine.num_active
    ties = engine.particles.ties[:n]
    places = math.pi * 400.0 ** 2 / (math.sqrt(0.75) * 144.0)
    assert 0.85 * places < n <= 1.02 * places and engine.spacing == 12.0        # the edge of the disk is thin
    assert len(ties[:, 0].unique()) == 1 and int(ties[0, 0]) >= 2 and len(ties[:, 1].unique()) == n
    assert not engine.vel[:n].any() and bool((engine.masses[:n] == 1).all())
    assert engine.pressure_model == "none" and not engine.has_gas and not engine.pins and not engine.orbits
    before = engine.pos[:n].clone()
    for _ in range(30):
        engine.step(DT)
    assert float((engine.pos[:n] - before).abs().max()) < 0.01         # every neighbour is at the distance of rest
    engine.set_potential("gravity")
    assert engine.particles.ties is None and engine.num_active == n
    engine.step(DT)
    assert float(engine.vel[:n].norm(dim=1).max()) > 0.0


def test_with_too_many_places_the_spacing_grows(make_engine):
    engine = make_engine(50_000, springs_max_particles=2000)
    assert engine.capacity() == engine.settings.max_particles and engine.capacity("springs") == 2000
    engine.set_potential("springs")
    assert 1700 < engine.num_active <= 2000 == engine.capacity() and engine.spacing > 30.0
    assert len(engine.particles.ties) == 2000


def test_a_restart_makes_a_blob_too(make_engine):
    engine = make_engine(0)
    load_scene(engine, SceneChoice("spiral", 20_000))
    engine.set_potential("springs")
    first = engine.pos[:engine.num_active].clone()
    for _ in range(3):
        engine.step(DT)
    assert engine.restart().done == engine.num_active and torch.equal(engine.pos[:engine.num_active].sort(0).values,
                                                                     first.sort(0).values)
    assert int(engine.particles.ties[0, 0]) > 2
    # The other way round its own scene is there without springs
    load_scene(engine, SceneChoice("springs", 12_000))
    assert len(engine.particles.ties[:12_000, 0].unique()) == 3
    engine.set_potential("gravity")
    assert fill_scene(engine, engine.scene).done == 12_000 and engine.particles.ties is None
    engine.step(DT)


def test_a_restart_with_another_spacing_bursts_nothing(make_engine):
    """The blobs are laid at the distance at which they rest, and if they do not fit then, there are fewer of them."""
    engine = make_engine(0)
    session = make_session(engine)
    load_scene(engine, SceneChoice("springs", 12_000))
    for spacing in (50.0, 20.0, 12.0):
        session.clear()
        session.set_param("spacing", spacing)
        session.restart()
        before = measure(engine, 0.0)
        for _ in range(60):
            engine.step(DT)
        after, n = measure(engine, 0.0), engine.num_active
        assert after.particles == before.particles == n and after.kinetic < 1.01 * before.kinetic
        said = " ".join(notice.text for notice in session.notices.showing)
        assert engine.spacing == spacing and (n == 12_000) == (spacing == 12.0) == (f"spacing of {spacing:g}" not in said)


def test_undo_brings_back_what_it_was(make_engine):
    engine = make_engine(20_000)
    engine.set_pressure_model("isothermal")
    session = make_session(engine)
    before = engine.pos[:20_000].clone()
    choose_force(session, "springs")
    said = " ".join(notice.text for notice in session.notices.showing)
    assert "one blob" in said and "Gas pressure is off" in said
    joined, places = engine.particles.ties[:engine.num_active].clone(), engine.pos[:engine.num_active].clone()
    for _ in range(3):
        engine.step(DT)
    session.undo()
    session.finish_change()
    assert engine.potential_type == "gravity" and engine.pressure_model == "isothermal" and engine.particles.ties is None
    assert torch.equal(engine.pos[:20_000], before)
    engine.step(DT)
    session.redo()
    session.finish_change()
    assert engine.potential_type == "springs" and engine.pressure_model == "none"
    # After the steps, of which nothing was recorded: as it was when it was undone
    assert torch.equal(engine.particles.ties[:len(joined)], joined)
    assert float((engine.pos[:len(joined)] - places).abs().max()) < 0.01


# ---- files and the other solver

def old_file(count=3000, potential="harmonic", **more):
    rng = np.random.default_rng(0)
    return state_io.SavedState(**{
        "version": 1, "potential": potential, "gas": "isothermal", "params": {"friction": 0.5}, "solver": "pm",
        "world": (WORLD_W, WORLD_H), "sim_time": 2.0, "crowding": None, "view": {},
        "pos": (rng.normal(size=(count, 2)) * 200.0 + CX).astype(np.float32), "vel": np.ones((count, 2), np.float32),
        "masses": np.ones(count, np.int8), **more})


def test_a_file_from_before_opens_as_a_blob(make_engine, tmp_path, monkeypatch):
    """Its springs joined every pair, which there is no longer."""
    path = str(tmp_path / "old.npz")
    with monkeypatch.context() as patch:            # as if it had been written then
        patch.setattr(state_io, "RENAMED", {})
        patch.setattr(state_io, "POTENTIALS", {**state_io.POTENTIALS, "harmonic": state_io.POTENTIALS["gravity"]})
        state_io.write(old_file(params={"friction": 0.5, "spring_k": 3.0}), path)
    state = state_io.read(path)
    assert state.potential == "springs" and state.ties is None and "spring_k" not in state.params
    engine = make_engine(100, springs_max_particles=1000)
    outcome = state_io.restore(engine, state)
    assert engine.potential_type == "springs" and 0 < outcome.done == engine.num_active <= 1000
    assert "one blob" in outcome.reason and "none with springs" in outcome.reason
    assert engine.sim_time == 2.0 and engine.friction == 0.5 and engine.pressure_model == "none"
    engine.step(DT)


def test_a_blob_in_a_file_stays_what_it_is(make_engine, tmp_path):
    engine = make_engine(0)
    load_scene(engine, SceneChoice("springs", 3000))
    for _ in range(30):
        engine.step(DT)
    path = str(tmp_path / "blobs.npz")
    state_io.write(state_io.collect(engine, {}), path)
    state, other = state_io.read(path), make_engine(0)
    assert state_io.restore(other, state)[1:3] == (3000, "")
    for a, b in zip(by_place(engine), by_place(other), strict=True):
        assert torch.equal(a, b)
    assert other.editor.new_body() > int(state.ties[:, 0].max()) // 2
    few = make_engine(0, springs_max_particles=1000)
    assert "room for" in state_io.restore(few, state).reason and few.num_active == 0


@BOTH
def test_the_other_solver_takes_all_or_nothing(make_engine, solver):
    other = "nbody" if solver == "pm" else "pm"
    engine = make_engine(0, solver)
    load_scene(engine, SceneChoice("springs", 3000))
    engine.step(DT)
    before = by_place(engine)
    assert switch(engine, other)[:3] == (3000, 3000, "") and engine.potential_type == "springs"
    assert all(torch.equal(a, b) for a, b in zip(before, by_place(engine), strict=True))
    engine.step(DT)
    engine.settings = dataclasses.replace(engine.settings, springs_max_particles=2000)
    assert "at most 2,000 particles with springs" in no_room(engine, solver)


# ---- a hand that holds

@BOTH
def test_a_hand_takes_a_blob_along(make_engine, solver):
    """Slowly, all of it comes. Who is held is exactly where the hand is, and goes on as fast as before."""
    engine = one_blob(make_engine, solver, radius=120.0)
    n = engine.num_active
    engine.vel[:n, 1] = 40.0
    engine.near.changed()
    who = (engine.pos[:n] - torch.tensor((CX, CY), device=DEVICE)).norm(dim=1) < 50.0
    start, middle = engine.pos[:n].clone(), engine.pos[:n].mean(0)
    engine.hand.take(engine, CX, CY, 50.0)
    x = CX
    for _ in range(240):
        x += 150.0 * DT
        engine.hand.carry(engine, x, CY)
        engine.step(DT)
    went = engine.pos[:n] - start
    assert float((went[who] - went.new_tensor((300.0, 0.0))).abs().max()) < 0.3
    for _ in range(120):
        engine.hand.carry(engine, x, CY)
        engine.step(DT)
    assert float((engine.pos[:n].mean(0) - middle - middle.new_tensor((300.0, 0.0))).abs().max()) < 20.0
    engine.hand.let_go(engine)
    assert float((engine.vel[:n][who] - went.new_tensor((0.0, 40.0))).abs().max()) < 1e-3


def test_a_hand_tears_a_piece_off(make_engine):
    """Quickly: the speed is that of the fastest substeps, and what is not held stays behind."""
    engine = one_blob(make_engine, radius=200.0)
    n = engine.num_active
    who = (engine.pos[:n] - torch.tensor((CX + 150.0, CY), device=DEVICE)).norm(dim=1) < 60.0
    engine.hand.take(engine, CX + 150.0, CY, 60.0)
    for _ in range(200):
        engine.hand.carry(engine, CX + 1500.0, CY)          # as far as one step goes: 4.8 spacings
        engine.step(DT)
        assert engine.hand.at[0] <= CX + 1500.0
    assert engine.hand.at[0] == CX + 1500.0
    assert float((engine.pos[:n][who][:, 0] - CX).min()) > 1400.0
    assert float((engine.pos[:n][~who][:, 0] - CX).median()) < 600.0


def test_while_the_time_stands_still_nothing_is_carried(make_engine):
    engine = one_blob(make_engine)
    n = engine.num_active
    before = engine.pos[:n].clone()
    session = make_session(engine)
    use = tool_uses.HoldUse(session)
    session.playback.toggle()
    use.begin(tool_uses.Spot(CX, CY, 60.0))
    use.move(tool_uses.Spot(CX + 200.0, CY, 60.0), DT)
    engine.refresh(DT)
    assert torch.equal(engine.pos[:n], before) and engine.hand.at == (CX, CY)
    use.end()
    assert not engine.hand.holds(engine)


@BOTH
def test_walls_that_come_in_over_a_hand(make_engine, solver):
    """What is held does not feel them, and is thrown in when it is let go. Nobody is lost."""
    engine = one_blob(make_engine, solver, radius=300.0)
    n = engine.num_active
    who = (engine.pos[:n] - torch.tensor((CX + 290.0, CY), device=DEVICE)).norm(dim=1) < 30.0
    first, order = engine.pos[:n][who].clone(), engine.particles.ties[:n].clone()
    engine.hand.take(engine, CX + 290.0, CY, 30.0)
    engine.walls = True
    engine.set_param("box_size", 500.0)
    for _ in range(300):
        engine.step(DT)
    inside = engine.particles.inside(engine.pos[:n])
    assert torch.equal(engine.particles.ties[:n], order) and torch.equal(engine.pos[:n][who], first)
    assert int(who.sum()) > 5 and bool(inside[~who].all()) and not bool(inside[who].any()) and engine.box.side < 620.0
    engine.hand.let_go(engine)
    for _ in range(120):
        engine.step(DT)
    engine.settle()
    assert engine.num_active == n and bool(engine.particles.inside(engine.pos[:n]).all())
    assert float(engine.vel[:n].norm(dim=1).pow(2).mean().sqrt()) < 300.0


def test_another_mesh_changes_nothing_for_them(make_engine):
    """They do not use it, but the arrays and the kernels are made anew with it. In walls, which stay, too. The blob hits one in
    step 40. Nobody compares long after that: from step 80 on two runs on the same mesh part, too, because the GPU never adds up
    in the same order twice."""
    found = []
    for multiplier in (1, 2):
        engine = one_blob(make_engine, radius=200.0)
        engine.walls = True
        engine.set_param("box_size", 600.0)
        engine.vel[:engine.num_active, 0] = 300.0
        engine.near.changed()
        for i in range(90):
            if i == 30:
                engine.set_physics_multiplier(multiplier)
            engine.step(DT)
            let_it_arrive()
        found.append((by_place(engine)[0], engine.box.side))
    (first, side), (second, other) = found
    assert engine.physics_multiplier == 2 and len(first) == len(second) > 800 and side == other == 600.0
    assert float((first.mean(0) - second.mean(0)).norm()) < 1.0 and float((first - second).norm(dim=1).median()) < 1.0


# ---- what is said and shown

def test_what_does_not_go_with_springs(make_engine):
    engine = one_blob(make_engine)
    session = make_session(engine)
    assert not engine.shows_field and not engine.has_gas and engine.mover is engine.near
    assert "long range" in engine.pins.add(Pin(CX, CY, 5.0), engine.potential).reason
    guard, kept = StepGuard(), Conservation()
    for i in range(80):
        engine.step(DT)
        let_it_arrive()
        guard.update(engine)
        kept.update(engine, float(i))
    assert guard.too_large == "" and kept.energy_text == "not measured with springs" and "%" in kept.momentum_text
    assert session.edits.differs("force") is False
    assert set(SECTIONS["force"](session)) == {"stiffness", "spring_damping", "spring_reach", "stickiness", "spacing", "lattice",
                                               "friction"}


def test_the_usual_settings_do_not_tear_a_blob_apart(make_engine):
    engine = one_blob(make_engine)
    session = make_session(engine)
    session.set_param("spacing", 20.0)
    session.set_param("stiffness", 3000.0)
    session.reset_section("force", "Force")
    assert engine.spacing == 20.0 and engine.stiffness == TEST_SETTINGS.param("stiffness").default
    session.reset_settings()
    assert engine.spacing == 20.0
    session.clear()
    session.reset_section("force", "Force")
    assert engine.spacing == TEST_SETTINGS.param("spacing").default


def test_a_body_has_a_number_of_its_own(make_engine):
    editor = make_engine(0).editor
    first = editor.new_body()
    assert editor.new_body() == first + 1 and editor.new_body(known=500) == 501 and editor.new_body(known=3) == 502
    assert editor.new_body(known=2 ** 30 - 1) == 1              # from the beginning again
