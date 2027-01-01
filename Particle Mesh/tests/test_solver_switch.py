"""Another solver while the program runs: what comes along, how it goes on, and the way back."""
import dataclasses
import gc
import itertools
import weakref

import pytest
import torch

from particle_mesh.physics import engine as engine_module
from particle_mesh.physics.scene_table import SceneChoice, load_scene
from particle_mesh.physics.solver import LABELS, settings_for
from particle_mesh.physics.solver_switch import switch
from particle_mesh.physics.warm_up import steps
from particle_mesh.render.palettes import Palettes
from particle_mesh.settings import SOLVERS
from particle_mesh.ui import commands
from particle_mesh.ui.commands import COMMANDS
from particle_mesh.ui.edits import SECTIONS
from support import DEVICE, TEST_SETTINGS, depths, make_session

DT = 1.0 / 120.0
FEW = {"nbody_initial_particles": 8000}


def look(engine):
    """(median distance from the middle, median speed, middle) of the particles on the mesh."""
    engine.settle()
    pos, vel = engine.pos[:engine.num_active], engine.vel[:engine.num_active]
    middle = pos.mean(dim=0)
    return float((pos - middle).norm(dim=1).median()), float(vel.norm(dim=1).median())


def state(engine):
    n = engine.num_active
    return engine.settings.solver, engine.sim_time, engine.scene, engine.G, engine.pressure_model, *(
        tensor[:n].clone() for tensor in (engine.pos, engine.vel, engine.masses))


def same(one, other):
    return all(torch.equal(a, b) if isinstance(a, torch.Tensor) else a == b for a, b in zip(one, other, strict=True))


def granted(session):
    """The app grants what waits after a frame that says so. Returns what it says then."""
    assert session.pending.waits and "Getting ready" in session.notices.current.text
    session.finish_change()
    assert not session.pending.waits
    return session.notices.current.text


def test_what_came_of_it_takes_the_place_of_what_was_announced(make_engine):
    session = make_session(make_engine(500, "nbody"))
    commands.run(session, "solver.pm")
    assert "Getting ready" in session.notices.current.text
    session.controls.resolution.solver()                # as the app does it
    assert not [notice for notice in session.notices.showing if "Getting ready" in notice.text]


def test_every_solver_has_a_name_and_its_own_settings():
    assert tuple(LABELS) == SOLVERS
    rain = dataclasses.replace(TEST_SETTINGS, start_scene="rain")
    pairs = settings_for(rain, "nbody")
    assert pairs.capacity == rain.nbody_capacity and pairs.param("gravity").default == rain.nbody_sliders["gravity"]
    assert settings_for(rain, "pm") is rain and settings_for(pairs, "pm").param("gravity") == rain.param("gravity")


@pytest.mark.parametrize("key", ["spiral", "springs"])
def test_there_and_back_it_moves_as_it_would_have(make_engine, key):
    """200,000 particles become 8000. The disk is as large and as fast a second later as without."""
    results = []
    for switches in (False, True):
        engine = make_engine(0, **FEW)
        load_scene(engine, SceneChoice(key, 200_000))
        for step in range(150):
            if switches and step == 30:
                outcome = switch(engine, "nbody")
                assert outcome[:3] == (200_000, 8000, "") and engine.num_active == 8000 and not engine.solver.has_field
                assert engine.scene == (key, 8000, 0) and engine.sim_time == pytest.approx(30 * DT)
            if switches and step == 90:
                assert switch(engine, "pm")[:3] == (8000, 8000, "") and engine.num_active == 8000 and engine.solver.has_field
            engine.step(DT)
        results.append(look(engine))
    assert results[1] == pytest.approx(results[0], rel=0.05)


def test_a_part_of_the_particles_is_taken_from_everywhere(make_engine):
    engine = make_engine(100_000, **FEW)
    before = engine.pos[:100_000].clone()
    switch(engine, "nbody")
    kept = engine.pos[:engine.num_active]
    assert len(torch.unique(kept, dim=0)) == len(kept) == 8000
    assert bool((kept[:50, None] == before).all(dim=2).any(dim=1).all())
    assert kept.mean(dim=0).tolist() == pytest.approx(before.mean(dim=0).tolist(), rel=0.02)
    assert kept.std(dim=0).tolist() == pytest.approx(before.std(dim=0).tolist(), rel=0.05)


def test_where_the_strength_ends_it_gets_slower(make_engine):
    engine = make_engine(0, **FEW)
    load_scene(engine, SceneChoice("spiral", 200_000))
    engine.step(DT)
    high = engine.settings.param("gravity").high
    engine.set_param("gravity", high / 4.0)                 # 25 times would be needed for 8000
    speed = float(engine.vel[:200_000].norm(dim=1).median())
    outcome = switch(engine, "nbody")
    assert outcome.done == 8000 and "2.5 times slower" in outcome.reason and engine.G == high
    assert float(engine.vel[:8000].norm(dim=1).median()) == pytest.approx(speed / 2.5, rel=0.03)


def test_one_undo_for_all_of_it(make_engine):
    session = make_session(make_engine(50_000, **FEW))
    engine, view = session.engine, session.view
    engine.step(DT)
    engine.settle()
    session.edits.apply("gas", "isothermal")
    view.show_potential = view.show_field = True
    before = state(engine)
    session.set_solver("nbody")
    said = granted(session)
    assert said.startswith("Exact forces, with 8000 of 50 k particles") and "Gas pressure is off" in said
    assert not view.show_potential and not view.show_field and depths(session.history) == (1, 0)
    after = state(engine)
    assert after[0] == "nbody" and after[3] > before[3] and after[4] == "none"
    session.undo()
    assert granted(session).startswith("Undone: another solver") and same(state(engine), before)
    engine.step(DT)                                         # with the field kernel of this force
    session.undo()
    assert session.notices.current.text == "Nothing to undo"
    session.redo()
    assert granted(session) == "Redone: another solver" and same(state(engine), after)
    engine.step(DT)
    assert bool(torch.isfinite(engine.pos[:engine.num_active]).all())
    session.set_solver("pm")
    assert granted(session) == "Particle mesh, with the 8000 particles of this scene"
    engine.step(DT)
    assert engine.num_active == 8000 and engine.solver.has_field


def test_the_commands(make_engine):
    session = make_session(make_engine(20_000, **FEW))
    mesh, exact = COMMANDS["solver.pm"], COMMANDS["solver.nbody"]
    assert mesh.active(session) and not exact.active(session) and exact.enabled(session)
    commands.run(session, "solver.nbody")
    assert session.notices.current.text.startswith("Getting ready") and mesh.active(session)
    session.finish_change()
    assert exact.active(session) and [n.text for n in session.notices.showing] == ["Exact forces, with 8000 of 20 k particles"]
    commands.run(session, "solver.pm")
    session.finish_change()
    session.load_scene("crystal")
    session.engine.particles.append(torch.rand((30_000, 2), device=DEVICE), torch.zeros((30_000, 2), device=DEVICE),
                                    torch.ones(30_000, dtype=torch.int8, device=DEVICE))
    assert not exact.enabled(session) and "at most 25,000 atoms" in exact.why_not(session)


def test_another_edit_meanwhile_comes_second(make_engine):
    session = make_session(make_engine(20_000, **FEW))
    session.set_solver("nbody")
    session.clear()
    assert session.settings.solver == "nbody" and session.engine.num_active == 0 and depths(session.history) == (2, 0)
    session.undo()
    assert session.engine.num_active == 8000
    session.set_solver("nbody")
    assert not session.pending.waits                        # it is the one in use


def test_a_crystal_comes_as_a_whole_or_not_at_all(make_engine):
    session = make_session(make_engine(0))
    engine = session.engine
    session.load_scene("crystal")
    for _ in range(5):
        engine.step(DT)
    engine.settle()
    positions = engine.pos[:engine.num_active].clone()
    session.set_solver("nbody")
    granted(session)
    assert torch.equal(engine.pos[:engine.num_active], positions) and engine.epsilon == session.edits.read("epsilon")
    session.set_solver("pm")
    granted(session)
    engine.clear()
    engine.particles.append(torch.rand((30_000, 2), device=DEVICE) * 1000.0, torch.zeros((30_000, 2), device=DEVICE),
                            torch.ones(30_000, dtype=torch.int8, device=DEVICE))
    levels = depths(session.history)
    session.set_solver("nbody")
    text = session.notices.current.text
    assert text == "Exact forces: at most 25,000 atoms. The scene \"Crystal and droplet\" has fewer"
    assert engine.num_active == 30_000 and depths(session.history) == levels and not session.pending.waits
    assert switch(engine, "nbody") == (30_000, 0, text, None) and engine.solver.has_field


def test_from_exact_forces_to_a_large_mesh_scene(make_engine):
    """What the arrays of N-body have no room for."""
    session = make_session(make_engine(2000, "nbody", max_particles=1_000_000, **FEW), palettes=Palettes(DEVICE))
    session.set_solver("pm")
    granted(session)
    session.load_scene("rain", 1_000_000)
    engine = session.engine
    engine.step(DT)
    assert engine.num_active == 1_000_000 and engine.pressure.active
    session.set_solver("nbody")
    granted(session)
    session.restart()                                       # that scene has no exact forces
    assert "needs the particle mesh" in session.notices.current.text and engine.num_active == 8000


def test_reset_and_the_sign_follow_the_solver(make_engine):
    session = make_session(make_engine(1000))
    session.set_solver("nbody")
    session.finish_change()
    session.reset_settings()
    assert session.engine.G == TEST_SETTINGS.nbody_sliders["gravity"]
    assert not any(session.edits.differs(section) for section in SECTIONS)


def test_a_solver_that_cannot_be_made(make_engine, monkeypatch):
    session = make_session(make_engine(3000, "nbody"))
    engine = session.engine
    before = state(engine)
    from particle_mesh.physics import engine as module

    def fail(kind, *args):
        if kind == "pm":
            raise torch.OutOfMemoryError("no")
        return make(kind, *args)
    make = module.make_solver
    monkeypatch.setattr(module, "make_solver", fail)
    session.set_solver("pm")
    assert granted(session) == "Not changed. not enough memory"
    assert same(state(engine), before)
    engine.step(DT)
    monkeypatch.undo()
    session.set_solver("pm")
    granted(session)
    session.set_solver("nbody")
    granted(session)
    now = state(engine)
    monkeypatch.setattr(module, "make_solver", fail)
    levels = depths(session.history)
    session.undo()                                          # back to the mesh
    assert granted(session) == "Not undone. not enough memory" and same(state(engine), now)
    assert depths(session.history) == levels


@pytest.mark.skipif(DEVICE.type != "cuda", reason="counts GPU memory")
def test_the_memory_of_the_mesh_is_given_back(make_engine):
    engine = make_engine(100_000, max_particles=4_000_000)
    held = []
    for _ in range(3):
        for kind in ("nbody", "pm"):
            switch(engine, kind)
            engine.step(DT)
            gc.collect()
            held.append(torch.cuda.memory_allocated())
    assert max(held[2::2]) <= held[0] * 1.01 and max(held[3::2]) <= held[1] * 1.01
    assert held[1] - held[0] > 4_000_000 * 2 * 17           # the arrays, and their spare ones


@pytest.mark.parametrize("kind", SOLVERS)
def test_what_is_still_being_prepared_does_not_keep_the_old_solver(make_engine, kind):
    """It can be most of the memory, and the new one is made meanwhile."""
    engine = make_engine(100, kind)
    parts = itertools.chain(steps(engine), ["the picture"])             # as the app has them
    for _ in range(3):
        next(parts)
    old = weakref.ref(engine.solver), weakref.ref(engine.particles)
    seen, make = [], engine_module.make_solver

    def while_the_new_one_is_made(*args):
        seen.append([ref() for ref in old])
        return make(*args)
    gc.disable()
    try:
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(engine_module, "make_solver", while_the_new_one_is_made)
            assert switch(engine, "nbody" if kind == "pm" else "pm").done == 100
    finally:
        gc.enable()
    assert seen == [[None, None]] and list(parts) == ["the picture"]


def test_a_scene_that_the_coming_solver_cannot_show(make_engine):
    """It is refused before anything has happened to the present one."""
    engine = make_engine(3000, **FEW)
    session = make_session(engine, palettes=Palettes(DEVICE))
    session.record("painting")
    session.set_solver("nbody")
    session.load_scene("rain")
    assert engine.solver.key == "nbody" and engine.scene.key == "rectangle" and session.edited
    assert "needs the particle mesh" in session.notices.current.text
    assert session.history._undo[-1].label == "another solver"
