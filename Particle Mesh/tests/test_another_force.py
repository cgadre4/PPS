"""Another force law in the app: its field is built in stages, a stage per frame, before it acts (Session._with_force)."""
import gc
import weakref

import pytest
import torch

from particle_mesh.physics.kernel_build import STAGES
from particle_mesh.ui import commands
from support import FIELD_FORCES, depths, make_session


@pytest.fixture
def session(make_engine):
    session = make_session(make_engine(1000))
    session.engine.precompute_kernel()
    return session


def frame(session):
    session.look_for_answers()
    session.engine.step(1e-5)


def frames_until(session, kind):
    """How many frames it takes until this force acts."""
    for count in range(3 * STAGES):
        if session.engine.potential_type == kind:
            return count
        frame(session)
    raise AssertionError(f"{kind} never acts")


def test_the_old_force_acts_until_the_new_one_is_ready(session):
    """A new kernel within the frame of the click took 17 to 24 ms on the desktop's mesh."""
    engine = session.engine
    version = engine.solver.kernel_version
    commands.run(session, "potential.coulomb")
    assert commands.COMMANDS["potential.coulomb"].active(session) and not commands.COMMANDS["potential.gravity"].active(session)
    for _ in range(STAGES - 1):
        frame(session)
        assert engine.potential_type == "gravity" and engine.solver.kernel_version == version
        assert depths(session.history) == (0, 0) and bool((engine.masses[:1000] == 1).all())
    frame(session)
    assert engine.potential_type == "coulomb" and engine.solver.kernel_version == version + 1
    assert depths(session.history) == (1, 0) and bool((engine.masses[:1000] == -1).any())
    for _ in range(STAGES):
        frame(session)
    assert engine.solver.kernel_version == version + 1


@pytest.mark.parametrize("kind", [kind for kind in FIELD_FORCES if kind != "gravity"])
def test_its_field_is_the_same_as_one_built_at_once(session, make_engine, kind):
    session.set_potential(kind)
    frames_until(session, kind)
    at_once = make_engine(1000)
    at_once.set_potential(kind)
    at_once.precompute_kernel()
    solvers = session.engine.solver, at_once.solver
    assert torch.equal(*(solver.convolution._kernel for solver in solvers))
    assert solvers[0].kernel_params == solvers[1].kernel_params


def test_undo_and_redo_of_it_are_built_in_stages_too(session):
    session.set_potential("lennard_jones")
    frames_until(session, "lennard_jones")
    session.undo()
    assert session.engine.potential_type == "lennard_jones" and frames_until(session, "gravity") == STAGES
    assert depths(session.history) == (0, 1) and session.notices.current.text.startswith("Undone: another force")
    session.redo()
    assert session.engine.potential_type == "gravity" and frames_until(session, "lennard_jones") == STAGES
    assert depths(session.history) == (1, 0)


def test_the_last_choice_counts(session):
    session.set_potential("coulomb")
    frame(session)
    session.set_potential("lennard_jones")
    assert session.force == "lennard_jones" and frames_until(session, "lennard_jones") == STAGES
    assert depths(session.history) == (1, 0)
    # The one that acts: nothing happens, and its own field follows the sliders again
    session.set_potential("coulomb")
    frame(session)
    session.set_potential("lennard_jones")
    for _ in range(STAGES + 1):
        frame(session)
    assert session.engine.potential_type == session.force == "lennard_jones" and depths(session.history) == (1, 0)
    assert session.engine.solver._other is None


@pytest.mark.parametrize("command", ["clear", "restart"])
def test_an_edit_meanwhile_comes_after_it(session, command):
    """They happen in the order in which the user asked for them."""
    session.set_potential("coulomb")
    frame(session)
    commands.run(session, command)
    assert session.engine.potential_type == "coulomb" and depths(session.history) == (2, 0)
    assert session.history.undo().label == command and session.engine.num_active == 1000


def test_undo_and_redo_reach_what_has_not_happened_yet(session):
    """Nobody can press Ctrl+Z so quickly that there is nothing to undo."""
    session.set_potential("coulomb")
    frame(session)
    commands.run(session, "undo")
    for _ in range(STAGES):
        frame(session)
    assert session.engine.potential_type == session.force == "gravity" and depths(session.history) == (0, 0)
    assert session.notices.current.text == "Undone: another force"
    session.set_potential("coulomb")
    frames_until(session, "coulomb")
    commands.run(session, "undo")
    commands.run(session, "redo")
    frames_until(session, "coulomb")
    assert depths(session.history) == (1, 0) and session.notices.current.text.startswith("Redone")


def test_a_changed_shape_meanwhile_counts(session):
    """The kernel that was begun is of no use then."""
    engine = session.engine
    session.set_potential("lennard_jones")
    frame(session)
    engine.set_param("softening_length", 7.0)
    assert frames_until(session, "lennard_jones") == STAGES
    assert engine.solver.kernel_params == engine.potential.shape(engine.force_params)


def test_a_field_that_is_not_wanted_any_more_is_gone_at_once(session):
    """With its grids, 0.5 GB on the desktop's mesh."""
    gc.disable()
    try:
        for end in (lambda: session.set_potential("lennard_jones"), lambda: session.engine.set_potential("gravity")):
            session.set_potential("coulomb")
            frame(session)
            build = weakref.ref(session.engine.solver._other)
            assert build() is not None
            end()
            frame(session)
            assert build() is None
            session.finish_change()
    finally:
        gc.enable()


def test_without_a_field_it_acts_at_once(make_engine):
    session = make_session(make_engine(10, "nbody"))
    session.set_potential("coulomb")
    assert session.engine.potential_type == "coulomb" and depths(session.history) == (1, 0)
    session.undo()
    assert session.engine.potential_type == "gravity"
