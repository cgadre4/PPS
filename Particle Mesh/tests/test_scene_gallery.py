"""
The gallery of scenes: the pictures in it, the numbers of particles to choose from and what each tile says, and the scene that
is offered with a force.
"""
import numpy as np
import pytest

from particle_mesh.physics import scene_table
from particle_mesh.physics.scene_table import COUNTS, SCENES, counts_on_offer
from particle_mesh.render.palettes import Palettes
from particle_mesh.ui import commands
from particle_mesh.ui.screens.gallery import count_choices, memory, note
from particle_mesh.ui.screens.scene_pictures import ATOMS, DRAWINGS, GROUND, picture
from support import choose_force, make_session


@pytest.fixture
def session(make_engine):
    engine = make_engine(0, solver="nbody")
    return make_session(engine, palettes=Palettes(engine.device))


@pytest.fixture
def mesh(make_engine, monkeypatch):
    """Of a small mesh, for which these are many particles."""
    monkeypatch.setattr(scene_table, "COUNTS", {"pm": (2_000, 5_000), "nbody": COUNTS["nbody"]})
    return make_session(make_engine(0))


# ---- the pictures

def test_every_scene_has_a_picture():
    assert set(DRAWINGS) == set(SCENES) and set(ATOMS) <= set(SCENES)


@pytest.mark.parametrize("size", [(96, 54), (168, 94), (269, 151)])
def test_the_pictures_can_be_told_apart(size):
    pictures = {key: picture(key, *size) for key in SCENES}
    for key, image in pictures.items():
        assert image.shape == (size[1], size[0], 3) and image.dtype == np.uint8
        lit = np.abs(image - GROUND).max(axis=2) > 40
        assert 0.04 < lit.mean() < 0.8 and image.max() > 200, f"{key}: {lit.mean():.2f} of it is lit"
    small = [image.astype(float) for image in pictures.values()]
    assert min(np.abs(a - b).mean() for i, a in enumerate(small) for b in small[:i]) > 5.0


def test_a_picture_is_always_the_same():
    first = picture("rectangle", 96, 54)
    picture.cache_clear()
    assert np.array_equal(first, picture("rectangle", 96, 54))


def test_a_scene_without_colours_of_its_own_gets_those_of_the_user(session):
    """And not what another scene left behind."""
    def now():
        return session.edits.read("palette")
    usual = now()
    session.load_scene("spiral")
    assert now() == SCENES["spiral"].palette != usual and SCENES["ring"].palette is None
    session.load_scene("ring")
    assert now() == usual
    session.edits.change("palette", "Ice")
    session.load_scene("spiral")
    session.load_scene("springs")
    session.load_scene("ring")
    assert now() == "Ice"
    session.undo()
    session.finish_change()             # the springs are compiled first
    assert now() == SCENES["springs"].palette
    session.load_scene("collapse")
    assert now() == "Ice"


# ---- how many particles

def chosen(session):
    return [action.id for action in count_choices(session) if action.active()]


def test_what_suits_a_scene_comes_first(session):
    choices = count_choices(session)
    assert [choice.label for choice in choices] == ["Suggested", "2000", "4000", "8000", "16 k", "25 k"]
    assert chosen(session) == ["count.0"]
    session.load_scene("spiral")
    assert session.engine.num_active == SCENES["spiral"].nbody_count
    choices[1].run()
    assert chosen(session) == ["count.2000"] and session.engine.num_active == SCENES["spiral"].nbody_count     # only the next one
    session.load_scene("ring")
    assert session.engine.num_active == 2000
    assert session.edits.reset() and chosen(session) == ["count.0"]


def test_the_present_scene_again_with_another_number(session):
    session.load_scene("collapse", seed=5)
    assert not commands.COMMANDS["scene.again"].enabled(session)
    count_choices(session)[2].run()
    commands.run(session, "scene.again")
    assert session.engine.scene == ("collapse", 4000, 5, 0) and not commands.COMMANDS["scene.again"].enabled(session)


def test_atoms_have_a_number_of_their_own(session):
    count_choices(session)[1].run()
    session.load_scene("crystal")
    assert session.engine.num_active == 4000 and not session.notices.showing
    assert note(session, SCENES["crystal"]) == "4,000 atoms" and note(session, SCENES["spiral"]) == "2000"
    assert note(session, SCENES["rain"]) == ""                  # which needs the mesh, and its tile says so


def test_a_number_that_the_solver_does_not_offer(mesh):
    """It was chosen for the other one."""
    mesh.controls.scene_count = 25_000
    assert chosen(mesh) == ["count.0"]
    assert mesh.scene_count("spiral") == scene_table.suggested_count(mesh.engine, SCENES["spiral"])


def test_what_a_number_means(mesh):
    capacity, budget = mesh.engine.capacity(), mesh.history.budget
    assert "suit" in memory(mesh)
    mesh.controls.scene_count = 5_000
    assert memory(mesh).startswith("5000: ") and memory(mesh).endswith("per undo step, 20 steps")
    assert note(mesh, SCENES["rain"]) == "better from 4 M" and note(mesh, SCENES["crystal"]).endswith("atoms")
    mesh.history.budget = mesh.engine.particles.bytes_of(5_000)
    assert memory(mesh).endswith(", 1 step")
    mesh.history.budget -= 1
    assert memory(mesh).endswith(", no steps")
    mesh.history.budget = budget
    scene_table.COUNTS["pm"] = (capacity,)
    mesh.controls.scene_count = capacity
    assert counts_on_offer(mesh.engine.solver) == (capacity,) and memory(mesh).endswith("until something is erased")


def test_a_surprise_is_another_scene_each_time(session):
    for _ in range(20):
        before = session.engine.scene
        commands.run(session, "scene.surprise")
        session.finish_change()                 # the first one with springs is not there at once
        assert session.engine.scene.key not in (before.key, "rain") and session.engine.scene.seed != before.seed


def test_a_scene_closes_the_gallery(session):
    commands.run(session, "scene.gallery")
    assert session.controls.page == "gallery"
    session.load_scene("rain")
    assert session.controls.page == "gallery", "it was refused"
    session.load_scene("ring")
    assert session.controls.page == ""


# ---- the scene for a force

def test_a_scene_is_offered_for_atoms_and_charges(session):
    def offers():
        return [notice for notice in session.notices.showing if notice.action]
    session.load_scene("charges")
    choose_force(session, "gravity")
    assert offers() == []                                       # any scene will do
    session.load_scene("two_disks")
    choose_force(session, "coulomb")
    assert [(offer.text, offer.action) for offer in offers()] == [
        ("The scene Charges mix suits Coulomb best", ("Load it", "scene.charges"))]
    choose_force(session, "lennard_jones")
    offer, = offers()
    assert offer.action == ("Load it", "scene.crystal")
    commands.run(session, offer.action[1])
    assert offers() == [] and session.engine.potential_type == "lennard_jones"
    session.load_scene("plasma")
    choose_force(session, "gravity")
    choose_force(session, "coulomb")
    assert offers() == []                                       # it was made for this
