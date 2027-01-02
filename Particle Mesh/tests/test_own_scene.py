"""The scene that the user makes himself, and what T brings back of it (ui/own_scene.py)."""
import dataclasses

import pytest
import torch

from fakes import LMB, RMB
from particle_mesh.physics import state_io
from particle_mesh.physics.scene_table import SCENES
from particle_mesh.ui import commands
from particle_mesh.ui.app_ui import AppUi
from particle_mesh.ui.own_scene import TOO_MANY
from support import choose_force, let_it_arrive
from test_tool_uses import Hand, grant, same

FORCES = "springs", "lennard_jones", "gravity"
ONE, OTHER = (0.3, 0.5), (0.6, 0.5)


def arrays(engine):
    return [array[:engine.num_active].clone() for array in engine.particles.arrays]


class Maker(Hand):
    """A hand in a world of this force. `seen`: the particles as each step has found them."""

    def __init__(self, engine):
        super().__init__(engine, "paint")
        self.seen, step = [], engine.step

        def noted(*args, **options):
            self.seen.append(arrays(engine))
            return step(*args, **options)
        engine.step = noted
        self.session.controls.radius, self.session.controls.spawn_density = 50.0, 0.05

    def run(self, command):
        commands.run(self.session, command)
        self.session.finish_change()

    @property
    def says(self):
        return self.session.notices.current.text

    @property
    def own(self):
        return self.engine.scene.own

    @property
    def start(self):
        return self.session.own._start

    def paint(self, at=OTHER):
        self.session.controls.tool = "paint"
        self.frame({LMB}, at, frames=3)
        self.frame((), frames=2)

    def throw(self, at=ONE):
        """Returns the particles as they fly off: after the step that gives a disk its turn, if it turns."""
        self.session.controls.tool = "throw"
        self.drag(4, at, (at[0] + 0.05, at[1]))
        self.seen.clear()
        self.frame((), frames=3)
        return self.seen[1 if self.engine.potential.orbits else 0]

    def wait(self, steps=60):
        for _ in range(steps):
            self.frame(())
            let_it_arrive()


@pytest.fixture
def maker(make_engine):
    def make(force="springs", solver="pm", count=0):
        engine = make_engine(count, solver)
        engine.set_potential(force)
        return Maker(engine)
    return make


@pytest.mark.parametrize("solver", ["pm", "nbody"])
@pytest.mark.parametrize("force", FORCES)
def test_the_same_throw_again_with_another_setting(maker, force, solver):
    """Lay a blob, throw one at it, and see the same throw again with other springs."""
    h = maker(force, solver, count=500)
    key, value = {"springs": ("stickiness", 2.5), "lennard_jones": ("epsilon", 300.0), "gravity": ("gravity", 2.0)}[force]
    h.session.controls.radius = 200.0 if force == "lennard_jones" else 50.0         # one atom is 40 units wide
    h.run("clear")
    h.paint()
    start = h.throw()
    assert h.own and len(start[0]) > 40 and len(start) == (4 if force == "springs" else 3)
    time = h.start.snapshot.sim_time
    h.wait()
    assert not same(arrays(h.engine), start)
    h.session.edits.change(key, value)
    later = arrays(h.engine)
    h.run("restart")
    assert h.says == "Your scene again" and h.session.edited and h.own
    assert same(arrays(h.engine), start) and h.engine.sim_time == time and h.session.param(key) == value
    h.wait(5)
    # Once more, and back: it is an edit like any other
    h.run("restart")
    assert same(arrays(h.engine), start)
    h.run("undo")
    h.run("undo")
    assert same(arrays(h.engine), later) and h.session.param(key) == value
    h.run("redo")
    h.run("redo")
    assert same(arrays(h.engine), start) and h.own


def test_a_stream_and_a_picture_begin_one_too(maker):
    h = maker("gravity")
    h.session.controls.tool, h.session.controls.throw = "throw", "stream"
    h.drag(6, ONE, OTHER)
    assert h.engine.num_active and not h.own        # as long as it pours
    h.frame((), frames=2)
    first = h.own
    assert first
    h.run("clear")
    h.session.record("picture")
    h.engine.editor.add_points((3000.0 + torch.rand(50, 2)).numpy(), wait=True)
    h.frame(())
    assert h.own > first and len(h.start.snapshot.particles.pos) == 50


def test_after_clear_it_comes_back(maker):
    h = maker(count=500)
    h.run("clear")
    assert h.says == "Cleared. T brings the scene back"
    h.paint()
    assert not h.session.notices.showing            # T brings back what has just been painted
    there = h.start.snapshot.particles.pos.clone()
    h.wait(10)
    h.run("clear")
    assert h.says == "Cleared. T brings the scene back" and h.own
    h.run("restart")
    assert torch.equal(arrays(h.engine)[0], there)
    assert h.says == "Your scene again" and not any("Cleared" in notice.text for notice in h.session.notices.showing)
    # What is laid into the empty world is another scene, and there is only one start
    h.run("clear")
    h.paint(ONE)
    h.run("undo")
    h.run("restart")
    assert h.says == "The start of this scene is not kept any more" and h.engine.num_active == 0


def test_cleared_in_the_frame_of_the_release(maker):
    """Before the disk has its speed, which it gets all the same."""
    h = maker("gravity")
    h.frame({LMB}, OTHER)
    h.session.playback.toggle()
    h.session.controls.tool = "throw"
    h.drag(4, ONE, (0.35, 0.5))
    h.frame((), key="c")
    assert h.engine.num_active == 0 and h.own
    h.run("restart")
    pos, vel, _ = arrays(h.engine)
    assert len(pos) > 100 and float((vel - vel.mean(dim=0)).norm(dim=1).mean()) > 0.0


def test_undo_leads_back_to_the_scene_from_the_gallery(maker):
    h = maker("gravity", count=500)
    h.run("restart")
    sheet = arrays(h.engine)
    h.run("clear")
    h.paint()
    assert h.own
    h.run("undo")
    assert not h.own and h.engine.num_active == 0
    h.run("redo")
    assert h.own
    h.run("undo")
    h.run("undo")
    assert not h.own and same(arrays(h.engine), sheet) and h.engine.scene.key == "rectangle"
    h.wait(3)
    h.run("restart")
    assert h.says == "Started again" and same(arrays(h.engine), sheet)


def test_what_is_painted_into_a_scene_is_no_start(maker):
    h = maker("gravity", count=500)
    h.run("restart")
    sheet = arrays(h.engine)
    h.paint()
    assert not h.own and h.engine.num_active > 500
    h.run("restart")
    assert same(arrays(h.engine), sheet) and h.says == "Started again"


def test_keeping_a_moment_of_a_scene(maker):
    h = maker("gravity", count=500)
    h.wait(20)
    h.session.controls.tool = "drag"
    h.frame({LMB}, (0.5, 0.5), frames=2)
    assert h.engine.hand.holds(h.engine)
    h.run("start.keep")
    assert h.says == "Kept. T comes back to this moment" and h.own and not h.engine.hand.holds(h.engine)
    kept, time = arrays(h.engine), h.engine.sim_time
    h.frame((), frames=20)
    h.run("restart")
    assert same(arrays(h.engine), kept) and h.engine.sim_time == time
    # What is added from then on belongs to it; what is erased does not
    h.paint()
    start = h.start.snapshot.particles.pos.clone()
    assert len(start) > 500
    h.frame({RMB}, OTHER, frames=3)
    h.frame(())
    h.run("restart")
    assert torch.equal(arrays(h.engine)[0], start)
    h.session.load_scene("ring", 500)
    assert not h.own and commands.COMMANDS["scene.ring"].active(h.session)
    h.run("clear")
    h.run("start.keep")
    assert h.says == "Keep as start: there are no particles" and not h.own


def test_an_undo_in_the_middle_of_a_stroke_keeps_the_start(maker):
    """What is there then is a later moment, and nothing has been added to it."""
    h = maker()
    h.paint()
    start = h.start
    h.wait(10)
    h.frame({LMB}, ONE, frames=2)
    h.session.undo()
    h.frame((), frames=2)
    assert h.start is start and h.own == start.number
    h.paint(ONE)
    assert h.start is not start and h.own == h.start.number


def test_what_has_been_undone_does_not_come_back(maker):
    """Lay a blob, throw one and miss, undo the throw: T begins with the first blob alone. After a redo it has the throw again."""
    h = maker()
    h.paint()
    h.wait(10)
    one = h.engine.num_active
    h.throw()
    both = h.engine.num_active
    h.run("undo")
    there = arrays(h.engine)
    h.wait(5)
    h.run("restart")
    assert h.says == "Your scene again" and len(there[0]) == one < both and same(arrays(h.engine), there)
    h.throw()
    h.run("undo")
    h.wait(3)
    h.run("redo")
    h.frame(())
    h.run("restart")
    assert h.engine.num_active == both


def test_what_was_erased_is_there_again_after_both_undos(maker):
    """Lay a blob, erase it in part, throw one, and undo the throw and the erasing: T must not begin without that part. So the
    start that an undo leads to has a number of its own."""
    h = maker()
    h.paint()
    whole = h.engine.num_active
    h.frame({RMB}, (OTHER[0] + 40.0 / h.session.camera.width, OTHER[1]), frames=3)
    h.frame((), frames=2)
    h.engine.settle()
    assert 0 < h.engine.num_active < whole
    h.throw()
    h.run("undo")
    h.wait(2)
    h.run("undo")
    h.wait(2)
    h.run("restart")
    assert h.says == "Your scene again" and h.engine.num_active == whole


def test_a_pinned_mass_is_something_added(maker):
    """It is there after T, whether it was pinned before the last disk or after it. Once undone, it stays away."""
    h = maker("gravity")
    h.session.pin(3000.0, 3000.0, 50.0)
    h.frame(())
    assert not h.own                            # without a particle there is no scene
    h.run("undo")
    h.paint()
    h.session.pin(3000.0, 3000.0, 50.0)
    h.wait(3)
    h.run("restart")
    assert len(h.engine.pins.items) == 1 and h.says == "Your scene again"
    h.session.pin(4000.0, 3000.0, 20.0)
    h.wait(3)
    h.run("undo")
    h.run("restart")
    assert [pin.x for pin in h.engine.pins.items] == [3000.0]
    h.session.unpin(3000.0, 3000.0, 10.0)
    h.run("restart")
    assert [pin.x for pin in h.engine.pins.items] == [3000.0]


def test_in_the_middle_of_a_stroke(maker):
    """What has been laid by then belongs to the start, at once and not only the next time."""
    h = maker()
    h.paint()
    h.wait(3)
    first = h.engine.num_active
    h.frame({LMB}, ONE, frames=2)
    h.run("restart")
    now = arrays(h.engine)
    assert len(now[0]) > first and not h.session.end_drag()
    h.frame(())
    h.run("restart")
    assert same(arrays(h.engine), now)


def test_cleared_says_what_brings_it_back(maker):
    """T does not always."""
    h = maker("gravity")
    h.paint()
    h.session.history.budget = 4 * h.engine.particles.nbytes - 1
    h.paint(ONE)
    h.run("clear")
    assert h.says == "Cleared. Ctrl+Z brings it back"
    assert TOO_MANY in commands.COMMANDS["scene.again"].why_not(h.session)
    h = maker("gravity")
    h.paint()
    h.session.set_solver("nbody")
    grant(h)
    h.run("clear")
    assert h.says == "Cleared. Ctrl+Z brings it back"
    h.run("undo")
    assert h.engine.num_active


def test_with_too_many_particles_there_is_none(maker):
    h = maker("gravity")
    h.paint()
    h.session.history.budget = 4 * h.engine.particles.nbytes        # and so a start may have as many as there are
    h.run("start.keep")
    assert h.says.startswith("Kept")
    start = h.start
    h.session.history.budget -= 1
    h.run("start.keep")
    assert h.says == TOO_MANY and h.start is start                  # there is still the one from before
    h.paint(ONE)
    before = arrays(h.engine)
    h.run("restart")
    assert h.says == TOO_MANY and same(arrays(h.engine), before) and h.own


def test_without_undo_there_is_none_either(maker):
    """T starts the scene from the gallery then."""
    h = maker("gravity", count=500)
    h.engine.settings = dataclasses.replace(h.engine.settings, undo_memory_mb=0.0)
    h.session.history.budget = 0
    h.run("clear")
    h.paint()
    assert not h.own
    h.run("start.keep")
    assert "turned off in the configuration file" in h.says
    h.run("restart")
    assert h.engine.num_active == 500


def test_it_goes_on_with_its_own_solver_and_its_own_force(maker):
    h = maker()
    h.paint()
    start = [array.clone() for array in h.start.snapshot.particles.arrays]
    h.session.set_solver("nbody")
    grant(h)
    before = arrays(h.engine)
    h.run("restart")
    assert h.says == "Your scene began with the particle mesh. Choose that solver, then press T"
    assert same(arrays(h.engine), before)
    h.session.set_solver("pm")
    grant(h)
    choose_force(h.session, "gravity")
    h.session.edits.change("gas", "isothermal")
    h.run("restart")
    assert h.engine.potential_type == "springs" and h.engine.pressure_model == "none" and same(arrays(h.engine), start)
    h.run("undo")
    assert h.engine.potential_type == "gravity" and h.engine.pressure_model == "isothermal"
    h.wait(2)


def test_what_the_particles_were_laid_with_comes_back(maker):
    """Their spacing, or they would be torn apart. And the pins."""
    h = maker("gravity")
    h.session.pin(3000.0, 3000.0, 50.0)
    h.paint()
    pins = h.engine.pins.items
    h.session.unpin(3000.0, 3000.0, 10.0)
    h.run("restart")
    assert h.engine.pins.items == pins and len(pins) == 1
    h.run("undo")
    assert h.engine.pins.items == ()
    h = maker()
    h.paint()
    h.run("clear")
    h.session.edits.change("spacing", 30.0)
    h.run("restart")
    assert h.engine.spacing == 12.0 and h.engine.num_active
    h.run("undo")
    assert h.engine.spacing == 30.0


def test_a_file_ends_it(maker, tmp_path):
    h, path = maker("gravity"), str(tmp_path / "scene.npz")
    h.paint()
    state_io.write(state_io.collect(h.engine, {}), path)        # it does not say which scene it was
    h.session.store.open(h.session, path)
    while h.own:
        h.frame(())
        grant(h)
    assert h.says.startswith("scene.npz")


def test_what_the_cards_say(maker):
    h = maker("gravity", count=500)
    action, again = AppUi(h.session).ui.find("scene").action, commands.COMMANDS["scene.again"]
    assert (action.label, action.icon) == (SCENES["rectangle"].label, SCENES["rectangle"].icon)
    h.run("start.keep")
    assert (action.label, action.icon) == ("Your scene", "spray")
    assert not any(commands.COMMANDS[f"scene.{key}"].active(h.session) for key in SCENES)
    assert not again.enabled(h.session) and again.why_not(h.session).startswith("This scene is your own")
