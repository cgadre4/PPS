"""The tables as the UI kit sees them (ui/adapters.py), and the messages (ui/notices.py)."""
import pytest

from fakes import FakeEngine
from particle_mesh.params import PARAMS
from particle_mesh.physics import registry
from particle_mesh.runtime import bootstrap
from particle_mesh.ui.adapters import ICONS, VARIANTS, CommandAction, ParamValue
from particle_mesh.ui.commands import COMMANDS
from particle_mesh.ui.kit import icons
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.widgets.sliders import Slider
from particle_mesh.ui.notices import Notices
from support import make_session


@pytest.fixture
def session(make_engine):
    return make_session(make_engine(0))


@pytest.mark.parametrize("key", PARAMS)
def test_a_parameter_as_a_value(session, key):
    value, spec = ParamValue(session, key), session.settings.param(key)
    assert (value.label, value.help, value.default, value.zero) == (spec.label, spec.help, spec.default, spec.zero)
    assert value.get() == spec.default and value.text(spec.high) == spec.text(spec.high)
    value.set(value.from_unit(0.3))
    assert session.param(key) == value.get() == spec.from_unit(0.3) and value.to_unit(value.get()) == pytest.approx(0.3)
    value.set(value.parse(f"{spec.high * 10:g}"))
    assert session.param(key) == spec.high
    assert Slider(key, Rect(0, 0, 200, 44), value).tip().title == spec.label


def test_the_spin_is_heat_where_nothing_turns(session):
    """The number stays the same one, and changes only if the user moves the slider."""
    value = ParamValue(session, "spawn_velocity")
    value.set(-1.0)
    assert (value.label, value.get(), value.text(-1.0)) == ("Spin", -1.0, "-1 x orbit") and value.zero == 0.5
    session.set_potential("lennard_jones")
    assert (value.label, value.get(), value.text(value.get())) == ("Heat", 1.0, "1") and value.zero is None
    assert (value.from_unit(0.0), value.from_unit(1.0), value.default) == (0.0, 2.0, 1.0)
    assert session.param("spawn_velocity") == -1.0
    session.set_potential("gravity")
    assert (value.label, value.get()) == ("Spin", -1.0)
    session.set_potential("coulomb")
    value.set(0.5)
    session.set_potential("harmonic")
    assert (value.label, value.get()) == ("Spin", 0.5)


def test_every_variant_belongs_to_a_parameter():
    assert set(VARIANTS) <= set(PARAMS)


def test_a_command_as_an_action(session):
    undo, arrows = CommandAction(session, "undo"), CommandAction(session, "arrows")
    assert (undo.label, undo.icon, undo.shortcut) == ("Undo", "undo", "Ctrl+Z, U")
    assert not undo.enabled() and undo.help == f"Nothing to undo. {COMMANDS['undo'].help}" and not undo.active()
    session.record("something")
    assert undo.enabled() and undo.help == COMMANDS["undo"].help
    undo.run()
    assert not undo.enabled() and CommandAction(session, "redo").enabled()
    assert not arrows.active()
    arrows.run()
    assert arrows.active() and session.view.show_field


def test_every_icon_belongs_to_a_command():
    assert set(ICONS) <= set(COMMANDS) and set(ICONS.values()) <= set(icons.ICONS)
    # What is shown as tiles or as a rail cannot do without
    assert {id_ for id_ in COMMANDS if id_.startswith(("potential.", "tool.", "scene."))} <= set(ICONS)
    assert len({ICONS[f"potential.{key}"] for key in registry.POTENTIALS}) == len(registry.POTENTIALS)


# ---- messages

class Clock:
    now = 0.0

    def __call__(self):
        return self.now


@pytest.fixture
def clock():
    return Clock()


def test_three_messages_are_kept(clock):
    notices = Notices(clock)
    assert notices.current is None and notices.take() == []
    for text in "abcd":
        notices.say(text)
    assert [notice.text for notice in notices.showing] == ["b", "c", "d"] and notices.current.text == "d"
    assert [notice.text for notice in notices.take()] == ["b", "c", "d"] and notices.take() == []
    notices.say("e", "warning", 1.0)
    assert [(notice.text, notice.level) for notice in notices.take()] == [("e", "warning")]
    clock.now = 1.5
    assert [notice.text for notice in notices.showing] == ["c", "d"]
    clock.now = 4.0
    assert notices.current is None and notices.showing == ()


def test_the_same_message_only_stays_longer(clock):
    notices = Notices(clock)
    notices.say("full")
    notices.say("other")
    notices.take()
    clock.now = 3.0
    notices.say("full", seconds=2.0)
    assert [(notice.text, notice.until) for notice in notices.showing] == [("other", 4.0), ("full", 5.0)]
    notices.say("full", seconds=0.5)                    # never shorter
    assert notices.current.until == 5.0 and notices.take() == []
    clock.now = 6.0
    notices.say("full")                                 # it had gone
    assert [notice.text for notice in notices.take()] == ["full"]


def test_a_message_every_frame_is_one(clock):
    """As while the brush is held over a full scene."""
    session = make_session(FakeEngine(), clock=clock)
    taken = []
    for _ in range(100):
        clock.now += 0.1
        session.notices.say("Full")
        taken += session.notices.take()
    assert len(taken) == len(session.notices.showing) == 1


# ---- the banner

@pytest.mark.parametrize("gpu", [True, False])
def test_the_banner_does_not_promise_a_gpu(monkeypatch, capsys, make_engine, gpu):
    import taichi as ti
    monkeypatch.setattr(ti.lang.impl, "current_cfg", lambda: type("Cfg", (), {"arch": ti.vulkan if gpu else ti.cpu}))
    bootstrap.print_status(make_engine(0))
    assert ("GPU Accelerated" in capsys.readouterr().out) == gpu
