"""The table of tools (ui/tools.py), and what the canvas makes of it: test_controls.py has the mouse, test_history.py and
test_strokes.py what the brushes do to the particles."""
import pytest

from fakes import CTRL, LMB, MMB, PANEL, RMB, SCENE, FakeClock, FakeEngine, FakeHook, H, Hands, ToolNotes, W
from particle_mesh.params import PARAMS
from particle_mesh.physics.registry import POTENTIALS
from particle_mesh.render.ring import Ring
from particle_mesh.ui import commands, keymap, tools
from particle_mesh.ui.adapters import ParamValue
from particle_mesh.ui.canvas_layer import RING_COLORS
from particle_mesh.ui.kit.events import KeyPress, Wheel
from particle_mesh.ui.kit.icons import ICONS
from particle_mesh.ui.tools import ERASER, TOOLS, Tool, amount_of
from support import make_session


def test_every_tool_is_complete():
    for key, tool in TOOLS.items():
        assert tool.key == key and tool.label and tool.help and tool.icon in ICONS and tool.digit.isdigit(), key
        assert set(tool.params) <= set(PARAMS) and (tool.size is None or tool.size in PARAMS), key
        assert {id_ for group in tool.choices for id_ in group} <= set(commands.COMMANDS), key
    assert len({tool.digit for tool in TOOLS.values()}) == len(TOOLS) and TOOLS[ERASER].use is not None


def test_a_new_row_is_all_it_takes(monkeypatch):
    """A command, a key, a line of the help, and it is told what happens."""
    glue = Tool("glue", "Glue", "Sticks", "disk", "9", 1, lambda session: None, size="spawn_rate", ring="danger")
    monkeypatch.setattr(tools, "TOOLS", {**TOOLS, "glue": glue})
    monkeypatch.setattr(commands, "COMMANDS", commands.build())
    monkeypatch.setattr(keymap, "KEYMAP", keymap.build())
    assert ("9", "Glue") in keymap.help_groups()["Tools"] and commands.COMMANDS["tool.glue"].help == "Sticks"
    session, hook = make_session(FakeEngine()), FakeHook()
    hands = Hands(session, hook, ToolNotes(tools.TOOLS))
    hands.frame((), PANEL)

    def frame(*held, key=None, cursor=SCENE):
        hook.keys = [KeyPress(key)] if key else []
        return hands.frame(held, cursor).calls
    assert frame(LMB) == [("paint", "begin")] and frame(LMB, key="9") == [("paint", "move")]    # a drag keeps its tool
    assert frame() == [("paint", "end")] and session.controls.tool == "glue" and hands.canvas.ring.color == RING_COLORS["danger"]
    assert [frame(LMB), frame(LMB), frame()] == [[("glue", "begin")], [("glue", "move")], [("glue", "end")]]
    assert frame(LMB) and frame(LMB, key="escape") == [("glue", "cancel")]
    frame()
    assert frame(RMB) == [("erase", "begin")] and frame() == [("erase", "end")]
    rate, radius = session.param("spawn_rate"), session.controls.radius
    frame(CTRL, RMB)
    frame(CTRL, RMB, cursor=(0.5, 0.6))
    assert session.param("spawn_rate") > rate and session.controls.radius == radius
    assert hands.canvas.ring.radius == session.param("spawn_rate")


def test_the_view_can_be_a_tool(rig):
    """For a mouse without a middle button. It pans like one, also over the panel; it has no size and no ring."""
    camera, canvas = rig.camera, rig.hands.canvas
    commands.run(rig.session, "tool.move")
    where = []
    for button in (LMB, MMB):
        rig.frame()
        camera.cam_x, camera.cam_y = 3000.0, 3000.0
        assert not any(rig.frame(held={button}, cursor=at).calls for at in (SCENE, (0.3, 0.6), PANEL))
        where.append((camera.cam_x, camera.cam_y))
        assert canvas.ring is None
    assert where[0] == where[1] == pytest.approx((3000.0 + 0.4 * W / camera.zoom, 3000.0))
    rig.frame()
    radius = rig.controls.radius
    rig.frame(held={CTRL, RMB}, cursor=SCENE)
    rig.frame(held={CTRL, RMB}, cursor=(0.5, 0.7))
    assert rig.controls.radius == radius and canvas.ring is None
    rig.frame()
    assert rig.frame(held={RMB}).erase and canvas.ring == Ring(canvas.ring.centre, radius, RING_COLORS["danger"])
    zoom = camera.zoom
    rig.frame()
    rig.frame(held={CTRL, LMB}, cursor=SCENE)
    rig.frame(held={CTRL, LMB}, cursor=(0.5, 0.6))
    assert camera.zoom > zoom


def test_the_ring_says_what_the_left_button_does(rig):
    rig.frame()
    rig.frame(cursor=(0.7, 0.2))
    ring = rig.hands.canvas.ring
    assert ring.color == RING_COLORS["accent"] and ring.centre == pytest.approx((0.7 * W, 0.8 * H))          # from above
    commands.run(rig.session, "tool.erase")
    assert rig.session.notices.current is None              # the panel shows it
    rig.frame()
    assert rig.hands.canvas.ring.color == RING_COLORS["danger"] and rig.frame(held={LMB}).erase


def test_without_the_panel_a_tool_says_its_name(rig):
    rig.controls.ui_open = False
    commands.run(rig.session, "tool.move")
    assert rig.session.notices.current.text == "Move view"


def test_a_tool_that_cannot_be_used_says_why(rig, monkeypatch):
    tool = Tool("no", "No", "Never", "disk", "9", 1, None, enabled=lambda session: False, refusal="Never works")
    monkeypatch.setattr(tools, "TOOLS", {"no": tool})
    monkeypatch.setattr(commands, "COMMANDS", commands.build())
    commands.run(rig.session, "tool.no")
    assert rig.controls.tool == "paint" and rig.session.notices.current.text == "Tool: no: never works"


@pytest.mark.parametrize("tool", ["paint", "throw"])
@pytest.mark.parametrize("force", POTENTIALS)
@pytest.mark.parametrize("count", [0, 500], ids=["empty", "full"])
def test_ctrl_and_the_wheel_change_something_with_every_force(make_engine, force, tool, count):
    """With atoms and springs it only said why it did nothing. Heat goes down to 0, and up again from there."""
    engine, hook, clock = make_engine(count), FakeHook(), FakeClock()
    engine.set_potential(force)
    session = make_session(engine, clock=clock)
    session.controls.tool = tool
    hands, key = Hands(session, hook, clock=clock), amount_of(session, TOOLS[tool])
    hands.frame((), SCENE)
    spec = ParamValue(session, key).spec

    def turn(notches):
        hook.wheel = Wheel(ctrl=notches)
        hands.frame({CTRL}, SCENE)
        said = hands.canvas.tag[0]
        assert said.startswith(f"{spec.label} {spec.text(session.param(key))}")
        assert ("particle" in said) == (key in TOOLS[tool].params)
        return session.param(key)
    assert key == {"lennard_jones": "spawn_velocity", "springs": "stiffness" if count else "spacing"}.get(force, "spawn_density")
    before = session.param(key)
    less, more = turn(-1.0), turn(2.0)
    assert less != before != more and less != more
    if key == "spawn_velocity":
        assert before - less == pytest.approx(0.1) and turn(-99.0) == 0.0 and turn(1.0) == pytest.approx(0.1)


def test_painting_pauses_over_the_panel(make_engine):
    """And goes on where the brush comes back, not along the way it took meanwhile."""
    session = make_session(make_engine(0))
    engine, hands = session.engine, Hands(session)
    left = session.camera.screen_to_world(0.4 * session.camera.width, 0.0)[0]

    def painted(*places):
        before = engine.num_active
        for at in places:
            hands.frame({LMB}, at)
        return engine.num_active - before
    assert painted((0.5, 0.5), (0.8, 0.5), (0.9, 0.5)) > 0
    assert painted(PANEL, (0.1, 0.6), PANEL) == 0
    first = engine.num_active
    assert painted((0.9, 0.5), (0.9, 0.6)) > 0
    assert float(engine.pos[first:engine.num_active, 0].min()) > left
    session.undo()
    session.undo()                                          # all of it was one use
    assert engine.num_active == 0 and session.notices.current.text == "Nothing to undo"
