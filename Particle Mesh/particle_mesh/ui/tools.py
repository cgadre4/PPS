"""
What the left button does in the scene, as one table. A new tool is a new row: its command, its key, the help and its place
on the screen follow from that. ui.tool_uses has what each of them does.
"""
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

from particle_mesh.physics.emitters import SHAPES, half_length
from particle_mesh.physics.force_tools import FORCE_TOOLS
from particle_mesh.render.pins import mark_radius
from particle_mesh.ui import brush, readouts
from particle_mesh.ui.menus import PICTURE_MENU, MenuGroup
from particle_mesh.ui.session import Session
from particle_mesh.ui.tool_uses import EraseUse, ForceUse, HoldUse, PaintUse, PictureUse, PinUse, ThrowUse, ToolUse


class Outline(NamedTuple):
    """What is drawn around the pointer in the place of a circle as large as the brush."""
    width: float                        # screen pixels
    height: float                       # 0: a circle of this width. Else a rectangle
    at: tuple[float, float] | None = None       # world units: it stays there instead of following the pointer
    angle: float = 0.0                  # of a rectangle, radians counterclockwise
    hole: float = 0.0                   # radius of a second circle inside


@dataclass(frozen=True)
class Tool:
    key: str
    label: str
    help: str
    icon: str                                       # of ui.kit.icons
    digit: str                                      # the key that chooses it
    group: int                                      # those of one group stand together
    use: Callable[[Session], ToolUse] | None        # None: the left button moves the view
    params: tuple[str, ...] = ()                    # rows of params.PARAMS that belong to it
    choices: tuple[tuple[str, ...], ...] = ()       # groups of commands that belong to it, each a choice or a switch
    leads: int = 0                                  # so many of the choices stand before the parameters
    size: str | None = "brush_radius"               # the parameter that Shift + wheel and Ctrl + right drag change, if any
    amount: str | None = None                       # the one that Ctrl + wheel changes: its density or its strength
    note: Callable[[Session], str] = lambda session: ""     # what to know about it now, in a sentence
    adds: Callable[[Session], str] | None = None    # how many particles one use adds. None: it adds none
    ring: str | None = "accent"                     # the colour role of the ring around the pointer. None: there is none
    mark: Callable[[Session], str] = lambda session: ""     # what the ring has besides (render.ring.MARKS)
    outline: Callable[[Session], Outline | None] | None = None      # what there is instead of the ring; it may be nothing now
    menu: tuple[MenuGroup, ...] = ()                # what it can be used with...
    title: Callable[[Session], str] = lambda session: ""            # ...and which of that is chosen
    chosen: Callable[[Session], None] = lambda session: None        # called when the user takes it
    enabled: Callable[[Session], bool] = lambda session: True
    refusal: str = "Not possible now"


def _picture_outline(session):
    """Of the picture that a click would place, or of the one that is on its way, where that will be."""
    if placement := session.pictures.placement:
        larger = session.camera.zoom / placement.zoom
        return Outline(placement.size[0] * larger, placement.size[1] * larger, placement.centre)
    size = readouts.picture_size(session)
    return size and Outline(*size)


def _shape_outline(session):
    """Of the stamp that the brush would add, or of the nozzle."""
    controls, shape = session.controls, brush.shape(session)
    across = 2.0 * controls.radius * (brush.MOUTH if brush.has_nozzle(session) else 1.0)
    if shape.half_width == 0.0:
        return Outline(across, 0.0, hole=shape.hole * controls.radius)
    return Outline(across * half_length(shape.half_width), across * shape.half_width, angle=math.radians(controls.brush_angle))


def amount_of(session: Session, tool: Tool) -> str | None:
    """Tool.amount under the present force. What lies on a lattice is as dense as its spacing says: that of springs is for an
    empty world, and with some there the wheel changes how stiff they are. That of atoms follows from their size, so it changes
    their heat."""
    engine, throws = session.engine, "spawn_velocity" in tool.params
    if tool.amount != "spawn_density" or not engine.potential.lattice:
        return tool.amount
    if engine.potential.near:
        return "stiffness" if throws and engine.live_count else "spacing"
    return "spawn_velocity" if throws else tool.amount


def _throw_note(session):
    return _needs_time(session) if brush.pours(session) else readouts.stamp(session)


def _needs_time(session):
    """For a tool that acts on what moves."""
    return "Works while the simulation runs. N goes on by one step" if session.playback.paused else ""


def _grab_note(session):
    if session.controls.grab != "hold":
        return _needs_time(session)
    if not session.engine.potential.near:
        return ""
    return "Paused: what you hold follows your hand when the time goes on" if session.playback.paused else \
        "Pull slowly to take a whole blob along, quickly to tear a piece off"


def _grab(session):
    return HoldUse(session) if session.controls.grab == "hold" else ForceUse(session, session.controls.grab)


def _pusher(key, label, digit, use, mark, choices=(), ring="accent", help="",
            note=_needs_time):
    """A tool that pushes particles around. key: also of FORCE_TOOLS."""
    row = FORCE_TOOLS[key]
    return Tool(key, label, help or row.help, row.icon, digit, 1, use, params=("brush_radius", "tool_strength"), choices=choices,
                note=note, ring=ring, mark=mark, amount="tool_strength")


_SHAPES = tuple(f"shape.{key}" for key in SHAPES)
CHARGES = "charge.plus", "charge.minus", "charge.mixed"

# In the order of their keys
TOOLS: Mapping[str, Tool] = MappingProxyType({tool.key: tool for tool in (
    Tool("paint", "Paint", "A click adds a disk of particles, or another shape. Hold or drag to spray more", "spray", "1", 0,
         PaintUse, params=("brush_radius", "brush_angle", "spawn_velocity", "spawn_density", "spawn_rate"),
         choices=(_SHAPES, ("paint.spray", "paint.stamp"), ("spawn_mode",), CHARGES), leads=1, note=readouts.stamp,
         adds=readouts.brush_count, outline=_shape_outline, amount="spawn_density"),
    Tool("erase", "Erase", "Remove all particles under the brush. The right button does this with every tool", "erase", "2",
         0, EraseUse, params=("brush_radius",), ring="danger"),
    Tool("picture", "Picture", "A click puts a picture there, made of particles: more of them where it is brighter", "image",
         "3", 0, PictureUse, params=("picture_size", "spawn_density"), choices=(("image.browse",), ("start_turning",)),
         size="picture_size", amount="spawn_density", note=lambda session: session.pictures.status,
         adds=readouts.picture_count, outline=_picture_outline,
         menu=PICTURE_MENU, title=lambda session: session.pictures.title,
         chosen=lambda session: session.engine.editor.expect_points()),
    Tool("move", "Move view", "Drag the picture. With every other tool: middle drag, or Space and left drag", "hand", "4",
         0, None, size=None, ring=None),
    _pusher("attract", "Attract", "5", lambda session: ForceUse(session, "attract"), lambda session: "in"),
    _pusher("repel", "Repel", "6", lambda session: ForceUse(session, "repel"), lambda session: "out"),
    _pusher("stir", "Swirl", "7", lambda session: ForceUse(session, "stir", 1.0 if session.controls.whirl == "left" else -1.0),
            lambda session: session.controls.whirl, choices=(("whirl.left", "whirl.right"),)),
    _pusher("drag", "Grab", "8", _grab, lambda session: "",
            choices=(("grab.hold", "grab.drag", "grab.calm"), ("let_go.on", "let_go.rest", "let_go.fly")), ring="hold",
            help="Hold what is in the circle and carry it along, sweep it with your hand, or calm it down",
            note=_grab_note),
    Tool("throw", "Throw", "Drag and let go: a disk or another shape flies off that way, the faster the longer the drag. Or hold "
         "to pour a stream", "throw", "9", 2, ThrowUse,
         params=("brush_radius", "brush_angle", "spawn_velocity", "spawn_density", "spawn_rate"),
         choices=(("throw.once", "throw.stream"), _SHAPES, CHARGES), leads=2, note=_throw_note, adds=readouts.brush_count,
         outline=_shape_outline, amount="spawn_density"),
    Tool("pin", "Pin", "A click pins a heavy mass there, which pulls and never moves. A click on a pin removes it", "pin", "0", 2,
         PinUse, params=("pin_mass",), choices=(CHARGES,), size="pin_mass", note=brush.pin_note,
         mark=lambda session: "minus" if brush.pin_mass(session) < 0.0 else "plus",
         outline=lambda session: Outline(2.0 * mark_radius(session.camera.height), 0.0),
         enabled=lambda session: not session.engine.potential.lattice, refusal="Pins need a force with a long range"),
)})
# What the right button does, whatever the tool is
ERASER = "erase"
