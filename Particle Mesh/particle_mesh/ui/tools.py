"""
What the left button does in the scene, as one table. A new tool is a new row: its command, its key, the help and its place
on the screen follow from that. ui.tool_uses has what each of them does.
"""
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple

from particle_mesh.physics.force_tools import FORCE_TOOLS
from particle_mesh.ui import readouts
from particle_mesh.ui.menus import PICTURE_MENU, MenuGroup
from particle_mesh.ui.session import Session
from particle_mesh.ui.tool_uses import EraseUse, ForceUse, PaintUse, PictureUse, ToolUse


class Outline(NamedTuple):
    """A rectangle around the pointer in the place of a ring."""
    width: float                        # screen pixels
    height: float
    at: tuple[float, float] | None = None       # world units: it stays there instead of following the pointer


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
    size: str | None = "brush_radius"               # the parameter that Ctrl + right drag changes. None: it has no size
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


def _needs_time(session):
    """For a tool that acts on what moves."""
    return "Works while the simulation runs. N goes on by one step" if session.playback.paused else ""


def _pusher(key, label, digit, use, mark, choices=(), ring="accent", help=""):
    """A tool that pushes particles around. key: also of FORCE_TOOLS."""
    row = FORCE_TOOLS[key]
    return Tool(key, label, help or row.help, row.icon, digit, 1, use, params=("brush_radius", "tool_strength"), choices=choices,
                note=_needs_time, ring=ring, mark=mark)


# In the order of their keys
TOOLS: Mapping[str, Tool] = MappingProxyType({tool.key: tool for tool in (
    Tool("paint", "Paint", "A click adds a disk of particles. Hold or drag to spray more", "spray", "1", 0, PaintUse,
         params=("brush_radius", "spawn_velocity", "spawn_density", "spawn_rate"),
         choices=(("spawn_mode",), ("charge.plus", "charge.minus", "charge.mixed")), note=readouts.stamp,
         adds=readouts.brush_count),
    Tool("erase", "Erase", "Remove all particles under the brush. The right button does this with every tool", "erase", "2",
         0, EraseUse, params=("brush_radius",), ring="danger"),
    Tool("picture", "Picture", "A click puts a picture there, made of particles: more of them where it is brighter", "image",
         "3", 0, PictureUse, params=("picture_size", "spawn_density"), choices=(("image.browse",), ("start_turning",)),
         size="picture_size", note=lambda session: session.pictures.status, adds=readouts.picture_count, outline=_picture_outline,
         menu=PICTURE_MENU, title=lambda session: session.pictures.title,
         chosen=lambda session: session.engine.editor.expect_points()),
    Tool("move", "Move view", "Drag the picture. With every other tool: middle drag, or Space and left drag", "hand", "4",
         0, None, size=None, ring=None),
    _pusher("attract", "Attract", "5", lambda session: ForceUse(session, "attract"), lambda session: "in"),
    _pusher("repel", "Repel", "6", lambda session: ForceUse(session, "repel"), lambda session: "out"),
    _pusher("stir", "Swirl", "7", lambda session: ForceUse(session, "stir", 1.0 if session.controls.whirl == "left" else -1.0),
            lambda session: session.controls.whirl, choices=(("whirl.left", "whirl.right"),)),
    _pusher("drag", "Grab", "8", lambda session: ForceUse(session, session.controls.grab), lambda session: "",
            choices=(("grab.drag", "grab.calm"),), ring="hold",
            help="What is under the brush moves with your hand, or comes to rest there"),
)})
# What the right button does, whatever the tool is
ERASER = "erase"
