"""
What the left button does in the scene, as one table. A new tool is a new row: its command, its key, the help and its place
on the screen follow from that. ui.canvas_layer calls a tool from press to release; nothing here knows a button.
"""
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple, Protocol

import numpy as np

from particle_mesh.physics.outcome import full
from particle_mesh.physics.strokes import Stroke
from particle_mesh.ui import readouts
from particle_mesh.ui.image_loader import Placement
from particle_mesh.ui.menus import PICTURE_MENU, MenuGroup
from particle_mesh.ui.session import Session


class Spot(NamedTuple):
    """Where the brush is, in the picture that this frame draws."""
    x: float                            # world units
    y: float
    radius: float                       # world units
    screen: tuple[float, float]         # pixels, y down
    screen_radius: float


class Outline(NamedTuple):
    """A rectangle around the pointer in the place of a ring."""
    width: float                        # screen pixels
    height: float
    at: tuple[float, float] | None = None       # world units: it stays there instead of following the pointer


class ToolUse(Protocol):
    """One use of a tool, from press to release: begin(), then move() in every frame, then end() or cancel()."""

    def begin(self, spot: Spot) -> None:
        """The button went down."""

    def move(self, spot: Spot | None, seconds: float) -> None:
        """seconds: since the last call. spot: None while the pointer is over a panel, where the user cannot see what the
        tool does."""

    def end(self) -> None:
        """The button is up."""

    def cancel(self) -> None:
        """Esc, or something is about to replace the particles. What has been done stays."""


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
    outline: Callable[[Session], Outline | None] | None = None      # what there is instead of the ring; it may be nothing now
    menu: tuple[MenuGroup, ...] = ()                # what it can be used with...
    title: Callable[[Session], str] = lambda session: ""            # ...and which of that is chosen
    chosen: Callable[[Session], None] = lambda session: None        # called when the user takes it
    enabled: Callable[[Session], bool] = lambda session: True
    refusal: str = "Not possible now"


class PaintUse:
    """One disk at once, and more while the button is held (physics.strokes)."""

    def __init__(self, session: Session):
        self._session = session
        self._stroke = None
        self._recorded = False          # the history has the state from before
        self._away = False              # the brush was over a panel in the last frame

    def begin(self, spot: Spot) -> None:
        self._record(spot)
        controls = self._session.controls
        count = max(1, int(math.pi * spot.screen_radius ** 2 * controls.spawn_density))
        self._stroke = Stroke(self._session.engine, spot.radius, count, controls.spawn_vel, controls.brush_charge,
                              controls.spawn_rate)
        outcome = self._stroke.begin(spot.x, spot.y)
        self._session.tell(outcome)
        self._session.watch(outcome)

    def move(self, spot: Spot | None, seconds: float) -> None:
        if spot is not None:
            self._record(spot)
            if self._away:
                self._stroke.lift(spot.x, spot.y)
            self._stroke.radius = spot.radius
            self._session.tell(self._stroke.spray(spot.x, spot.y, seconds))
        self._away = spot is None

    def end(self) -> None:
        self._stroke.end()

    cancel = end

    def _record(self, spot):
        """Beside the mesh and without any room nothing comes of it, and levels that change nothing would push the others
        out of the history."""
        if not self._recorded and _reaches(self._session, spot) and self._session.engine.editor.free_slots(1):
            self._recorded = True
            self._session.record("paint")


class EraseUse:
    """Everything under the brush."""

    def __init__(self, session: Session):
        self._session = session
        self._recorded = False

    def begin(self, spot: Spot) -> None:
        self.move(spot, 0.0)

    def move(self, spot: Spot | None, seconds: float) -> None:
        if spot is None:
            return
        engine = self._session.engine
        if not self._recorded and engine.num_active > 0 and _reaches(self._session, spot):
            self._recorded = True
            self._session.record("erase")
        self._session.tell(engine.editor.remove_particles(spot.x, spot.y, spot.radius))
        self._session.conservation.edited()

    def end(self) -> None:
        self._session.engine.editor.end_erasing()

    cancel = end


class PictureUse:
    """A click puts the picture there. Without one it asks for one."""

    def __init__(self, session: Session):
        self._session = session
        self._asks = False

    def begin(self, spot: Spot) -> None:
        session, pictures = self._session, self._session.pictures
        engine = session.engine
        if pictures.loader.opening is not None:
            session.notices.say(pictures.status, "warning")
        elif pictures.image is None:
            self._asks = True
        elif engine.editor.is_full:
            session.notices.say(full(engine.num_active, engine.capacity()), "warning")
        else:
            pictures.place(Placement((spot.x, spot.y), readouts.picture_size(session), session.camera.zoom,
                                     session.param("spawn_density"), (engine.universe_w, engine.universe_h),
                                     int(np.random.randint(1 << 31)), session.controls.start_turning,
                                     engine.editor.new_lattice() if engine.potential.crowded else None), session.notices)

    def move(self, spot: Spot | None, seconds: float) -> None:
        pass

    def end(self) -> None:
        if self._asks:                  # not before: the window of the dialog would never see the button come up
            self._session.pictures.choose(None)

    def cancel(self) -> None:
        pass


def _picture_outline(session):
    """Of the picture that a click would place, or of the one that is on its way, where that will be."""
    if placement := session.pictures.placement:
        larger = session.camera.zoom / placement.zoom
        return Outline(placement.size[0] * larger, placement.size[1] * larger, placement.centre)
    size = readouts.picture_size(session)
    return size and Outline(*size)


def _reaches(session, spot):
    """Whether the brush is over the mesh at all: otherwise there is nothing to do, and so nothing to undo."""
    return session.engine.particles.reaches_mesh(spot.x, spot.y, spot.radius)


# In the order of their keys. 5 to 9 are kept for tools that push particles around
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
)})
# What the right button does, whatever the tool is
ERASER = "erase"
