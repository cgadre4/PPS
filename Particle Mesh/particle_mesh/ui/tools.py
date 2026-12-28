"""
What the left button does in the scene, as one table. A new tool is a new row: its command, its key, the help and its place
on the screen follow from that. ui.canvas_layer calls a tool from press to release; nothing here knows a button.
"""
import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import NamedTuple, Protocol

from particle_mesh.physics.strokes import Stroke
from particle_mesh.ui import readouts
from particle_mesh.ui.session import Session


class Spot(NamedTuple):
    """Where the brush is, in the picture that this frame draws."""
    x: float                            # world units
    y: float
    radius: float                       # world units
    screen: tuple[float, float]         # pixels, y down
    screen_radius: float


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
    use: Callable[[Session], ToolUse] | None        # None: the left button moves the view
    params: tuple[str, ...] = ()                    # rows of params.PARAMS that belong to it
    choices: tuple[tuple[str, ...], ...] = ()       # groups of commands that belong to it, each a choice or a switch
    size: str | None = "brush_radius"               # the parameter that Ctrl + right drag changes. None: it has no size
    note: Callable[[Session], str] = lambda session: ""     # what to know about it now, in a sentence
    adds: Callable[[Session], str] | None = None    # how many particles one use adds. None: it adds none
    ring: str | None = "accent"                     # the colour role of the ring around the pointer. None: there is none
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
        if not self._recorded and _reaches(self._session, spot) and self._session.engine.free_slots(1):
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
        self._session.tell(engine.remove_particles(spot.x, spot.y, spot.radius))

    def end(self) -> None:
        self._session.engine.end_erasing()

    cancel = end


def _reaches(session, spot):
    """Whether the brush is over the mesh at all: otherwise there is nothing to do, and so nothing to undo."""
    return session.engine.particles.reaches_mesh(spot.x, spot.y, spot.radius)


# In the order of their keys. 3 is kept for pictures, 5 to 9 for tools that push particles around
TOOLS: Mapping[str, Tool] = MappingProxyType({tool.key: tool for tool in (
    Tool("paint", "Paint", "A click adds a disk of particles. Hold or drag to spray more", "spray", "1", PaintUse,
         params=("brush_radius", "spawn_velocity", "spawn_density", "spawn_rate"),
         choices=(("spawn_mode",), ("charge.plus", "charge.minus", "charge.mixed")), note=readouts.stamp,
         adds=readouts.brush_count),
    Tool("erase", "Erase", "Remove all particles under the brush. The right button does this with every tool", "erase", "2",
         EraseUse, params=("brush_radius",), ring="danger"),
    Tool("move", "Move view", "Drag the picture. With every other tool: middle drag, or Space and left drag", "hand", "4",
         None, size=None, ring=None),
)})
# What the right button does, whatever the tool is
ERASER = "erase"
