"""
Where the camera looks, and what the colours stand for, as commands and edits ask for it. Part of the ui.session.Session.
"""
import math
from collections.abc import Sequence
from typing import TYPE_CHECKING

import numpy as np

from particle_mesh.physics.scene_table import SCENES
from particle_mesh.render import color_modes
from particle_mesh.render.camera import EASE_SECONDS

if TYPE_CHECKING:
    from particle_mesh.ui.session import Session

NO_PARTICLES = "There are no particles to show"
# The camera goes to walls that are out of view in so many seconds, and they shine for so long
BOX_SECONDS, FLASH_SECONDS = 0.4, 0.5


class Sight:
    def __init__(self, session: "Session"):
        self._session = session
        self._extent = None         # where the particles are, on its way from the GPU, for fit()
        self._box: tuple[float, float, float, float] | None = None      # what fit() is to show besides them
        self._boxed: tuple | None = None        # where the walls were when the camera went to them, and what it showed then
        self._box_waits = False     # for the end of a tool, to be shown
        self._flashes_until = -math.inf
        self._start: tuple[float, float, float] | None = None           # what the camera showed after reset()

    def go_to(self, x: float, y: float, zoom: float) -> None:
        """Show this place of the world in the middle of what the panels leave free."""
        self._extent = None
        self._aim().go_to(x, y, zoom)

    def _aim(self):
        """The camera, looking at the middle of what the panels leave free."""
        self._session.camera.free_area = self._session.free_area()
        return self._session.camera

    def zoom_by(self, factor: float, seconds: float = 0.0) -> None:
        """Zoom about the middle of the scene: for the buttons, where the cursor points at no place in it."""
        camera = self._aim()
        camera.zoom_around_mouse(*camera.middle, factor, seconds)

    def reset(self, seconds: float = EASE_SECONDS) -> None:
        """Back to the middle of the world: at zoom 1, or so far away that the panels cover nothing of the start scene."""
        self._extent = None
        camera = self._aim()
        camera.reset(seconds, SCENES[self._session.engine.scene.key].extent(
            camera.width, camera.height, math.sqrt(camera.universe_w * camera.universe_h)))
        self._start = camera.target()

    def keep_start(self) -> None:
        """The panels have another size. The view of the start still shows all of the scene, if it is the one that there is."""
        if self._session.camera.target() == self._start:
            self.reset()

    def fit(self) -> None:
        """Show all the particles, but for the outermost few, as soon as it is known where they are: some frames later. If there
        are walls, show those as well; and once the camera stands there, the particles alone, if there are any."""
        engine = self._session.engine
        walls = self._walls() if engine.walls else None
        self._box = walls if not engine.live_count or (walls, self._aim().target()) != self._boxed else None
        self._extent = engine.particles.extent() if engine.live_count else None
        if self._extent is None:
            self._fit_box_or_say_why(self._box)

    def _walls(self):
        """Where they are, or will be when they have come in: left, bottom, right, top."""
        box = self._session.engine.box
        return box.edges(self._session.engine, box.goal(self._session.engine))

    def _fit_box_or_say_why(self, bounds):
        if bounds is None:
            self._session.notices.say(NO_PARTICLES, "error")
        else:
            self._go_to_box(bounds, EASE_SECONDS)
            self._session.notices.say("View fits the box")

    def _go_to_box(self, bounds, seconds):
        self._extent = None
        camera = self._aim()
        camera.fit(bounds, seconds)
        self._boxed = self._walls(), camera.target()

    def show_box(self) -> None:
        """Let the user see the walls that he has just put up: they shine for a moment, and if they are not all in what the panels
        leave free, the camera goes there. While a tool is at work that has to wait: it takes its place in the world from the
        pointer, and would drag along what it holds."""
        x0, y0, x1, y1 = edges = self._walls()
        self._flashes_until = self._session.clock() + FLASH_SECONDS
        self._box_waits = self._session.tool_at_work()
        if self._box_waits:
            return
        camera = self._aim()
        (x, y, zoom), (left, bottom, right, top) = camera.target(), camera.free_area
        half_w, half_h = (right - left) / 2.0 / zoom, (top - bottom) / 2.0 / zoom
        if x - half_w > x0 or y - half_h > y0 or x + half_w < x1 or y + half_h < y1:
            self._go_to_box(edges, BOX_SECONDS)

    @property
    def flashing(self) -> bool:
        """Whether the walls shine."""
        return self._session.clock() < self._flashes_until

    def move(self, seconds: float) -> None:
        """Let the camera go on to where it was sent. Call once per frame, after all input; seconds: since the last one."""
        if self._box_waits and not self._session.tool_at_work():
            self._box_waits = False
            if self._session.engine.walls:
                self.show_box()
        extent = self._extent.poll() if self._extent is not None else None
        if extent is not None:
            self._extent = None
            (left, right, bottom, top), box = extent, self._box
            if not math.isfinite(left):             # the last ones were gone, but the count did not know yet
                self._fit_box_or_say_why(box)
            elif box is not None:                   # with those that the walls have yet to gather
                self._fit_box_or_say_why((min(left, box[0]), min(bottom, box[1]), max(right, box[2]), max(top, box[3])))
            else:
                self._aim().fit((left, bottom, right, top))
                self._session.notices.say("View fits the particles")
        self._session.camera.update(seconds)

    def color_by(self, key: str) -> None:
        """What the colours of the particles stand for: a key of render.color_modes.MODES, or color_modes.AUTO."""
        self._session.edits.change("color_by", key)
        self._session.view.show_potential = False
        if not self._session.controls.ui_open:       # the legend says it, and the row of the modes
            self._say_colors()

    @property
    def mode(self) -> color_modes.ColorMode:
        """What the colours of the particles stand for now."""
        engine = self._session.engine
        return color_modes.in_use(self._session.view.color_by, engine.potential, engine.shows_field)

    def samples(self) -> Sequence[np.ndarray]:
        """What the palettes look like in the picture that is shown: color_modes.samples."""
        return color_modes.samples(color_modes.MODES["density"] if self._session.view.show_potential else self.mode)

    def _say_colors(self):
        automatic = " (automatic)" if self._session.view.color_by == color_modes.AUTO else ""
        self._session.notices.say(f"Colours show the {self.mode.label.lower()}{automatic}")

    def check(self, aloud: bool = True) -> None:
        """Call when the force law or the solver may be another one: it may not have what the picture shows. aloud: say so."""
        if not self._session.engine.shows_field:
            self._session.view.show_potential = self._session.view.show_field = False
        if self._session.view.color_by not in (color_modes.AUTO, self.mode.key):
            self._session.view.color_by = color_modes.AUTO
            if aloud and not self._session.view.show_potential:      # which stays, and does not have these colours
                self._say_colors()
