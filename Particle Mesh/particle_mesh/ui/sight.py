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


class Sight:
    def __init__(self, session: "Session"):
        self._session = session
        self._extent = None         # where the particles are, on its way from the GPU, for fit()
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
        """Show all the particles, but for the outermost few, as soon as it is known where they are: some frames later."""
        if self._session.engine.live_count == 0:
            self._extent = None
            self._session.notices.say(NO_PARTICLES, "error")
        else:
            self._extent = self._session.engine.particles.extent()

    def move(self, seconds: float) -> None:
        """Let the camera go on to where it was sent. Call once per frame, after all input; seconds: since the last one."""
        extent = self._extent.poll() if self._extent is not None else None
        if extent is not None:
            self._extent = None
            left, right, bottom, top = extent
            if math.isfinite(left):
                self._aim().fit((left, bottom, right, top))
                self._session.notices.say("View fits the particles")
            else:                       # the last ones were gone, but the count did not know yet
                self._session.notices.say(NO_PARTICLES, "error")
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
        return color_modes.in_use(self._session.view.color_by, engine.potential, engine.solver.has_field)

    def samples(self) -> Sequence[np.ndarray]:
        """What the palettes look like in the picture that is shown: color_modes.samples."""
        return color_modes.samples(color_modes.MODES["density"] if self._session.view.show_potential else self.mode)

    def _say_colors(self):
        automatic = " (automatic)" if self._session.view.color_by == color_modes.AUTO else ""
        self._session.notices.say(f"Colours show the {self.mode.label.lower()}{automatic}")

    def check(self) -> None:
        """Call when the force law or the solver may be another one: it may not have what the picture shows."""
        if not self._session.engine.solver.has_field:
            self._session.view.show_potential = self._session.view.show_field = False
        mode = color_modes.MODES.get(self._session.view.color_by)
        if mode is not None and mode.uses_charge and not self._session.engine.potential.uses_charge:
            self._session.view.color_by = color_modes.AUTO
            if not self._session.view.show_potential:        # which stays, and does not have these colours
                self._say_colors()
