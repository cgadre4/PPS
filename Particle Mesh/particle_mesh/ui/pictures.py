"""
The picture that the user has chosen, and what becomes of it when it is put into the scene. No frame waits for any of it:
a thread reads the file and makes the points (ui.image_loader), and those go to the device in pieces, one per frame.
"""
import functools
import math
import os
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import torch

from particle_mesh.number_text import format_number
from particle_mesh.physics.editor import PIECE
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.orbits import StrokeOrbits
from particle_mesh.physics.outcome import full
from particle_mesh.ui.image_loader import Failed, ImageLoader, Placement, SourceImage, scan_images
from particle_mesh.ui.notices import Notices


class _Placed(NamedTuple):
    """A picture that is on its way into the scene."""
    name: str
    placement: Placement


class Pictures:
    def __init__(self, loader: ImageLoader | None = None, scan: Callable[[str], list[str]] = scan_images):
        """scan: finds the names of the pictures in a folder."""
        self.loader = loader or ImageLoader()
        self.image: SourceImage | None = None
        self._error = ""                                # why there is no picture
        self._scan = scan
        self._folder = os.getcwd()                      # a file dialog may change it
        self._placed: _Placed | None = None
        self._points: np.ndarray | None = None          # of _placed, once they are there
        self._begun = False                             # the history has the state from before them
        self._added = 0                                 # so many of them are in the scene
        # They get their orbit speeds in every step until all of them are there. One call for each piece ends that
        self._turning: list[Callable[[], None]] = []

    # ---- which picture

    def offered(self) -> list[tuple[str, str]]:
        """(path, name) of each picture of the working folder, as it is now, after one from elsewhere."""
        here = [(os.path.join(self._folder, name), name) for name in self._scan(self._folder)]
        chosen = [(self.image.path, self.image.name)] if self.image else []
        return [one for one in chosen if one not in here] + here

    def choose(self, path: str | None) -> None:
        """The next picture. None: the user picks one."""
        self._error = ""
        self.loader.open(path)

    @property
    def title(self) -> str:
        """What stands for the picture on a button."""
        return self.loader.opening or (self.image.name if self.image else "No picture")

    @property
    def status(self) -> str:
        """What is going on, in a sentence. "": nothing."""
        if self._placed:
            return f"Placing {self._placed.name}..."
        if self.loader.opening is not None:
            return f"Loading {self.loader.opening}..." if self.loader.opening else "Choose a picture in the window of files"
        return self._error or ("" if self.image else "A click opens the files to choose a picture from")

    # ---- where it goes

    def size(self, share: float, free_area: tuple[float, float, float, float]) -> tuple[int, int]:
        """Width and height on the screen, in pixels: `share` percent of the height that is free, but not wider than that."""
        left, bottom, right, top = free_area
        rows, columns = self.image.brightness.shape
        scale = min(share / 100.0 * (top - bottom) / rows, (right - left) / columns)
        return max(1, round(columns * scale)), max(1, round(rows * scale))

    @property
    def placement(self) -> Placement | None:
        """Of the picture that is on its way."""
        return self._placed and self._placed.placement

    def place(self, placement: Placement, notices: Notices) -> None:
        """Put the picture there, some frames later."""
        if self._placed:
            notices.say(f"Still placing {self._placed.name}", "warning")
        elif self.loader.place(placement):
            self._placed = _Placed(self.image.name, placement)

    def cancel(self) -> bool:
        """Take back a picture of which nothing is there yet. Returns whether there was one."""
        waits = self._placed is not None and not self._begun
        if waits:
            self.drop()
        return waits

    def drop(self) -> None:
        """Forget what has not arrived of a picture that is on its way."""
        self.loader.cancel()
        for end in self._turning:
            end()
        self._placed, self._points, self._begun, self._added, self._turning = None, None, False, 0, []

    def follow(self, engine: SimulationEngine, record: Callable[[str], None], notices: Notices, hold: bool = False) -> None:
        """Call once per frame. record: see Session.record. hold: another edit is going on. A picture that has become ready
        waits for its end: to undo the picture would undo the rest of that edit, too."""
        result = self.loader.poll()
        if isinstance(result, SourceImage):
            self.image = result
        elif isinstance(result, Failed):
            text = f"{result.name} cannot be read: {result.reason}" if result.name else f"No picture: {result.reason}"
            notices.say(text, "error", seconds=8.0)
            if self._placed and self._points is None and not self.loader.placing:
                self.drop()                     # it was this one
            else:
                self._error = text
        elif result is not None:
            self._points = result.positions
        if self._begun:
            self._add(engine, notices)
        elif self._points is not None and not hold:
            self._begin(engine, record, notices)

    def finish(self, engine: SimulationEngine, notices: Notices) -> None:
        """Add the rest of a picture now, if a part of it is there. Waits for the device."""
        while self._begun:
            self._add(engine, notices, wait=True)

    def _begin(self, engine, record, notices):
        name = self._placed.name
        if len(self._points) == 0:
            place = "outside the box" if engine.particles.box else "beside the mesh"
            notices.say(f"{name}: no particles. It is too dark, or {place}", "warning")
        elif not engine.editor.free_slots(1):          # nothing comes of it, so there is nothing to undo
            notices.say(f"{name}: {full(engine.num_active, engine.capacity())}", "warning")
        else:
            record("picture")
            self._begun = True
            self._add(engine, notices)
            return
        self.drop()

    def _add(self, engine, notices, wait=False):
        points, name = self._points, self._placed.name
        if lattice := self._placed.placement.lattice:
            piece, before = points[self._added:self._added + PIECE], engine.num_active
            outcome = engine.editor.add_places(lattice, piece.T)
            # Where there was room between others is what only the GPU knows
            outcome = outcome._replace(done=engine.num_active - before if outcome.reason else len(piece))
        else:
            outcome = engine.editor.add_points(points[self._added:], wait)
        self._added += outcome.done
        if self._placed.placement.turning and engine.potential.orbits and outcome.done:
            stroke = StrokeOrbits(engine.particles, 1.0)            # one for each piece: a stroke has a limit
            centres = torch.empty((outcome.done, 2), device=engine.device)
            for axis, middle in enumerate(self._placed.placement.centre):
                centres[:, axis] = middle
            engine.orbits.add_to_stroke(stroke, engine.num_active - outcome.done, engine.num_active, centres)
            self._turning.append(functools.partial(engine.orbits.end_stroke, stroke))
        if outcome.reason:
            notices.say(f"{name}: {format_number(self._added)} of {format_number(len(points))} particles, thinned out to fit",
                        "warning")
        elif self._added == len(points):
            what = "particles, joined by springs" if engine.potential.near else "places of a crystal" if lattice else "particles"
            notices.say(f"{name}: {format_number(len(points))} {what}")
        else:
            return
        self.drop()

    def count(self, size: tuple[int, int], density: float) -> int:
        """About how many particles the picture stands for at this size."""
        return math.ceil(self.image.mean * size[0] * size[1] * density)
