"""
Runs app.main() for a few frames with an offscreen GGUI window (used by test_smoke.py in a subprocess).

    python tests/headless_main.py <pm|nbody>

With this machine's settings. Input is stubbed: the cursor sits right of the UI panel. The run is a row of phases, all in
one window because starting the app takes most of the time. Prints one JSON line after each, so that a crash names the
phase it happened in:
  loop        LMB is held for two frames, which spawns a galaxy
  views       'f' (force arrows) and 'p' (potential view) are pressed once                          (pm)
  resolution  the panel's choices of cells twice as large, in the physics mesh and in the picture  (pm)
"""
import dataclasses
import json
import os
import sys
from typing import NamedTuple

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PM_DIR, os.path.join(PM_DIR, "tools")]
os.chdir(PM_DIR)

import taichi as ti
from taichi.ui.staging_buffer import get_depth_ndarray

from _offscreen import OffscreenWindow
from particle_mesh import app as A
from support import lit_fraction, machine_settings


class Phase(NamedTuple):
    name: str
    frames: int
    held: set = frozenset()         # keys and buttons that are down...
    held_in: tuple = ()             # ...in these of its frames
    clicks: tuple = ()              # labels in the panel, clicked in its first frame


SOLVER = sys.argv[1]
PHASES = [Phase("loop", 8, {ti.ui.LMB}, (1, 2))]
if SOLVER == "pm":
    PHASES += [Phase("views", 5, {'f', 'p'}, (0,)), Phase("resolution", 5, clicks=("Physics x2", "Render x2"))]


class ClickingGui:
    """The real ImGui object, but what `clicks` names is clicked once."""

    def __init__(self, gui):
        self._gui, self.clicks = gui, set()

    def __getattr__(self, name):
        return getattr(self._gui, name)

    def button(self, label):
        self._gui.button(label)
        return self._clicked(label)

    def checkbox(self, label, value):
        self._gui.checkbox(label, value)
        return value != self._clicked(label)

    def _clicked(self, label):
        clicked = label in self.clicks
        self.clicks.discard(label)
        return clicked


class ScriptedWindow(OffscreenWindow):
    """Offscreen, and scripted by the number of frames shown so far."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.gui = ClickingGui(self._window.get_gui())
        self.depth = get_depth_ndarray(self._window.window)
        self.phases = list(PHASES)
        self.begin()

    def get_gui(self):
        return self.gui

    def begin(self):
        self.first = self.frames
        self.gui.clicks = set(self.phases[0].clicks)
        self.hold()

    def hold(self):
        phase = self.phases[0]
        self.held = phase.held if self.frames - self.first in phase.held_in else set()

    def show(self):
        # Reading a 4K picture back takes 0.16 s, so only the last one of each phase is. Reading the depth buffer makes
        # GGUI draw the others all the same (without that, ImGui would still be in its first frame at the end)
        self.read_back = self.frames - self.first == self.phases[0].frames - 1
        if not self.read_back:
            self._window.window.copy_depth_buffer_to_ndarray(self.depth.arr)
        super().show()

    def shown(self):
        if self.frames - self.first < self.phases[0].frames:
            self.hold()
            return
        app, = built
        print(json.dumps({
            "phase": self.phases.pop(0).name,
            "solver": app.engine.solver_type,
            "num_active": int(app.engine.num_active),
            "show_potential": bool(app.view.show_potential),
            "show_field": bool(app.view.show_field),
            "multipliers": [app.engine.physics_multiplier, app.mesh_renderer.render_multiplier],
            "lit_fraction": lit_fraction(self.last_image),
        }), flush=True)
        if self.phases:
            self.begin()
        else:
            self.running = False


built = []              # the App: main() returns it only at the end
build_app = A.build_app


def build_and_keep(*args, **kwargs):
    built.append(build_app(*args, **kwargs))
    return built[0]


A.build_app = build_and_keep
A.main(dataclasses.replace(machine_settings(), solver=SOLVER), window_factory=ScriptedWindow, warm_up=False)
