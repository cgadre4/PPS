"""
Runs app.main() for a few frames with an offscreen GGUI window (used by test_smoke.py in a subprocess).

    python tests/headless_main.py <pm|nbody>

With this machine's settings. Input is stubbed: the cursor rests over the scene. The run is a row of phases, all in one window
because starting the app takes most of the time. Prints one JSON line after each, so that a crash names the
phase it happened in:
  loop        LMB is held for two frames, which spawns a galaxy
  views       'f' (force arrows) and 'p' (potential view) are pressed once                          (pm)
  resolution  a click each on the choices of cells twice as large, in the physics mesh and in the picture  (pm)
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

from _offscreen import SCENE, OffscreenWindow
from fakes import place_of
from particle_mesh import app as A
from particle_mesh.ui import win32
from particle_mesh.ui.dialogs import NO_DIALOGS
from support import forbid_dialogs, lit_fraction, machine_settings

forbid_dialogs()


class Phase(NamedTuple):
    name: str
    frames: int
    held: set = frozenset()         # keys and buttons that are down...
    held_in: tuple = ()             # ...in these of its frames
    clicks: tuple = ()              # commands, whose widgets are clicked one after the other


SOLVER = sys.argv[1]
PHASES = [Phase("loop", 8, {ti.ui.LMB}, (1, 2))]
if SOLVER == "pm":
    PHASES += [Phase("views", 5, {'f', 'p'}, (0,)), Phase("resolution", 8, clicks=("physics.x2", "render.x2"))]


class ScriptedWindow(OffscreenWindow):
    """Offscreen, and scripted by the number of frames shown so far."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.phases = list(PHASES)
        self.begin()

    def begin(self):
        self.first = self.frames
        self.hold()

    def hold(self):
        phase, frame = self.phases[0], self.frames - self.first
        self.held, self.cursor = phase.held if frame in phase.held_in else set(), SCENE
        click, down = frame // 2, frame % 2 == 0
        if click < len(phase.clicks):
            self.held = {ti.ui.LMB} if down else set()
            self.cursor = place_of(built[0].app_ui, phase.clicks[click])[1]

    def show(self):
        self.read_back = self.frames - self.first == self.phases[0].frames - 1      # only the last one of each phase
        super().show()

    def shown(self):
        if self.frames - self.first < self.phases[0].frames:
            self.hold()
            return
        app, = built
        print(json.dumps({
            "phase": self.phases.pop(0).name,
            "solver": app.engine.solver.key,
            "num_active": int(app.engine.num_active),
            "show_potential": bool(app.view.show_potential),
            "show_field": bool(app.view.show_field),
            "multipliers": [app.engine.physics_multiplier, app.mesh_renderer.render_multiplier],
            "lit_fraction": lit_fraction(self.last_image),
            "no_dialogs": app.session.pictures.loader.dialogs is NO_DIALOGS,
        }), flush=True)
        if self.phases:
            self.begin()
        else:
            self.running = False


built = []              # the App: main() returns it only at the end
build_app = A.build_app


def build_and_keep(*args, dialogs, pictures_folder, user_file, **kwargs):
    assert dialogs is win32.DIALOGS                 # what main() has for the user, and nobody gets here
    assert os.path.basename(pictures_folder) == "Particle Mesh" and user_file.path
    built.append(build_app(*args, dialogs=NO_DIALOGS, **kwargs))
    return built[0]


A.build_app = build_and_keep
A.main(dataclasses.replace(machine_settings(), solver=SOLVER), window_factory=ScriptedWindow, warm_up=False)
