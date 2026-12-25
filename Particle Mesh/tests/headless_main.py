"""
Runs main.main() for a few frames with an offscreen GGUI window (used by test_smoke.py in a subprocess).

    python tests/headless_main.py <pm|nbody|potential>

Input is stubbed: the cursor sits right of the UI panel and LMB is held on frames 1-2 (spawns a galaxy); in
'potential' mode 'f' (vector field) and 'p' (potential view) are pressed on frame 3. Prints one JSON line.
"""
import json
import os
import sys

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PM_DIR, os.path.join(PM_DIR, "tools")]
os.chdir(PM_DIR)

MODE = sys.argv[1] if len(sys.argv) > 1 else "pm"
FRAMES = 8

import taichi as ti  # noqa: E402

from _offscreen import OffscreenWindow  # noqa: E402

state = {}


class ScriptedWindow(OffscreenWindow):
    """Offscreen, and scripted by the number of frames shown so far."""

    def shown(self):
        self.held = set()
        if self.frames in (1, 2):
            self.held = {ti.ui.LMB}
        elif self.frames == 3 and MODE == "potential":
            self.held = {'f', 'p'}
        if self.frames == FRAMES:
            state["image"] = self.last_image
            self.running = False


import main  # noqa: E402

ti.ui.Window = ScriptedWindow
main.SOLVER_MODE = "nbody" if MODE == "nbody" else "pm"
_Engine = main.SimulationEngine


class Engine(_Engine):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        state["engine"] = self


main.SimulationEngine = Engine
main.main()

from support import lit_fraction  # noqa: E402

eng = state["engine"]
print(json.dumps({
    "mode": MODE,
    "frames": FRAMES,
    "solver": eng.solver_type,
    "num_active": int(eng.num_active),
    "show_potential": bool(eng.show_potential),
    "show_field": bool(eng.show_field),
    "lit_fraction": lit_fraction(state["image"]),
}))
