"""
Stand-ins for the window, the engine, the clock and ImGui: what the tests of the user interface press, set and read. The
`rig` fixture (conftest.py) puts them together.
"""
from types import SimpleNamespace

import taichi as ti

# The size of the rig's window, and two places in it
W, H = 1000, 500
LMB, RMB, MMB, CTRL, SPACE = ti.ui.LMB, ti.ui.RMB, ti.ui.MMB, ti.ui.CTRL, ti.ui.SPACE
PANEL, SCENE = (0.1, 0.5), (0.5, 0.5)


class FakeWindow:
    def __init__(self):
        self.held = set()
        self.cursor = (0.5, 0.5)
        self.events = []
        self.running = True

    def is_pressed(self, key):
        return key in self.held

    def get_cursor_pos(self):
        return self.cursor

    def get_events(self):
        events, self.events = self.events, []
        return events


class FakeEngine:
    def __init__(self, solver="pm"):
        self.solver = SimpleNamespace(has_field=solver == "pm")
        self.num_active = self.live_count = 0
        self.erased = 0             # strokes that have ended

    def end_erasing(self):
        self.erased += 1


class FakeClock:
    """Scripted frame clock: every call advances by `step` seconds (120 FPS by default)."""

    def __init__(self, step=1.0 / 120.0):
        self.t = 0.0
        self.step = step

    def __call__(self):
        self.t += self.step
        return self.t


class FakeImGui:
    """Records sliders and returns scripted values; buttons and checkboxes in `press` report a click. A slider goes
    by its label or, if that has one, by the name after ###."""

    def __init__(self, values, press=()):
        self.values = values
        self.press = set(press)
        self.sliders = []
        self.texts = []

    def begin(self, *a):
        pass

    def end(self):
        pass

    def text(self, line):
        self.texts.append(line)

    def button(self, label):
        return label in self.press

    def checkbox(self, label, value):
        return value != (label in self.press)

    def slider_float(self, label, value, lo, hi):
        name = label.split("###")[-1]
        self.sliders.append(name)
        return self.values.get(name, value)
