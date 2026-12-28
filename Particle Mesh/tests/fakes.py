"""
Stand-ins for the window, the engine, the clock and ImGui: what the tests of the user interface press, set and read. The
`rig` fixture (conftest.py) puts them together.
"""
import functools
from types import SimpleNamespace

import taichi as ti

from particle_mesh.ui import keymap
from particle_mesh.ui.canvas_layer import CanvasLayer
from particle_mesh.ui.imgui_layer import ImGuiLayer
from particle_mesh.ui.input import InputReader
from particle_mesh.ui.router import Router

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


class FakeHook:
    """What a ui.win32.WindowHook has noted: a test fills it in."""

    def __init__(self):
        self.keys, self.text, self.notches, self.ctrl, self.lost_focus = [], "", 0.0, False, False

    def _take(self, name, empty):
        value = getattr(self, name)
        setattr(self, name, empty)
        return value

    def take_keys(self):
        return self._take("keys", [])

    def take_text(self):
        return self._take("text", "")

    def take_wheel(self):
        return self._take("notches", 0.0)

    def take_focus_loss(self):
        return self._take("lost_focus", False)

    def ctrl_held(self):
        return self.ctrl


class Hands:
    """What the app puts between a window and a session: the reader, the router and its layers. frame() is one frame of
    input."""

    def __init__(self, session, window=None, hook=None, **options):
        """options: of the InputReader."""
        self.session = session
        self.window = window or FakeWindow()
        self.reader = InputReader(self.window, session.camera.width, session.camera.height, hook, **options)
        self.canvas, self.panel = CanvasLayer(session), ImGuiLayer(session)
        self.router = Router((self.panel, self.canvas), functools.partial(keymap.run, session))
        self.panel.router = self.router

    def frame(self, held=None, cursor=None):
        """held, cursor: as they are from now on."""
        if held is not None:
            self.window.held = set(held)
        if cursor is not None:
            self.window.cursor = cursor
        frame = self.reader.read()
        self.router.process(frame)
        self.panel_number = self.panel.number()
        return self.canvas.frame(frame, self.router)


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
