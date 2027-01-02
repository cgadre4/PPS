"""
Stand-ins for the window, the engine, the clock and the panels: what the tests of the user interface press, set and read. The
`rig` fixture (conftest.py) puts them together.
"""
import dataclasses
import functools
from types import SimpleNamespace

import taichi as ti

from particle_mesh.params import PARAMS
from particle_mesh.physics.pins import Pins
from particle_mesh.physics.scene_table import SceneChoice
from particle_mesh.ui import keymap
from particle_mesh.ui.canvas_layer import CanvasLayer
from particle_mesh.ui.input import InputReader
from particle_mesh.ui.kit.events import Wheel
from particle_mesh.ui.router import Router
from particle_mesh.ui.tools import TOOLS

# The size of the rig's window, and two places in it
W, H = 1000, 500
LMB, RMB, MMB, CTRL, SHIFT, SPACE = ti.ui.LMB, ti.ui.RMB, ti.ui.MMB, ti.ui.CTRL, ti.ui.SHIFT, ti.ui.SPACE
PANEL, SCENE = (0.1, 0.5), (0.5, 0.5)
COVERED = 0.15                          # of the width, by the panel at the left edge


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
        self.keys, self.text, self.wheel, self.ctrl, self.lost_focus = [], "", Wheel(), False, False

    def _take(self, name, empty):
        value = getattr(self, name)
        setattr(self, name, empty)
        return value

    def take_keys(self):
        return self._take("keys", [])

    def take_text(self):
        return self._take("text", "")

    def take_wheel(self):
        return self._take("wheel", Wheel())

    def take_focus_loss(self):
        return self._take("lost_focus", False)

    def ctrl_held(self):
        return self.ctrl


class FakePanel:
    """The layer over the scene, as a plain rectangle at the left edge: what ui.app_ui makes of the mouse and the keys is up
    to test_screens.py."""

    def __init__(self, session):
        self.session = session
        self.wants_keys = False
        self.seen = None                # the last (state, active)
        session.close_card, session.free_area = self.cancel, lambda: (self.width, 0.0, float(W), float(H))

    @property
    def width(self):
        return COVERED * self.session.camera.width if self.session.controls.ui_open else 0.0

    def hit(self, x, y, passing=False):
        return x < self.width

    def pressed_elsewhere(self):
        pass

    def pointer(self, state, active):
        self.seen = state, active

    def keys(self, presses, text):
        return [] if self.wants_keys else presses

    def takes_keys(self):
        return self.wants_keys

    def cancel(self):
        """Something can be open: the help."""
        was_open, self.session.controls.page = bool(self.session.controls.page), ""
        return was_open

    def let_go(self):
        pass


def place_of(app_ui, name):
    """(widget, where the cursor of the window has to be) for the widget that runs this command, sets this parameter or has
    this key, once its card has scrolled there. None: there is none on the screen."""
    modal = app_ui.ui.floating.modal
    for panel in modal.panels if modal else reversed(app_ui.ui.cards.live):
        for widget in panel.widgets if panel.visible else ():
            rect = widget.rect
            options = [option.id for option in getattr(widget, "options", ())]
            if name in options:
                rect = widget.option_rect(options.index(name))
            elif name not in (widget.key, getattr(getattr(widget, "action", None), "id", None),
                              getattr(getattr(widget, "value", None), "key", None)):
                continue
            panel.reveal(widget)
            (x, y), window = panel.to_screen(*rect.centre), app_ui.ui
            return widget, (x / window.width, 1.0 - y / window.height)
    return None


class NoPaint:
    """A painter that paints nothing: only which texts are cut is of interest."""

    def __getattr__(self, name):
        return lambda *a, **k: 0.0


class ToolNotes:
    """The tools of a table, but instead of working they note what they are told."""

    def __init__(self, table=TOOLS):
        self.calls = []             # (tool, "begin" | "move" | "end" | "cancel", spot) of the last frame
        self.tools = {key: dataclasses.replace(tool, use=tool.use and functools.partial(self._use, key))
                      for key, tool in table.items()}

    def _use(self, key, session):
        def note(what):
            return lambda spot=None, seconds=0.0: self.calls.append((key, what, spot))
        return SimpleNamespace(**{what: note(what) for what in ("begin", "move", "end", "cancel")})

    def did(self):
        """What happened in the last frame: which of the two brushes worked, and where; and all of it."""
        at = {key: spot for key, what, spot in self.calls if what in ("begin", "move") and spot is not None}
        spots = list(at.values())
        return SimpleNamespace(spawn="paint" in at, erase="erase" in at, spot=spots[0] if spots else None,
                               calls=[(key, what) for key, what, _ in self.calls])


class Hands:
    """What the app puts between a window and a session: the reader, the router and its layers. frame() is one frame of
    input."""

    def __init__(self, session, hook=None, notes=None, panel=None, **options):
        """notes: ToolNotes to use instead of the real tools. panel: the layer over the scene, a FakePanel if there is none.
        options: of the InputReader."""
        self.session, self.notes = session, notes
        self.window = FakeWindow()
        self.reader = InputReader(self.window, session.camera.width, session.camera.height, hook, **options)
        self.canvas = CanvasLayer(session, notes.tools if notes else TOOLS)
        self.panel = panel or FakePanel(session)
        self.router = Router((self.panel, self.canvas), functools.partial(keymap.run, session))

    def frame(self, held=None, cursor=None):
        """held, cursor: as they are from now on. Returns what the tools did, if they take notes."""
        if held is not None:
            self.window.held = set(held)
        if cursor is not None:
            self.window.cursor = cursor
        frame = self.reader.read()
        if self.notes:
            self.notes.calls.clear()
        self.router.process(frame)
        self.canvas.frame(frame, self.router)
        return self.notes.did() if self.notes else None


class FakeEngine:
    def __init__(self, solver="pm"):
        self.solver = SimpleNamespace(key=solver, has_field=solver == "pm")
        self.num_active = self.live_count = self.scene_version = 0
        self.editor = SimpleNamespace(is_full=False)
        self.potential = SimpleNamespace(crowded=False, lattice=False, signed=False, near=False, uses_charge=False)
        self.lattice = "hexagonal"
        self.scene = SceneChoice("rectangle", 0)
        self.pressure_model, self.uniform_spawn, self.walls = "none", False, False
        self.pins = Pins()
        for spec in PARAMS.values():
            if spec.owner == "engine":
                setattr(self, spec.attribute, spec.default)

    @property
    def shows_field(self):
        return self.solver.has_field


class FakeClock:
    """Scripted frame clock: every call advances by `step` seconds (120 FPS by default)."""

    def __init__(self, step=1.0 / 120.0):
        self.t = 0.0
        self.step = step

    def __call__(self):
        self.t += self.step
        return self.t
