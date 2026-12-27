"""
Keyboard and mouse handling: edge-detected keys, mouse gestures (GestureTracker), camera pan/zoom, brush resize, panel
toggling, and the brush action (spawn / erase) for this frame. Zoom is the mouse wheel (towards the cursor; Taichi 1.7
GGUI has no wheel events, so ui/win32.py reads them from the Windows message loop), Ctrl+left drag, or the up/down
arrows; brush size is Ctrl+right drag.
"""
import enum
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import taichi as ti

from particle_mesh.params import ParamSpec
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.colormap import Palettes
from particle_mesh.ui.state import Controls
from particle_mesh.ui.win32 import KeyPress
from particle_mesh.view_state import ViewState

# Every key/button the app reads
DEFAULT_KEYS = (ti.ui.CTRL, 'p', 'f', 'r', 'm', ti.ui.SPACE, ti.ui.RIGHT, ti.ui.LEFT, ti.ui.UP, ti.ui.DOWN,
                ti.ui.LMB, ti.ui.RMB, ti.ui.MMB)
# What GGUI calls the keys it can report, and what the rest of the program calls them (ui.win32.KEY_NAMES)
GGUI_KEYS = {**{letter: letter for letter in "abcdefghijklmnopqrstuvwxyz"}, ti.ui.UP: "up", ti.ui.DOWN: "down",
             ti.ui.LEFT: "left", ti.ui.RIGHT: "right", ti.ui.SPACE: "space", ti.ui.RETURN: "enter", ti.ui.TAB: "tab",
             ti.ui.BACKSPACE: "backspace", ti.ui.ESCAPE: "escape"}
# Drag sensitivity: zoom / brush radius scale by exp(DRAG_RATE * vertical drag in window heights)
DRAG_RATE = 5.0
# Up/Down arrow zoom speed, ln(zoom factor) per second: 1.02x per frame at 120 FPS, now independent of the frame rate
KEY_ZOOM_RATE = 120.0 * math.log(1.02)
# Longest frame time the key zoom integrates over (a stalled frame must not jump the zoom)
MAX_KEY_DT = 0.1
# Zoom factor per wheel notch, towards the cursor
WHEEL_ZOOM_STEP = 1.2
# Clickable "show panel" arrow in the top-left corner (normalised screen coordinates)
ARROW_MAX_X = 0.04
ARROW_MIN_Y = 0.95


class KeyEdges:
    """Per-frame key/button state with rising-edge detection (replaces hand-rolled prev_* flags)."""

    def __init__(self, window: ti.ui.Window, keys: Iterable[str]):
        self.window = window
        self.keys = tuple(keys)
        self.now = dict.fromkeys(self.keys, False)
        self.before = dict(self.now)

    def update(self) -> None:
        self.before = self.now
        self.now = {k: bool(self.window.is_pressed(k)) for k in self.keys}

    def held(self, key: str) -> bool:
        return self.now[key]

    def pressed(self, key: str) -> bool:
        """True only on the frame the key goes down."""
        return self.now[key] and not self.before[key]

    def presses(self) -> list[KeyPress]:
        """The keys that went down in this frame, as ui.win32.WindowHook.take_keys would report them: for windows without
        such a hook. One that goes down and up between two frames is missed."""
        ctrl, shift = self.now.get(ti.ui.CTRL, False), self.now.get(ti.ui.SHIFT, False)
        return [KeyPress(GGUI_KEYS[key], ctrl, shift) for key in self.keys if key in GGUI_KEYS and self.pressed(key)]


class Gesture(enum.Enum):
    """What a mouse button that is held down does."""
    UI = enum.auto()            # the press was over the panel or the "show panel" arrow
    PAN = enum.auto()
    ZOOM = enum.auto()
    BRUSH_SIZE = enum.auto()
    SPAWN = enum.auto()
    ERASE = enum.auto()


class GestureTracker:
    """Whoever gets the press keeps the gesture until that button is released. Pure logic: no window, no camera."""

    def __init__(self):
        self.owner = None                       # the running Gesture, or None
        self._button = None                     # which of (lmb, rmb, mmb) started it, as an index
        self._before = (False, False, False)    # the buttons in the previous frame

    def update(self, lmb: bool, rmb: bool, mmb: bool, ctrl: bool, space: bool, over_ui: bool) -> bool:
        """One frame of input. Returns True on the frame a gesture starts. ctrl, space and over_ui only count on that
        frame. A button pressed while another gesture runs starts nothing, not even once that one has ended."""
        now, before = (lmb, rmb, mmb), self._before
        self._before = now
        if self.owner is not None:
            if now[self._button]:
                return False
            self.owner = self._button = None
        for button, (down, was_down) in enumerate(zip(now, before, strict=True)):
            if down and not was_down:
                self._button = button
                self.owner = Gesture.UI if over_ui else self._scene_gesture(button, ctrl, space)
                return True
        return False

    @staticmethod
    def _scene_gesture(button, ctrl, space):
        left, middle = button == 0, button == 2
        if middle or (left and space):
            return Gesture.PAN
        if ctrl:
            return Gesture.ZOOM if left else Gesture.BRUSH_SIZE
        return Gesture.SPAWN if left else Gesture.ERASE


@dataclass
class FrameIntent:
    """What the user asked for this frame, after camera and panel handling."""
    # Where the brush ring is drawn: the cursor, or the resize drag's start while resizing
    ring_norm: tuple[float, float]
    world_x: float
    world_y: float
    world_radius: float
    spawn: bool
    erase: bool
    spawn_count: int
    held: bool              # the brush was already at work in the previous frame of this press
    erase_ended: bool       # an erase stroke is over


class InputController:
    def __init__(self, window: ti.ui.Window, camera: SimulationCamera, width: int, height: int,
                 brush_radius: ParamSpec, keys: KeyEdges | None = None,
                 wheel: Callable[[], float] | None = None, clock: Callable[[], float] = time.perf_counter):
        """brush_radius: its range, in screen pixels. wheel: callable returning the wheel notches since
        its last call (ui.win32.WindowHook.take_wheel), or None. clock: seconds, for the frame-rate independent key zoom."""
        self.window = window
        self.keys = keys if keys is not None else KeyEdges(window, DEFAULT_KEYS)
        self.camera = camera
        self.width = width
        self.height = height
        self.brush_radius = brush_radius
        self.gesture = GestureTracker()
        self.zoom_anchor = (0.5, 0.5)     # normalised cursor position where the zoom drag started
        self.brush_anchor = (0.5, 0.5)    # normalised cursor position where the brush resize drag started
        self.prev_mouse_norm = (0.0, 0.0)
        self.wheel = wheel
        self.clock = clock
        self._last_time = None

    def _frame_dt(self):
        """Seconds since the previous frame (1/120 on the first one), at most MAX_KEY_DT."""
        now = self.clock()
        dt = 1.0 / 120.0 if self._last_time is None else now - self._last_time
        self._last_time = now
        return min(max(dt, 0.0), MAX_KEY_DT)

    def process(self, engine: SimulationEngine, view: ViewState, palettes: Palettes, controls: Controls,
                ui_w: float) -> FrameIntent:
        """Reads this frame's input, applies view/panel changes, and returns the brush action as a FrameIntent."""
        keys, camera, window = self.keys, self.camera, self.window
        width, height = self.width, self.height

        # Capture key states
        keys.update()
        ctrl_pressed = keys.held(ti.ui.CTRL)
        space_pressed = keys.held(ti.ui.SPACE)
        mouse_norm = window.get_cursor_pos()

        # Who gets the mouse, judged by the panel as the user last saw it: before this frame shows or hides it
        panel_was_open = controls.ui_open
        on_arrow = mouse_norm[0] <= ARROW_MAX_X and mouse_norm[1] >= ARROW_MIN_Y
        over_ui = mouse_norm[0] <= ui_w if panel_was_open else on_arrow
        gesture_before = self.gesture.owner
        started = self.gesture.update(keys.held(ti.ui.LMB), keys.held(ti.ui.RMB), keys.held(ti.ui.MMB), ctrl_pressed,
                                      space_pressed, over_ui)
        gesture = self.gesture.owner

        # Keyboard Toggles (Edge-Triggered)
        if keys.pressed(ti.ui.RIGHT):
            view.palette = palettes.cycle(view.palette, 1)
        if keys.pressed(ti.ui.LEFT):
            view.palette = palettes.cycle(view.palette, -1)
        if keys.pressed('p') and engine.solver.has_field:
            view.show_potential = not view.show_potential
        if keys.pressed('f') and engine.solver.has_field:
            view.show_field = not view.show_field
        if keys.pressed('r'):
            camera.reset()
        if keys.pressed('m'):
            controls.ui_open = not controls.ui_open
        if started and over_ui and not panel_was_open and keys.pressed(ti.ui.LMB):
            controls.ui_open = True         # a click on the "show panel" arrow

        # Key events
        for e in window.get_events():
            if e.key == ti.ui.ESCAPE:
                window.running = False

        # Keyboard zoom about the cursor, at a fixed rate per second
        dt = self._frame_dt()
        key_zoom = keys.held(ti.ui.UP) - keys.held(ti.ui.DOWN)
        if key_zoom:
            camera.zoom_around_mouse(mouse_norm[0] * width, mouse_norm[1] * height,
                                     math.exp(key_zoom * KEY_ZOOM_RATE * dt))

        # Drags. The frame that starts one only latches where it did: there is no movement yet
        dx, dy = mouse_norm[0] - self.prev_mouse_norm[0], mouse_norm[1] - self.prev_mouse_norm[1]
        if gesture is Gesture.PAN and not started:
            camera.pan(dx * width, dy * height)
        elif gesture is Gesture.ZOOM:
            # Drag up zooms in, anchored at the point where the drag started
            if started:
                self.zoom_anchor = mouse_norm
            else:
                camera.zoom_around_mouse(self.zoom_anchor[0] * width, self.zoom_anchor[1] * height,
                                         math.exp(dy * DRAG_RATE))
        elif gesture is Gesture.BRUSH_SIZE:
            # Drag up grows the brush. The ring stays where the drag started, so that its size can be judged against the
            # scene instead of chasing the cursor
            if started:
                self.brush_anchor = mouse_norm
            else:
                controls.radius = self.brush_radius.clamp(controls.radius * math.exp(dy * DRAG_RATE))
        self.prev_mouse_norm = mouse_norm

        # Wheel zoom towards the cursor; over the panel the wheel belongs to ImGui (scrolling)
        notches = self.wheel() if self.wheel is not None else 0.0
        if notches and not over_ui:
            camera.zoom_around_mouse(mouse_norm[0] * width, mouse_norm[1] * height, WHEEL_ZOOM_STEP ** notches)

        # Translate cursor to simulation coordinates
        world_x, world_y = camera.screen_to_world(mouse_norm[0] * width, mouse_norm[1] * height)
        world_radius = controls.radius / camera.zoom

        return FrameIntent(
            ring_norm=self.brush_anchor if gesture is Gesture.BRUSH_SIZE else mouse_norm,
            world_x=world_x, world_y=world_y, world_radius=world_radius,
            # A brush drag that crosses the panel pauses there: the user cannot see what it does
            spawn=gesture is Gesture.SPAWN and not over_ui, erase=gesture is Gesture.ERASE and not over_ui,
            spawn_count=max(1, int(math.pi * (controls.radius ** 2) * controls.spawn_density)),
            held=not started, erase_ended=gesture_before is Gesture.ERASE and (started or gesture is not Gesture.ERASE),
        )
