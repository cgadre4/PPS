"""
Keyboard and mouse: key presses run commands (ui.keymap says which), mouse gestures (ui.gestures) move the camera, size the
brush and paint or erase. Zoom is the mouse wheel (towards the cursor; Taichi 1.7 GGUI has no wheel events, so ui/win32.py
reads them from the Windows message loop), Ctrl+left drag, or the up/down arrows; brush size is Ctrl+right drag.
"""
import math
import time
from collections.abc import Callable, Iterable
from dataclasses import dataclass

import taichi as ti

from particle_mesh.render.camera import EASE_SECONDS
from particle_mesh.ui import commands, keymap
from particle_mesh.ui.gestures import Gesture, PanelGuard, Tap, TypingGuard
from particle_mesh.ui.session import Session
from particle_mesh.ui.win32 import KeyPress, WindowHook

# What GGUI calls the keys it can report, and what the rest of the program calls them (ui.win32.KEY_NAMES)
GGUI_KEYS = {**{letter: letter for letter in "abcdefghijklmnopqrstuvwxyz"}, ti.ui.UP: "up", ti.ui.DOWN: "down",
             ti.ui.LEFT: "left", ti.ui.RIGHT: "right", ti.ui.SPACE: "space", ti.ui.RETURN: "enter", ti.ui.TAB: "tab",
             ti.ui.BACKSPACE: "backspace", ti.ui.ESCAPE: "escape"}
_GGUI_NAMES = {name: key for key, name in GGUI_KEYS.items()}
# What is read as held down or not, with and without a window hook
HELD_KEYS = (ti.ui.CTRL, ti.ui.SHIFT, ti.ui.SPACE, ti.ui.UP, ti.ui.DOWN, ti.ui.LMB, ti.ui.RMB, ti.ui.MMB)
# The keys of commands, and those that begin and end a text field (TypingGuard), for windows without one
COMMAND_KEYS = tuple(dict.fromkeys([_GGUI_NAMES[chord.key] for chord, _ in keymap.KEYMAP if chord.key in _GGUI_NAMES]
                                   + [ti.ui.TAB, ti.ui.RETURN]))
# Drag sensitivity: zoom / brush radius scale by exp(DRAG_RATE * vertical drag in window heights)
DRAG_RATE = 5.0
# Up/Down arrow zoom speed, ln(zoom factor) per second: 1.02x per frame at 120 FPS, now independent of the frame rate
KEY_ZOOM_RATE = 120.0 * math.log(1.02)
# Longest frame time that key zoom and brush count (after a stalled frame neither may jump)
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
    held: bool              # no button has gone down in this frame: the drag, if there is one, is not new
    seconds: float          # since the previous frame, at most MAX_KEY_DT
    panel_number: int       # for Panel.render, from gestures.PanelGuard


class InputController:
    def __init__(self, window: ti.ui.Window, hook: WindowHook | None = None, wheel: Callable[[], float] | None = None,
                 clock: Callable[[], float] = time.perf_counter):
        """hook: reports the wheel and every key; None: there is no wheel, and only the keys that GGUI knows. Where the key
        presses come from is decided here, once: a key must never count twice. wheel: the notches since its last call, if
        not the hook has them. clock: seconds, for everything that is to go at the same speed whatever the frame rate."""
        self.window = window
        self.hook = hook
        self.wheel = wheel or (hook.take_wheel if hook is not None else lambda: 0.0)
        self.keys = KeyEdges(window, dict.fromkeys(HELD_KEYS + (COMMAND_KEYS if hook is None else ())))
        self.typing = TypingGuard()
        self.space = Tap()
        self.panel_guard = PanelGuard()
        self.zoom_anchor = (0.5, 0.5)     # normalised cursor position where the zoom drag started
        self.brush_anchor = (0.5, 0.5)    # normalised cursor position where the brush resize drag started
        self.prev_mouse_norm = (0.0, 0.0)
        self.clock = clock
        self._last_time = None

    def _presses(self):
        """The keys that went down since the last frame."""
        if self.hook is None:
            return self.keys.presses()
        # "?" lies on another key in every country, so only the typed text tells
        return self.hook.take_keys() + [KeyPress("?")] * ("?" in self.hook.take_text())

    def _frame_dt(self):
        """Seconds since the previous frame (1/120 on the first one), at most MAX_KEY_DT."""
        now = self.clock()
        dt = 1.0 / 120.0 if self._last_time is None else now - self._last_time
        self._last_time = now
        return min(max(dt, 0.0), MAX_KEY_DT)

    def process(self, session: Session) -> FrameIntent:
        """Reads this frame's input, runs the commands of its keys, moves the camera, and returns the brush action."""
        keys, camera, window, controls = self.keys, session.camera, self.window, session.controls
        width, height, ui_w = camera.width, camera.height, session.settings.ui_width

        # Capture key states
        dt = self._frame_dt()
        keys.update()
        # GGUI knows only the left one, ImGui both
        ctrl_pressed = keys.held(ti.ui.CTRL) or (self.hook is not None and self.hook.ctrl_held())
        space_pressed = keys.held(ti.ui.SPACE)
        mouse_norm = window.get_cursor_pos()

        # Who gets the mouse, judged by the panel as the user last saw it: before this frame shows or hides it
        panel_was_open = controls.ui_open
        on_arrow = mouse_norm[0] <= ARROW_MAX_X and mouse_norm[1] >= ARROW_MIN_Y
        over_ui = mouse_norm[0] <= ui_w if panel_was_open else on_arrow
        gesture_before = session.gesture.owner
        buttons = (ti.ui.LMB, ti.ui.RMB, ti.ui.MMB)
        started = session.gesture.update(*map(keys.held, buttons), ctrl_pressed, space_pressed, over_ui)
        if gesture_before is Gesture.ERASE and (started or session.gesture.owner is not Gesture.ERASE):
            session.engine.end_erasing()        # before any command: undo brings back what the engine knew then
        if started and on_arrow and not panel_was_open and keys.pressed(ti.ui.LMB):
            commands.run(session, "toggle_panel")       # a click on the "show panel" arrow

        # The keys of commands, unless they are being typed into a slider. Space only counts once it is let go
        mouse_pressed = any(map(keys.pressed, buttons))
        presses = self.typing.filter(self._presses(), mouse_pressed, ctrl_pressed, over_ui, panel_was_open)
        for press in presses:
            command = keymap.command_for(press)
            if command is not None and press.key != "space":
                commands.run(session, command)
        space = any(keymap.command_for(press) and press.key == "space" for press in presses)
        if self.space.update(space, space_pressed, mouse_pressed, self._last_time):
            commands.run(session, keymap.command_for(KeyPress("space")))
        gesture = session.gesture.owner                 # a command may have cancelled it
        self.panel_guard.update(keys.pressed(ti.ui.LMB), keys.held(ti.ui.LMB), mouse_norm[0] * width,
                                (1.0 - mouse_norm[1]) * height, ui_w * width, height, controls.ui_open)
        window.get_events()             # GGUI keeps them until somebody takes them

        # Keyboard zoom about the cursor, at a fixed rate per second
        key_zoom = 0 if self.typing.active else keys.held(ti.ui.UP) - keys.held(ti.ui.DOWN)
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
            elif dy != 0.0:             # held still it must not end a glide
                camera.zoom_around_mouse(self.zoom_anchor[0] * width, self.zoom_anchor[1] * height,
                                         math.exp(dy * DRAG_RATE))
        elif gesture is Gesture.BRUSH_SIZE:
            # Drag up grows the brush. The ring stays where the drag started, so that its size can be judged against the
            # scene instead of chasing the cursor
            if started:
                self.brush_anchor = mouse_norm
            else:
                session.set_param("brush_radius", controls.radius * math.exp(dy * DRAG_RATE))
        self.prev_mouse_norm = mouse_norm

        # Wheel zoom towards the cursor; over the panel the wheel belongs to ImGui (scrolling)
        notches = self.wheel()
        if notches and not over_ui:
            camera.zoom_around_mouse(mouse_norm[0] * width, mouse_norm[1] * height, WHEEL_ZOOM_STEP ** notches, EASE_SECONDS)
        session.move_camera(dt)

        # Translate cursor to simulation coordinates, of the picture that this frame draws
        world_x, world_y = camera.screen_to_world(mouse_norm[0] * width, mouse_norm[1] * height)
        world_radius = controls.radius / camera.zoom

        return FrameIntent(
            ring_norm=self.brush_anchor if gesture is Gesture.BRUSH_SIZE else mouse_norm,
            world_x=world_x, world_y=world_y, world_radius=world_radius,
            # A brush drag that crosses the panel pauses there: the user cannot see what it does
            spawn=gesture is Gesture.SPAWN and not over_ui, erase=gesture is Gesture.ERASE and not over_ui,
            spawn_count=max(1, int(math.pi * (controls.radius ** 2) * controls.spawn_density)),
            held=not started, seconds=dt,
            panel_number=self.panel_guard.number,
        )
