"""
Reads the keyboard and the mouse, once per frame. Taichi 1.7 GGUI has no events for the wheel and knows few keys, so
ui.win32 takes the rest from the Windows message loop. What the input means is up to ui.router and its layers.
"""
import time
from collections.abc import Callable, Iterable

import taichi as ti

from particle_mesh.ui import keymap
from particle_mesh.ui.kit.events import KeyPress, PointerState, Wheel
from particle_mesh.ui.router import Input
from particle_mesh.ui.win32 import WindowHook

# What GGUI calls the keys it can report, and what the rest of the program calls them (ui.win32.KEY_NAMES)
GGUI_KEYS = {**{letter: letter for letter in "abcdefghijklmnopqrstuvwxyz"}, ti.ui.UP: "up", ti.ui.DOWN: "down",
             ti.ui.LEFT: "left", ti.ui.RIGHT: "right", ti.ui.SPACE: "space", ti.ui.RETURN: "enter", ti.ui.TAB: "tab",
             ti.ui.BACKSPACE: "backspace", ti.ui.ESCAPE: "escape"}
_GGUI_NAMES = {name: key for key, name in GGUI_KEYS.items()}
# What is read as held down or not, with and without a window hook
HELD_KEYS = (ti.ui.CTRL, ti.ui.SHIFT, ti.ui.SPACE, ti.ui.UP, ti.ui.DOWN, ti.ui.LMB, ti.ui.RMB, ti.ui.MMB)
# The keys of commands, and those that begin and end a text field, for windows without one
COMMAND_KEYS = tuple(dict.fromkeys([_GGUI_NAMES[chord.key] for chord, _ in keymap.KEYMAP if chord.key in _GGUI_NAMES]
                                   + [ti.ui.TAB, ti.ui.RETURN]))
# Longest frame time that key zoom and brush count (after a stalled frame neither may jump)
MAX_KEY_DT = 0.1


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


class InputReader:
    def __init__(self, window: ti.ui.Window, width: int, height: int, hook: WindowHook | None = None,
                 wheel: Callable[[], float] | None = None, clock: Callable[[], float] = time.perf_counter):
        """width, height: of the window in pixels. hook: reports the wheel and every key; None: there is no wheel, and only
        the keys that GGUI knows. Where the key presses come from is decided here, once: a key must never count twice.
        wheel: without a hook, the notches since its last call. clock: seconds, for everything that is to go at
        the same speed whatever the frame rate."""
        self.window = window
        self.width, self.height = width, height
        self.hook = hook
        self.wheel = wheel or (lambda: 0.0)
        self.keys = KeyEdges(window, dict.fromkeys(HELD_KEYS + (COMMAND_KEYS if hook is None else ())))
        self.clock = clock
        self._last_time = None

    def read(self) -> Input:
        """What the user has done since the last call. Call it once per frame."""
        keys, hook = self.keys, self.hook
        before, now = self._last_time, self.clock()
        self._last_time = now
        seconds = 1.0 / 120.0 if before is None else now - before
        keys.update()
        text = hook.take_text() if hook is not None else ""
        presses = hook.take_keys() if hook is not None else keys.presses()
        # "?" lies on another key in every country, so only the typed text tells
        presses = (*presses, *[KeyPress("?")] * ("?" in text))
        self.window.get_events()        # GGUI keeps them until somebody takes them
        x, y = self.window.get_cursor_pos()
        # GGUI knows only the left one of the Ctrl keys, and of the Shift keys
        ctrl, shift = keys.held(ti.ui.CTRL) or (hook is not None and hook.ctrl_held()), keys.held(ti.ui.SHIFT)
        wheel = hook.take_wheel() if hook is not None else Wheel(
            **{"ctrl" if ctrl else "shift" if shift else "plain": self.wheel()})
        pointer = PointerState(x * self.width, (1.0 - y) * self.height, keys.held(ti.ui.LMB), keys.held(ti.ui.RMB),
                               keys.held(ti.ui.MMB), ctrl, shift, wheel, now, keys.held(ti.ui.SPACE))
        return Input(pointer, presses, text, keys.held(ti.ui.UP), keys.held(ti.ui.DOWN), min(max(seconds, 0.0), MAX_KEY_DT),
                     hook is not None and hook.take_focus_loss())
