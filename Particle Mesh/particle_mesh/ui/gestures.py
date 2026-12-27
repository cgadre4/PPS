"""
What presses mean while something else is going on: who owns a mouse drag, whether a key was tapped, and whether the keyboard belongs to a text field.
Pure logic: no window, no camera.
"""
import enum
from collections.abc import Sequence

from particle_mesh.ui.win32 import KeyPress


class Gesture(enum.Enum):
    """What a mouse button that is held down does."""
    UI = enum.auto()            # the press was over the panel or the "show panel" arrow
    PAN = enum.auto()
    ZOOM = enum.auto()
    BRUSH_SIZE = enum.auto()
    SPAWN = enum.auto()
    ERASE = enum.auto()


class GestureTracker:
    """Whoever gets the press keeps the gesture until that button is released."""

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

    def cancel(self) -> bool:
        """End a drag in the scene although its button is still down; the next one needs a press of its own. Returns
        whether there was one. The panel's own drags go on: they are none of our business."""
        if self.owner is None or self.owner is Gesture.UI:
            return False
        self.owner = self._button = None
        return True

    @staticmethod
    def _scene_gesture(button, ctrl, space):
        left, middle = button == 0, button == 2
        if middle or (left and space):
            return Gesture.PAN
        if ctrl:
            return Gesture.ZOOM if left else Gesture.BRUSH_SIZE
        return Gesture.SPAWN if left else Gesture.ERASE


class Tap:
    """Tells a tap on a key from holding it for something else: Space pauses, but together with a drag it pans."""
    SECONDS = 0.25          # held for longer, it was no tap

    def __init__(self):
        self._since = None          # when the press began that may still become a tap

    def update(self, pressed: bool, held: bool, used: bool, now: float) -> bool:
        """One frame of input. Returns True when a tap has ended. pressed: the key went down since the last frame; it may
        already be up again. held: it is down. used: something else has happened that the key may have been meant for."""
        if pressed:
            self._since = now
        if self._since is None or used:
            self._since = None
            return False
        if held:
            return False
        since, self._since = self._since, None
        return now - since < self.SECONDS


class TypingGuard:
    """
    Keeps what the user types into a slider away from the commands. ImGui turns a slider into a text field on Ctrl + click
    and does not tell us, but everybody sees the same keys: "-" would slow the simulation down. So after a Ctrl + press on
    the panel the keyboard belongs to ImGui, until Enter, Esc or the next press of a mouse button. Tab does not end it,
    because ImGui may move on to the next field.
    """

    def __init__(self):
        self.active = False

    def filter(self, presses: Sequence[KeyPress], mouse_pressed: bool, ctrl: bool, on_panel: bool) -> list[KeyPress]:
        """One frame of input: the key presses that are for the commands. mouse_pressed: a button went down in this frame,
        with or without Ctrl, on the panel or not."""
        if mouse_pressed:
            self.active = ctrl and on_panel
        if not self.active:
            return list(presses)
        for i, press in enumerate(presses):
            if press.key in ("enter", "escape"):        # that one still was for the text field
                self.active = False
                return list(presses[i + 1:])
        return []
