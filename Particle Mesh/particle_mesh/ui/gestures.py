"""
What presses mean while something else is going on: who owns a mouse drag, whether a key was tapped, whether the keyboard
belongs to a text field, and whether the user has moved the panel.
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
    Keeps what the user types into a slider away from the commands. ImGui turns a slider into a text field on Ctrl + click,
    and on Tab while the panel has the focus, and does not tell us; but everybody sees the same keys: "-" would slow the
    simulation down. So from then on the keyboard belongs to ImGui, until Enter, Esc or the next press of a mouse button.
    Another Tab does not end it, because ImGui moves on to the next field.
    """

    def __init__(self):
        self.active = False
        self._focused = True            # the panel has ImGui's focus: when it appears, and after a click on it
        self._was_open = True

    def filter(self, presses: Sequence[KeyPress], mouse_pressed: bool, ctrl: bool, over_ui: bool,
               is_open: bool) -> list[KeyPress]:
        """One frame of input: the key presses that are for the commands. mouse_pressed: a button went down in this frame,
        with or without Ctrl, over the panel or not. is_open: whether the panel is shown."""
        if is_open and not self._was_open:
            self._focused = True
        self._was_open = is_open
        if mouse_pressed:
            self._focused = over_ui and is_open
            self.active = ctrl and self._focused
        ours = []
        for press in presses:
            if self.active:
                self.active = press.key not in ("enter", "escape")      # that one still was for the text field
            elif press.key == "tab" and self._focused and is_open:
                self.active = True
            else:
                ours.append(press)
        return ours


class PanelGuard:
    """
    Keeps the panel where the program believes it to be, at the left edge. ImGui lets the user drag it away, resize it and
    fold it up, and GGUI offers no way to forbid that or to undo it: it gives a window its place once per name. So after a
    press that can have done any of these the panel gets a new name, which is a new window in the old place, scrolled to the
    top. No name is used twice, because its window would come back where it was left.
    A drag by the panel's empty background moves it too, but looks like one of a slider beyond its end. Hiding and showing
    the panel repairs that.
    """
    HANDLE = 21.0           # height of the title bar and size of the resize corner in pixels, a little generous

    def __init__(self):
        self.number = 0             # of the window, for its name
        self._was_open = True
        self._grabbed = False       # the button went down on the title bar or the corner and has not come up yet

    def update(self, pressed: bool, held: bool, x: float, y: float, width: float, height: float, is_open: bool) -> None:
        """One frame of input. pressed, held: the left button has gone down in this frame, is down. (x, y): the cursor, in
        pixels from the panel's upper left corner. width, height: the panel's size. is_open: whether it is shown."""
        if pressed and self._was_open and 0.0 <= x <= width:
            self._grabbed = y <= self.HANDLE or (x >= width - self.HANDLE and y >= height - self.HANDLE)
        released = self._grabbed and not held
        if released:
            self._grabbed = False
        if released or (is_open and not self._was_open):
            self.number += 1
        self._was_open = is_open
