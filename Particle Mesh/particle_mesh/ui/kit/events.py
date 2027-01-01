"""What goes into the UI (pointer and keys of one frame) and what comes out of it (rectangles of changed pixels)."""
from typing import NamedTuple

import numpy as np


class Wheel(NamedTuple):
    """How far the wheel was turned, in notches: up is positive, and fine wheels and touchpads have fractions. By the
    key that was down with it; Ctrl goes before Shift."""
    plain: float = 0.0
    ctrl: float = 0.0
    shift: float = 0.0


class PointerState(NamedTuple):
    """The mouse in one frame. x and y in screen pixels, y down; time in seconds."""
    x: float
    y: float
    left: bool = False
    right: bool = False
    middle: bool = False
    ctrl: bool = False
    shift: bool = False
    wheel: Wheel = Wheel()
    time: float = 0.0
    space: bool = False         # the space bar is down: with a drag it moves the view


class KeyPress(NamedTuple):
    """A key that went down. The names, whatever the modifiers: "a".."z", "0".."9", "space", "enter", "escape", "tab",
    "backspace", "delete", "left", "right", "up", "down", "home", "end", "f1".., "plus", "minus", "period"."""
    key: str
    ctrl: bool = False
    shift: bool = False
    repeat: bool = False        # it was down before: the keyboard repeats it


class Dirty(NamedTuple):
    """A rectangle that changed. `layer` "cards" is one image of the size of the screen. Every other layer is a popover,
    whose image lies in the box `of`. A part with another box than before takes the place of what the layer showed, and
    an empty array means that it is gone. What changes the cards and is too large for one frame comes in parts that
    belong `together`: none of them may be shown before the one that is the `last`. eases: from what was there to all of
    that little by little, as Cards.before says."""
    layer: str
    x: int                      # screen pixels
    y: int
    pixels: np.ndarray          # (h, w, 4) premultiplied RGBA8, contiguous
    of: tuple[int, int, int, int]           # x0, y0, x1, y1 of the whole layer
    together: bool = False
    last: bool = True
    eases: bool = False


class Touch(NamedTuple):
    """The left button on a widget. x and y in the panel's logical pixels, perhaps outside the widget in a drag."""
    x: float
    y: float
    shift: bool = False
    double: bool = False        # the second press of a double click


class Tip(NamedTuple):
    """What a tooltip says."""
    title: str
    help: str = ""
    shortcut: str = ""
