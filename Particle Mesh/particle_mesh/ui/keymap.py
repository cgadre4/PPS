"""
Which key runs which command (ui.commands), and the list of all keys and mouse gestures that the help shows.
Every command that has keys has one that GGUI reports by itself (ui.input.GGUI_KEYS): without the window hook of ui.win32
the others do nothing. The digits are free on purpose: tools will use them.
"""
from collections.abc import Mapping
from typing import NamedTuple

from particle_mesh.ui import commands
from particle_mesh.ui.commands import COMMANDS
from particle_mesh.ui.kit.events import KeyPress
from particle_mesh.ui.session import Session


class Chord(NamedTuple):
    """A key with its modifiers. key: a name from ui.win32.KEY_NAMES, or "?", which is a key of its own on no keyboard."""
    key: str
    ctrl: bool = False
    shift: bool = False


# Sorted as the help lists them
KEYMAP: tuple[tuple[Chord, str], ...] = (
    (Chord("space"), "play_pause"),                     # when it is let go: ui.gestures.Tap
    (Chord("n"), "single_step"), (Chord("period"), "single_step"),
    (Chord("minus"), "slower"), (Chord("j"), "slower"),
    (Chord("plus"), "faster"), (Chord("plus", shift=True), "faster"), (Chord("k"), "faster"),   # shifted on some keyboards
    (Chord("z", ctrl=True), "undo"), (Chord("u"), "undo"),
    (Chord("y", ctrl=True), "redo"), (Chord("z", ctrl=True, shift=True), "redo"), (Chord("y"), "redo"),
    (Chord("c"), "clear"),
    (Chord("t"), "restart"),
    (Chord("p"), "view_potential"),
    (Chord("f"), "arrows"),
    (Chord("v"), "color_by_next"),
    (Chord("e"), "auto_exposure"),
    (Chord("left"), "palette_previous"),
    (Chord("right"), "palette_next"),
    (Chord("g"), "fit"),
    (Chord("r"), "reset_view"),
    (Chord("m"), "toggle_panel"),
    (Chord("f1"), "help"), (Chord("h"), "help"), (Chord("?"), "help"),
    (Chord("escape"), "cancel"),
    (Chord("q", ctrl=True), "quit"),
)
_COMMAND_OF: Mapping[Chord, str] = dict(KEYMAP)

# What the mouse and keys that are held down do. They are no commands: ui.canvas_layer has them
GESTURES: tuple[tuple[str, str], ...] = (
    ("Left button", "Paint"),
    ("Right button", "Erase"),
    ("Middle drag, Space + left drag", "Pan"),
    ("Wheel, Ctrl + left drag, Up/Down", "Zoom"),
    ("Ctrl + right drag", "Brush size"),
)

_SHOWN = {"plus": "+", "minus": "-", "period": ".", "escape": "Esc"}


def command_for(press: KeyPress) -> str | None:
    """The id of the command that a key press runs, if any. Keys that repeat because they are held down run nothing."""
    return None if press.repeat else _COMMAND_OF.get(Chord(press.key, press.ctrl, press.shift))


def run(session: Session, press: KeyPress) -> None:
    """Run the command of a key press, if it has one."""
    command = command_for(press)
    if command is not None:
        commands.run(session, command)


def chord_text(chord: Chord) -> str:
    """"Ctrl+Z". Shift is left out where it only belongs to typing the character."""
    shift = chord.shift and chord.key not in _SHOWN
    return "Ctrl+" * chord.ctrl + "Shift+" * shift + _SHOWN.get(chord.key, chord.key.capitalize())


def shortcut(command_id: str) -> str:
    """The keys of a command, "" if it has none."""
    return ", ".join(dict.fromkeys(chord_text(chord) for chord, id_ in KEYMAP if id_ == command_id))


def help_lines() -> list[tuple[str, str]]:
    """(keys, what they do) for everything: the mouse first, then the commands in the order of KEYMAP."""
    return [*GESTURES, *((shortcut(id_), COMMANDS[id_].label) for id_ in dict.fromkeys(id_ for _, id_ in KEYMAP))]
