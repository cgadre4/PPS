"""
Which key runs which command (ui.commands), and what the help shows of keys and mouse.
Every command that has keys has one that GGUI reports by itself (ui.input.GGUI_KEYS): without the window hook of ui.win32
the others do nothing. Only the tools, the size of the interface and the pictures have none: GGUI knows neither digits nor plus,
minus and F12.
"""
from typing import NamedTuple

from particle_mesh.ui import commands, tools
from particle_mesh.ui.kit.events import KeyPress
from particle_mesh.ui.session import Session


class Chord(NamedTuple):
    """A key with its modifiers. key: a name from ui.win32.KEY_NAMES, or "?", which is a key of its own on no keyboard."""
    key: str
    ctrl: bool = False
    shift: bool = False


# Besides the keys of the tools. Sorted as the help lists them
_KEYS: tuple[tuple[Chord, str], ...] = (
    (Chord("space"), "play_pause"),                     # when it is let go: ui.router.Tap
    (Chord("n"), "single_step"), (Chord("period"), "single_step"),
    (Chord("minus"), "slower"), (Chord("j"), "slower"),
    (Chord("plus"), "faster"), (Chord("plus", shift=True), "faster"), (Chord("k"), "faster"),   # shifted on some keyboards
    (Chord("z", ctrl=True), "undo"), (Chord("u"), "undo"),
    (Chord("y", ctrl=True), "redo"), (Chord("z", ctrl=True, shift=True), "redo"), (Chord("y"), "redo"),
    (Chord("c"), "clear"),
    (Chord("t"), "restart"),
    (Chord("b"), "start.keep"),
    (Chord("w"), "walls"),
    (Chord("n", ctrl=True), "scene.gallery"),
    (Chord("s", ctrl=True), "save"),
    (Chord("s", ctrl=True, shift=True), "save_as"),
    (Chord("o", ctrl=True), "open"),
    (Chord("f12"), "picture.scene"), (Chord("f12", shift=True), "picture.window"),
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
    (Chord("plus", ctrl=True), "ui_scale.larger"), (Chord("plus", ctrl=True, shift=True), "ui_scale.larger"),
    (Chord("minus", ctrl=True), "ui_scale.smaller"),
    (Chord("0", ctrl=True), "ui_scale.reset"),
    (Chord("escape"), "cancel"),
    (Chord("q", ctrl=True), "quit"),
)


def build() -> tuple[tuple[Chord, str], ...]:
    """The table. For tests that change the one of the tools."""
    return (*((Chord(tool.digit), f"tool.{key}") for key, tool in tools.TOOLS.items()), *_KEYS)


KEYMAP: tuple[tuple[Chord, str], ...] = build()

# What the mouse and keys that are held down do. They are no commands: ui.canvas_layer has them
GESTURES: tuple[tuple[str, str], ...] = (
    ("Left button", "Use the tool"),
    ("Right button", "Erase"),
    ("Middle drag, Space + left drag", "Pan"),
    ("Wheel", "Zoom to the pointer"),
    ("Ctrl + wheel", "Density, heat or strength"),
    ("Shift + wheel", "Size"),
    ("Ctrl + left drag, Up/Down", "Smooth zoom"),
    ("Ctrl + right drag", "Size, or mass of a pin"),
    ("Shift + drag a slider", "Fine steps"),
    ("Double click a slider", "Back to its default"),
    ("Click its number", "Type a value"),
)

_SHOWN = {"plus": "+", "minus": "-", "period": ".", "escape": "Esc"}


def command_for(press: KeyPress) -> str | None:
    """The id of the command that a key press runs, if any. Keys that repeat because they are held down run nothing."""
    return None if press.repeat else dict(KEYMAP).get(Chord(press.key, press.ctrl, press.shift))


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


def help_groups() -> dict[str, list[tuple[str, str]]]:
    """What the help shows, by title: (keys, what they do). First the mouse, then every command that has keys, in the groups
    of their table. In this order they fill columns of about the same height."""
    groups = {"Mouse": list(GESTURES), "Time": [], "Tools": []}
    for id_ in dict.fromkeys(id_ for _, id_ in KEYMAP):
        command = commands.COMMANDS[id_]
        groups.setdefault(command.group, []).append((shortcut(id_), command.short or command.label))
    return groups
