"""
What the menus contain, as tables. A row is a command (ui.commands), or a MenuRow for what depends on the settings or on the
files that there are, and so cannot be one.
"""
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import NamedTuple

from particle_mesh.ui.kit.model import Action
from particle_mesh.ui.session import Session


@dataclass(frozen=True)
class MenuRow:
    """A kit.model.Action that is no command."""
    id: str
    label: str
    help: str
    command: Callable[[], None]
    icon: str | None = None
    ticked: bool = False
    shortcut: str = ""

    def run(self) -> None:
        self.command()

    def enabled(self) -> bool:
        return True

    def active(self) -> bool:
        return self.ticked


class MenuGroup(NamedTuple):
    title: str                      # "": none
    # The ids of commands, or actions. Call it when the menu opens, not in every frame. Empty: leave the group out
    rows: Callable[[Session], Sequence[str | Action]]


def frame_rates(session: Session) -> list[MenuRow]:
    """The caps that can be chosen."""
    def row(cap):
        return MenuRow(f"fps_cap.{cap:g}", f"At most {cap:g} FPS" if cap else "No limit",
                       "Every frame simulates the same time, so more of them make the simulation run faster",
                       lambda: session.set_fps_cap(cap), ticked=session.controls.fps_cap == cap)
    return [row(cap) for cap in session.fps_caps]


def pictures(session: Session) -> list[str | MenuRow]:
    """The file dialog, and what is in the working folder now."""
    chosen = session.pictures.image and session.pictures.image.path
    return ["image.browse", *(MenuRow(f"image.{name}", name, "Place this one next",
                                      lambda path=path: session.pictures.choose(path), "image", ticked=path == chosen)
                              for path, name in session.pictures.offered())]


# Of the tool that places one of them
PICTURE_MENU: tuple[MenuGroup, ...] = (MenuGroup("Pictures", pictures),
                                       MenuGroup("Of this scene", lambda session: ["picture.scene"]))
# Comes before the next one in a window that is too small for these buttons
EDIT_MENU: tuple[MenuGroup, ...] = (MenuGroup("", lambda session: ["clear", "restart"]),)
# What has no place of its own
MORE_MENU: tuple[MenuGroup, ...] = (
    MenuGroup("File", lambda session: ["save", "save_as", "open", "picture.scene", "picture.window"]),
    MenuGroup("Frame rate", frame_rates),
    MenuGroup("Interface size", lambda session: ["ui_scale.larger", "ui_scale.smaller", "ui_scale.reset", "toggle_panel"]),
    MenuGroup("", lambda session: ["start.keep", "settings.reset", "reset_view", "quit"]),
)
