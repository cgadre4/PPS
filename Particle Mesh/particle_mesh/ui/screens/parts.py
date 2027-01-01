"""
What the cards are made of: the rows of the tables as actions and values, and the few shapes that several cards have.
"""
from collections.abc import Callable, Iterable, Sequence

from particle_mesh.ui.adapters import CommandAction, MenuAction, ParamValue
from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.layout import Rect, Row
from particle_mesh.ui.kit.model import DIVIDER, Action, heading
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.kit.widgets.base import Live, Widget, current
from particle_mesh.ui.kit.widgets.buttons import IconButton
from particle_mesh.ui.kit.widgets.readouts import Divider
from particle_mesh.ui.kit.widgets.sliders import InlineSlider, Slider
from particle_mesh.ui.menus import MenuGroup
from particle_mesh.ui.readouts import Readings
from particle_mesh.ui.session import Session

BUTTON = 36


class Parts:
    """The session as the cards want it. They hold nothing of their own, but for which of them are open (`opened`) and which
    sections are not (`folded`)."""

    def __init__(self, session: Session, ui: Ui, opened: set[str] | None = None, folded: set[str] | None = None,
                 one_at_a_time: bool = False):
        """opened, folded: as they were before. This changes them. one_at_a_time: there is room for one open card only."""
        self.session, self.ui = session, ui
        self.readings = Readings(session)
        self.color = T.SURFACE if session.renderer.frosted else T.SURFACE_SOLID
        self.opened: set[str] = set() if opened is None else opened
        self.one_at_a_time = one_at_a_time
        self.folded: set[str] = set() if folded is None else folded
        self._number_widths: dict[tuple, float] = {}

    def action(self, id: str, label: Callable[[], str] | None = None, icon: Callable[[], str] | None = None) -> CommandAction:
        """label, icon: if its button does not always say and show the same."""
        return CommandAction(self.session, id, label=label, icon=icon)

    def options(self, ids: Iterable[str]) -> list[CommandAction]:
        """Commands that stand side by side."""
        return [CommandAction(self.session, id, short=True) for id in ids]

    def value(self, key: str) -> ParamValue:
        return ParamValue(self.session, key)

    def slider(self, key: str, place: Rect) -> Slider:
        """For a parameter. Grey while that does nothing."""
        value = self.value(key)
        return Slider(key, place, value, enabled=value.enabled)

    def reading(self, key: str) -> Callable[[], str]:
        """The text of a readout, for a widget that asks in every frame."""
        return lambda: self.readings.text(key)

    def width(self, text: str, role: str) -> float:
        """How wide a text is, in logical pixels, at the size of this screen."""
        return fonts.text_width(text, role, self.ui.scale) + 1

    def number_width(self, key: str) -> float:
        """How wide the number of a parameter gets, whatever its value. Asked for with every change of the bar of the tool,
        and slow to find out."""
        value = self.value(key)
        kind = key, self.session.engine.potential_type, value.spec
        if kind not in self._number_widths:
            texts = (value.text(value.from_unit(i / 40)) for i in range(41))
            self._number_widths[kind] = max(self.width(text, "strong") for text in texts)
        return self._number_widths[kind]

    def flip(self, card: str) -> None:
        """Opens or closes one of the cards that are not always there."""
        if self.one_at_a_time:
            self.opened &= {card}
        self.opened ^= {card}


class OpenMenu:
    """The action of a button that opens a menu. Its id is the key of that button."""

    def __init__(self, parts: Parts, id: str, label: Live[str], help: str, groups: Sequence[MenuGroup],
                 icon: Live[str | None]):
        self.id, self.help, self.shortcut = id, help, ""
        self._parts, self._label, self._icon, self._groups = parts, label, icon, groups

    @property
    def label(self) -> str:
        return current(self._label)

    @property
    def icon(self) -> str | None:
        return current(self._icon)

    def run(self) -> None:
        ui = self._parts.ui
        button, card = ui.rect_of(self.id), ui.find(self.id).panel.rect
        below = button._replace(y=card.y, h=card.h)             # not over the rest of the card
        ui.open_menu(below, menu_rows(self._parts.session, self._groups))

    def enabled(self) -> bool:
        return True

    def active(self) -> bool:
        return False


def menu_rows(session: Session, groups: Sequence[MenuGroup]) -> list[Action]:
    """The rows of a menu as they are now."""
    rows: list[Action] = []
    for group in groups:
        if found := group.rows(session):
            rows.append(heading(group.title) if group.title else DIVIDER)
            rows += [MenuAction(session, row) if isinstance(row, str) else row for row in found]
    return rows


# ---------------------------------------------------------------------- shapes

def icon_buttons(row: Row, *actions: Action, size: float = BUTTON) -> list[Widget]:
    return [IconButton(action.id, row.take(size, size), action) for action in actions]


def line(row: Row, key: str, height: float = 24, margin: float = 6) -> Divider:
    """Between two groups of a bar."""
    row.skip(margin)
    divider = Divider(key, row.take(1, height))
    row.skip(margin)
    return divider


def inline_slider(parts: Parts, row: Row, key: str, track: float, gap: float | None = None) -> InlineSlider:
    """A slider for a bar, `track` pixels long without its label and its number."""
    value = parts.value(key)
    number = parts.number_width(key) + 3
    width = parts.width(value.label, "label") + 14 + track + 10 + number
    return InlineSlider(key, row.take(width, T.CTRL_H, gap=gap), value, number, enabled=value.enabled)
