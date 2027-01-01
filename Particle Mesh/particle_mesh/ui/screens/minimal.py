"""What is left when the panels are hidden: the way back, and what would otherwise surprise the user. These cards lie on a layer
of their own (Ui.cards), which has no glass. And what an empty world says."""
from collections.abc import Mapping

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Tip
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.widgets.buttons import IconButton
from particle_mesh.ui.kit.widgets.readouts import Glyph
from particle_mesh.ui.kit.widgets.text import Text
from particle_mesh.ui.screens.layout import BAR, GAP, Places
from particle_mesh.ui.screens.parts import BUTTON, Parts
from particle_mesh.ui.tools import Tool

PAD = (BAR - BUTTON) / 2
HINT = 44                       # height


def _button(parts: Parts, places: Places, command: str, position: int, primary: bool = False) -> Panel:
    """A card with one button. position: from the right edge."""
    place = places.top_right(BAR).moved(-position * (BAR + GAP), 0)
    button = IconButton(command, Rect(PAD, PAD, BUTTON, BUTTON), parts.action(command), primary=primary)
    return Panel(f"bare {command}", place, [button], color=T.SURFACE_SOLID, radius=BAR / 2 if primary else T.R_CARD)


def opener(parts: Parts, places: Places) -> Panel:
    """Brings the panels back."""
    return _button(parts, places, "toggle_panel", 0)


def paused(parts: Parts, places: Places) -> Panel:
    """The time stands still; a press lets it go on."""
    return _button(parts, places, "play_pause", 1, primary=True)


def tool_mark(parts: Parts, places: Places, tools: Mapping[str, Tool], beside: Panel) -> Panel:
    """Which tool the left button uses. beside: the card on its right, if that is shown."""
    def tool() -> Tool:
        return tools[parts.session.controls.tool]

    def build(panel: Panel) -> list[Glyph]:
        panel.place(places.top_right(BAR).moved(-(1 + beside.visible) * (BAR + GAP), 0))
        return [Glyph("tool", Rect(12, 12, 24, 24), tool().icon, T.ACCENT, Tip(tool().label, tool().help))]

    return Panel("bare tool", places.top_right(BAR), build=build, structure=lambda: (tool().key, beside.visible),
                 color=T.SURFACE_SOLID)


def empty_world(parts: Parts, places: Places) -> Panel:
    """What to do when there is nothing to see. It is so high in the scene that no card which opens at the bottom reaches it,
    and the mouse goes through it."""
    def text() -> str:
        if parts.session.controls.tool == "paint":
            return "Empty. Paint with the left button, or pick a scene"
        return "Empty. Pick a scene, or take the tool that paints"

    def build(panel: Panel) -> list[Text]:
        width, x, y = parts.width(text(), "body"), places.free.centre[0], 0.3 * places.window.h
        panel.place(Rect(round(x - width / 2 - T.LG), round(y - HINT / 2), width + 2 * T.LG, HINT))
        return [Text("empty", Rect(T.LG, 0, width, HINT), text(), color=T.TEXT_2)]

    panel = Panel("empty world", places.free, build=build, structure=text, color=parts.color)
    panel.passive = True
    return panel
