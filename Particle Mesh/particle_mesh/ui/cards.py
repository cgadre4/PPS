"""
The cards of the UI kit (ui.kit) as a layer of the router. So far only what the ImGui panel cannot show: the button that brings
it back.
"""
from collections.abc import Sequence

from particle_mesh.render.compose import UiPlane
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.ui.adapters import CommandAction
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import KeyPress, PointerState
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.kit.widgets.buttons import IconButton
from particle_mesh.ui.session import Session

BUTTON, PAD = 36, 4             # logical pixels: a button, and what is around it on its card
AWAY = -1.0                     # no place of the screen


class CardsLayer:
    def __init__(self, session: Session):
        self.session = session
        self.ui = Ui(session.camera.width, session.camera.height)
        side = BUTTON + 2 * PAD
        self._opener = Panel("opener", Rect(T.MD, T.MD, side, side), [
            IconButton("toggle_panel", Rect(PAD, PAD, BUTTON, BUTTON), CommandAction(session, "toggle_panel"))],
            color=T.SURFACE if session.renderer.frosted else T.SURFACE_SOLID)
        self.ui.panels.append(self._opener)
        self._follow()

    def _follow(self):
        """Which cards there are."""
        self._opener.visible = not self.session.controls.ui_open

    def hit(self, x: float, y: float) -> bool:
        self._follow()
        return self.ui.covers(x, y)

    def pointer(self, state: PointerState, active: bool) -> None:
        self.ui.pointer(state if active else state._replace(x=AWAY, y=AWAY))

    def keys(self, presses: Sequence[KeyPress], text: str) -> Sequence[KeyPress]:
        return presses

    def takes_keys(self) -> bool:
        return False

    def cancel(self) -> bool:
        return False

    def draw(self, interface: UiTiles | UiPlane, time: float) -> None:
        """Once per frame, after the router: brings the cards up to date and hands over what has changed. time: seconds."""
        self._follow()
        self.ui.refresh(time)
        for dirty in self.ui.take_dirty():
            if dirty.layer == "cards":
                interface.put(dirty)
            else:
                interface.show(dirty.layer, dirty)
