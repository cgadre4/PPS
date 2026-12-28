"""
The cards of the UI kit (ui.kit) as a layer of the router. So far only what the ImGui panel cannot show: the legend, and the
button that brings the panel back.
"""
import math
from collections.abc import Sequence

from particle_mesh.number_text import format_number
from particle_mesh.render.compose import UiPlane
from particle_mesh.render.legend import Legend, LegendRamp
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.ui.adapters import CommandAction
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import KeyPress, PointerState
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.kit.widgets.buttons import IconButton
from particle_mesh.ui.kit.widgets.readouts import ColorBar
from particle_mesh.ui.session import Session

# In logical pixels
BUTTON, PAD = 36, 4             # a button, and what is around it on its card
LEGEND, LEGEND_H = 280, 44
AWAY = -1.0                     # no place of the screen
READ_AGAIN = 0.25               # seconds: the numbers of a scale that moves cannot be read any faster


class CardsLayer:
    def __init__(self, session: Session):
        self.session = session
        self.ui = Ui(session.camera.width, session.camera.height)
        self._ramp, self._colors = LegendRamp(), None
        self._legend: Legend | None = None          # as it is shown
        self._read_at = -math.inf
        color, side, window = T.SURFACE if session.renderer.frosted else T.SURFACE_SOLID, BUTTON + 2 * PAD, self.ui.window
        self.opener = Panel("opener", Rect(T.MD, T.MD, side, side), [
            IconButton("toggle_panel", Rect(PAD, PAD, BUTTON, BUTTON), CommandAction(session, "toggle_panel"))], color=color)
        w, h = LEGEND + 2 * T.LG, LEGEND_H + 2 * T.SM
        self.legend = Panel("legend", Rect(window.w - T.MD - w, window.h - T.MD - h, w, h), [
            ColorBar("legend", Rect(T.LG, T.SM, LEGEND, LEGEND_H), lambda: self._colors, lambda: self._legend.quantity,
                     lambda: legend_ticks(self._legend), lambda: self._legend.unit)], color=color)
        self.legend.visible = False
        self.ui.panels += [self.opener, self.legend]
        self._follow_panel()

    def _follow_panel(self):
        self.opener.visible = not self.session.controls.ui_open

    def _follow_legend(self, time):
        now, scale = self.session.legend, self.session.renderer.scale
        self._colors = self._ramp.poll(scale)
        self.legend.visible = now is not None and self._colors is not None
        if now is not None and (time >= self._read_at or self._legend is None or now.quantity != self._legend.quantity):
            self._legend, self._read_at = now, time + READ_AGAIN

    def hit(self, x: float, y: float) -> bool:
        self._follow_panel()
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
        self._follow_panel()
        self._follow_legend(time)
        self.ui.refresh(time)
        for dirty in self.ui.take_dirty():
            if dirty.layer == "cards":
                interface.put(dirty)
            else:
                interface.show(dirty.layer, dirty)
        for layer, opacity in self.ui.opacity.items():
            interface.place(layer, opacity)


def legend_ticks(legend: Legend) -> list[tuple[float, str]]:
    """The numbers under the colours: at both ends and halfway along them."""
    low, high = legend.low, legend.high
    middle = math.sqrt(low * high) if legend.scale == "log" and low > 0.0 else (low + high) / 2.0
    return [(at, format_number(value)) for at, value in ((0.0, low), (0.5, middle), (1.0, high))]
