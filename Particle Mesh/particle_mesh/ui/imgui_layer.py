"""
The ImGui panel (ui.panel) as a layer of the router.
"""
from collections.abc import Sequence

from particle_mesh.ui import commands
from particle_mesh.ui.gestures import PanelGuard, TypingGuard
from particle_mesh.ui.kit.events import KeyPress, PointerState
from particle_mesh.ui.router import Router
from particle_mesh.ui.session import Session

# Clickable "show panel" arrow in the top-left corner, as parts of the window's width and height
ARROW_WIDTH, ARROW_HEIGHT = 0.04, 0.05


class ImGuiLayer:
    """The panel as the topmost layer of the user interface. ImGui reads the mouse and the keys on its own; this only keeps
    from the others what was meant for it."""

    def __init__(self, session: Session):
        self.session = session
        self.router: Router | None = None       # the one that it is a layer of; whoever makes it sets this
        self.typing = TypingGuard()
        self.guard = PanelGuard()
        self._state = PointerState(0.0, 0.0)
        self._pressed = False                   # the left button has gone down on the panel in this frame
        self._was_open = True                   # when this frame began, and so on the screen

    @property
    def _width(self):
        return self.session.settings.ui_width * self.session.camera.width

    def hit(self, x: float, y: float) -> bool:
        camera = self.session.camera
        if self.session.controls.ui_open:
            return x <= self._width
        return x <= ARROW_WIDTH * camera.width and y <= ARROW_HEIGHT * camera.height

    def pointer(self, state: PointerState, active: bool) -> None:
        self._pressed = state.left and not self._state.left
        self._state, self._was_open = state, self.session.controls.ui_open
        if self._pressed and not self._was_open:            # a click on the arrow
            commands.run(self.session, "toggle_panel")

    def keys(self, presses: Sequence[KeyPress], text: str) -> Sequence[KeyPress]:
        return self.typing.filter(presses, self.router.pressed, self._state.ctrl, self.router.over(self), self._was_open)

    def takes_keys(self) -> bool:
        return self.typing.active

    def cancel(self) -> bool:
        return False

    def number(self) -> int:
        """For Panel.render. Call it once per frame, after the router: a command may have shown or hidden the panel."""
        self.guard.update(self._pressed, self._state.left, self._state.x, self._state.y, self._width,
                          self.session.camera.height, self.session.controls.ui_open)
        return self.guard.number
