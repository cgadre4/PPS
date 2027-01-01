"""A picture with a name and a few words on what it is: one of several to choose from."""
from collections.abc import Callable, Hashable

import numpy as np

from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Tip
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import Action
from particle_mesh.ui.kit.widgets.base import Ctx, Live, current
from particle_mesh.ui.kit.widgets.buttons import Pressable

PICTURE = 96, 54
LINES = 2                       # of the help


class PictureTile(Pressable):
    labelled = True

    def __init__(self, key: str, rect: Rect, action: Action, picture: Callable[[int, int], np.ndarray],
                 note: Live[str] = ""):
        """picture: as in Ctx.picture. note: a few words in the corner."""
        super().__init__(key, rect, action)
        self.picture, self.note = picture, note

    @property
    def chosen(self) -> bool:
        return self.action.active()

    def state(self) -> Hashable:
        return self.action.active(), self.action.help, current(self.note)

    def tip(self) -> Tip | None:
        """Only if something did not fit."""
        return Tip(self.action.label, self.action.help) if self.cut else None

    def focus_shape(self) -> tuple[Rect, float]:
        return self.rect.inset(-2), 12

    def draw(self, c: Ctx) -> None:
        x, y, w, h = self.rect
        on, active, lit = self.enabled(), self.action.active(), self.hover or self.pressed
        if active and on:
            c.fill(self.rect, T.ACCENT_SOFT_HOVER if lit else T.ACCENT_SOFT, 10)
        else:
            c.fill(self.rect, T.FILL_1 if not (lit and on) else T.FILL_3 if self.pressed else T.FILL_2, 10)
        margin = (h - PICTURE[1]) / 2
        place = Rect(x + margin, y + margin, *PICTURE)
        c.picture(place, self.picture, 6)
        if not on:
            c.fill(place, T.VEIL, 6)
        left, right = place.right + T.MD, x + w - T.MD
        note = c.text(right, y + 18, current(self.note), "caption", T.TEXT_3 if on else T.TEXT_OFF, "r")
        c.text(left, y + 18, self.action.label, "strong", T.TEXT if on else T.TEXT_OFF, room=right - left - note - T.SM)
        lines = fonts.wrap(self.action.help, "caption", right - left, c.k)
        lines[LINES - 1:] = [" ".join(lines[LINES - 1:])]
        for i, line in enumerate(lines):
            c.text(left, y + 38 + 16 * i, line, "caption", T.TEXT_2 if on else T.TEXT_OFF, room=right - left)
