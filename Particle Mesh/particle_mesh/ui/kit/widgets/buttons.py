"""Everything that is pressed once: buttons, switches and the headers that fold a section. They act when the mouse
button goes up over them, so a press can still be taken back by moving away."""
from collections.abc import Callable, Hashable

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import KeyPress, Tip, Touch
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import Action
from particle_mesh.ui.kit.widgets.base import Ctx, Glide, Widget


class Pressable(Widget):
    """A widget that runs an Action."""
    interactive = True
    labelled = False                # shows the action's label, so a tooltip has to say more than that

    def __init__(self, key: str, rect: Rect, action: Action):
        super().__init__(key, rect, Tip(action.label, action.help, action.shortcut))
        self.action = action

    def enabled(self) -> bool:
        return self.action.enabled()

    def state(self) -> Hashable:
        return self.action.active(), self.action.label, self.action.icon

    def tip(self) -> Tip | None:
        action = self.action
        if self.labelled and not (action.help or action.shortcut or self.cut):
            return None
        return Tip(action.label, action.help, action.shortcut)

    def release(self, touch: Touch, inside: bool) -> None:
        if inside:
            self.action.run()

    def key_down(self, press: KeyPress) -> bool:
        if press.key not in ("space", "enter"):
            return False
        if not press.repeat:
            self.action.run()
        return True


class Button(Pressable):
    """A text, with the action's icon before it. trailing: an icon at the right end, "chevron" if it opens a menu.
    primary: the one thing to do here, in the accent colour."""
    labelled = True

    def __init__(self, key: str, rect: Rect, action: Action, *, trailing: str | None = None, primary: bool = False):
        super().__init__(key, rect, action)
        self.trailing, self.primary = trailing, primary

    def draw(self, c: Ctx) -> None:
        x, y, w, h = self.rect
        cy, on = y + h / 2, self.enabled()
        color = T.TEXT if on else T.TEXT_OFF
        if self.primary and on:
            fill = T.ACCENT_PRESSED if self.pressed else T.ACCENT_HOVER if self.hover else T.ACCENT
            c.fill(self.rect, fill, T.R_CTRL)
            color = T.ON_ACCENT
        else:
            c.fill(self.rect, T.FILL_3 if self.pressed else T.FILL_2 if self.hover and on else T.FILL_1, T.R_CTRL)
        icon = self.action.icon
        room = w - 24 - 24 * bool(icon) - 22 * bool(self.trailing)
        if self.trailing:
            c.icon(x + w - 16, cy, self.trailing, 16, color if self.hover or self.primary or not on else T.TEXT_3, 2)
            left = x + 12
        else:
            left = x + 12 + max(0.0, (room - c.width(self.action.label, "body")) / 2)
        if icon:
            c.icon(left + 7, cy, icon, 17, color if self.primary or not on else T.TEXT_2)
            left += 24
        c.text(left, cy, self.action.label, "strong" if self.primary else "body", color, room=room)


class IconButton(Pressable):
    """An icon in a square. primary: a filled circle, for the one main button of a bar."""

    def __init__(self, key: str, rect: Rect, action: Action, *, icon_size: float = 20, primary: bool = False):
        super().__init__(key, rect, action)
        self.icon_size, self.primary = icon_size, primary

    def focus_shape(self) -> tuple[Rect, float]:
        return self.rect.inset(-3), self.rect.w / 2 + 3 if self.primary else 13

    def _face(self) -> tuple[T.Color | None, T.Color]:
        """(background, icon colour)."""
        hover, pressed = self.hover, self.pressed
        if not self.enabled():
            return None, T.TEXT_OFF
        if self.primary:
            return T.ACCENT_PRESSED if pressed else T.ACCENT_HOVER if hover else T.ACCENT, T.ON_ACCENT
        if self.action.active():
            return T.ACCENT_SOFT_HOVER if hover or pressed else T.ACCENT_SOFT, T.ACCENT
        return T.FILL_3 if pressed else T.FILL_2 if hover else None, T.TEXT if hover or pressed else T.TEXT_2

    def draw(self, c: Ctx) -> None:
        background, color = self._face()
        if background:
            c.fill(self.rect, background, self.rect.w / 2 if self.primary else 10)
        self._draw_icon(c, color)

    def _draw_icon(self, c: Ctx, color: T.Color) -> None:
        c.icon(*self.rect.centre, self.action.icon, self.icon_size, color)


class Sign(IconButton):
    """A small IconButton that is only there while its action is active."""

    def _shows(self) -> bool:
        return self.action.active()

    def hit(self, x: float, y: float) -> bool:
        return self._shows() and super().hit(x, y)

    def enabled(self) -> bool:
        return self._shows()

    def _face(self) -> tuple[T.Color | None, T.Color]:
        return T.FILL_3 if self.pressed else T.FILL_2 if self.hover else None, T.TEXT if self.hover else T.TEXT_3

    def draw(self, c: Ctx) -> None:
        if self._shows():
            super().draw(c)


class ToolButton(IconButton):
    """An IconButton with its number key in the corner."""

    def __init__(self, key: str, rect: Rect, action: Action, *, icon_size: float = 24):
        super().__init__(key, rect, action, icon_size=icon_size)

    def _draw_icon(self, c: Ctx, color: T.Color) -> None:
        x, y = self.rect.centre
        c.icon(x - 2, y - 2, self.action.icon, self.icon_size, color)
        if self.enabled():
            color = T.TEXT if self.hover or self.pressed else T.ACCENT_TEXT if self.action.active() else T.TEXT_3
        c.text(self.rect.right - 5, self.rect.bottom - 9, self.action.shortcut, "caption", color, "r")


class Area(Pressable):
    """A part of a card that can be pressed as a whole. Put it before the widgets that lie on it."""

    def draw(self, c: Ctx) -> None:
        if self.enabled() and (self.hover or self.pressed or self.action.active()):
            c.fill(self.rect, T.FILL_2 if self.pressed else T.FILL_1, 10)


class Toggle(Pressable):
    """A label and a switch; the whole row is the target."""
    labelled = True

    def __init__(self, *args, **options):
        super().__init__(*args, **options)
        self._knob = Glide()

    def glide(self, seconds: float | None) -> bool:
        return self._knob.follow((24.0 if self.action.active() else 10.0,), seconds)

    def state(self) -> Hashable:
        return super().state(), self._knob.at

    def focus_shape(self) -> tuple[Rect, float]:
        return self.rect.inset(-6, 0), T.R_CTRL

    def draw(self, c: Ctx) -> None:
        x, y, w, h = self.rect
        cy, on, active = y + h / 2, self.enabled(), self.action.active()
        lit = self.hover or self.pressed
        c.text(x, cy, self.action.label, "label", T.TEXT_OFF if not on else T.TEXT if lit else T.TEXT_2, room=w - 46)
        if active and on:
            track = T.ACCENT_HOVER if lit else T.ACCENT
        else:
            track = T.TEXT_OFF if active else T.FILL_3 if on and lit else T.TRACK if on else T.FILL_2
        if not self._knob.at:
            self.glide(None)
        left, (knob,) = x + w - 34, self._knob.at
        c.fill(Rect(left, cy - 10, 34, 20), track, 10)
        c.circle(left + knob, cy + .4, 8, T.SHADE)
        c.circle(left + knob, cy, 7.5, T.KNOB if on else T.KNOB_OFF)


class SectionHeader(Widget):
    """The title of a section of a panel. A press folds or unfolds it: the panel is laid out again (Panel.is_open)."""
    interactive = True

    def __init__(self, key: str, rect: Rect, title: str, note: str | Callable[[], str] = "", taken: float = 0.0):
        """note: a few words at the right end, such as the state of what is folded away. taken: so much room after the
        title is for another widget."""
        super().__init__(key, rect)
        self.title, self.note, self.taken = title, note, taken

    def _note(self) -> str:
        return self.note() if callable(self.note) else self.note

    def state(self) -> Hashable:
        return self.panel.is_open(self.key), self._note()

    def focus_shape(self) -> tuple[Rect, float]:
        return self.rect.inset(-6, 1), T.R_CTRL

    def draw(self, c: Ctx) -> None:
        x, y, w, h = self.rect
        cy, note, lit = y + h / 2, self._note(), self.hover or self.pressed
        n = c.text(x + w - 24, cy, note, "label", T.TEXT_3, "r", room=w / 2) if note else 0
        c.text(x, cy, self.title, "strong", T.TEXT, room=w - n - 34 - self.taken)
        icon = "chevron" if self.panel.is_open(self.key) else "chevron-right"
        c.icon(x + w - 8, cy, icon, 16, T.TEXT if lit else T.TEXT_3, 2)

    def release(self, touch: Touch, inside: bool) -> None:
        if inside:
            self.panel.toggle(self.key)

    def key_down(self, press: KeyPress) -> bool:
        if press.key not in ("space", "enter"):
            return False
        if not press.repeat:
            self.panel.toggle(self.key)
        return True
