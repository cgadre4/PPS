"""One of several: a row of texts, of tiles with icons, or of colour ramps. Every option is an Action; the one that is
active() is marked."""
from collections.abc import Callable, Hashable, Sequence

import numpy as np

from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import KeyPress, Tip, Touch
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import Action
from particle_mesh.ui.kit.widgets.base import Ctx, Glide, Widget


class Choice(Widget):
    """The common part. An option counts as pressed if the mouse button goes down and up over the same one."""
    interactive = True
    spill = 0                       # how far an option is painted outside its rectangle, at most tokens.REACH

    def __init__(self, key: str, rect: Rect, options: Sequence[Action]):
        super().__init__(key, rect)
        self.options = options
        self.part = -1                  # the option under the cursor
        self._down = -1                 # the one that was pressed

    def option_rect(self, i: int) -> Rect:
        """Where option i is, in the panel."""
        raise NotImplementedError

    def option_at(self, x: float, y: float) -> int:
        """-1 between the options."""
        return next((i for i in range(len(self.options)) if self.option_rect(i).contains(x, y)), -1)

    def active(self) -> int:
        return next((i for i, option in enumerate(self.options) if option.active()), -1)

    def enabled(self) -> bool:
        return any(option.enabled() for option in self.options)

    def state(self) -> Hashable:
        return tuple([self._look_of(i) for i in range(len(self.options))])

    def rest(self) -> Hashable:
        return self.pressed, self.focused, [(option.active(), option.enabled()) for option in self.options]

    def changed(self) -> list[Rect]:
        """Only the options concerned: a row of tiles is large, and the cursor crosses it often."""
        if self.shown is None or self.look()[2:4] != self.shown[2:4]:      # focus, enabled: all of it
            return [self.rect]
        inset = T.REACH - self.spill                                        # the panel adds REACH on every side
        pairs = zip(self.state(), self.shown[-1], strict=True)
        return [self.option_rect(i).inset(inset) for i, (now, before) in enumerate(pairs) if now != before]

    def tip(self) -> Tip | None:
        if self.part < 0:
            return None
        option = self.options[self.part]
        return Tip(option.label, option.help, option.shortcut) if option.help or option.shortcut or self.cut else None

    def _look_of(self, i: int) -> tuple[bool, bool, bool, bool]:
        """(active, lit by the cursor, enabled, pressed) of option i."""
        option, on = self.options[i], self.options[i].enabled()
        lit = on and self.part == i and (self.hover or self.pressed) and self._down in (-1, i)
        return option.active(), lit, on, lit and self._down == i

    def point(self, x: float, y: float) -> None:
        self.part = self.option_at(x, y)

    def press(self, touch: Touch) -> None:
        self._down = self.part = self.option_at(touch.x, touch.y)

    def drag(self, touch: Touch) -> None:
        self.part = self.option_at(touch.x, touch.y)

    def release(self, touch: Touch, inside: bool) -> None:
        i = self.option_at(touch.x, touch.y)
        if i >= 0 and i == self._down:
            self._choose(i)
        self._down = -1

    def _choose(self, i: int) -> bool:
        if not self.options[i].enabled():
            return False
        if not self.options[i].active():
            self.options[i].run()
        return True

    def key_down(self, press: KeyPress) -> bool:
        if press.key not in ("left", "right"):
            return False
        step = 1 if press.key == "right" else -1
        i = self.active() + step
        while 0 <= i < len(self.options) and not self._choose(i):       # over the ones that are switched off
            i += step
        return True


class Segmented(Choice):
    """Two to five short texts side by side, or more of them in rows of `columns`."""

    def __init__(self, key: str, rect: Rect, options: Sequence[Action], *, columns: int = 0):
        """columns: 0: all in one row."""
        super().__init__(key, rect, options)
        self.columns = columns or len(options)
        self._mark = Glide()            # the ground of the active one, from the corner of the widget

    def glide(self, seconds: float | None) -> bool:
        i = self.active()
        place = tuple(self.option_rect(i).moved(-self.rect.x, -self.rect.y)) if i >= 0 else ()
        return self._mark.follow(place, seconds)

    def state(self) -> Hashable:
        return *super().state(), self._mark.at

    def changed(self) -> list[Rect]:
        moves = self.shown is not None and self.shown[-1][-1] != self._mark.at
        return [self.rect] if moves else super().changed()

    def option_rect(self, i: int) -> Rect:
        x, y, w, h = self.rect
        width, height = (w - 4) / self.columns, (h - 4) / -(-len(self.options) // self.columns)
        return Rect(x + 2 + i % self.columns * width, y + 2 + i // self.columns * height, width, height)

    def draw(self, c: Ctx) -> None:
        c.fill(self.rect, T.FILL_1, T.R_CTRL)
        if not self._mark.at:
            self.glide(None)
        if self._mark.at:
            ground = T.FILL_3 if self.options[self.active()].enabled() else T.FILL_1
            c.fill(Rect(*self._mark.at).moved(self.rect.x, self.rect.y), ground, T.R_SEG)
        for i, option in enumerate(self.options):
            box = self.option_rect(i)
            active, lit, on, pressed = self._look_of(i)
            if lit and not active:
                c.fill(box, T.FILL_2 if pressed else T.FILL_1, T.R_SEG)
            self._draw_option(c, box, option, active, lit, on)

    @staticmethod
    def _ink(active: bool, lit: bool, on: bool) -> T.Color:
        if not on:
            return T.TEXT_3 if active else T.TEXT_OFF       # the active one stands on a lighter ground
        return T.TEXT if active or lit else T.TEXT_2

    def _draw_option(self, c: Ctx, box: Rect, option: Action, active: bool, lit: bool, on: bool) -> None:
        color = self._ink(active, lit, on)
        c.text(*box.centre, option.label, "strong" if active else "body", color, "c", room=box.w - 6)


class IconTiles(Segmented):
    """The same with an icon over each text, for the choices that change everything. If the longest text does not fit
    into equal parts, every tile gets as much room around its text as the others."""
    MARGIN = 4                      # on each side of a text

    def option_rect(self, i: int) -> Rect:
        texts = [fonts.text_width(option.label, "caption") for option in self.options]
        x, y, w, h = self.rect
        if max(texts) + 2 * self.MARGIN <= (w - 4) / len(texts):
            return super().option_rect(i)
        more = (w - 4 - sum(texts)) / len(texts)
        return Rect(x + 2 + sum(texts[:i]) + i * more, y + 2, texts[i] + more, h - 4)

    def _draw_option(self, c: Ctx, box: Rect, option: Action, active: bool, lit: bool, on: bool) -> None:
        (x, y), color = box.centre, self._ink(active, lit, on)
        c.icon(x, y - 8, option.icon, 23, T.ACCENT if active and on else color)
        c.text(x, box.bottom - 13, option.label, "caption", color, "c", room=box.w - self.MARGIN)


class IconSegments(Segmented):
    """Icons alone, for a row of shapes: a tooltip has their names."""

    def _draw_option(self, c: Ctx, box: Rect, option: Action, active: bool, lit: bool, on: bool) -> None:
        c.icon(*box.centre, option.icon, 20, T.ACCENT if active and on else self._ink(active, lit, on))


class Swatches(Choice):
    """Colour ramps in rows of `columns`, the active one ringed."""
    spill = 4

    def __init__(self, key: str, rect: Rect, options: Sequence[Action],
                 ramps: Sequence[np.ndarray] | Callable[[], Sequence[np.ndarray]],
                 *, columns: int = 3, gap: float = 10):
        """ramps: one (n, 3) uint8 array per option, or what returns them now: the same objects as long as they look the
        same."""
        super().__init__(key, rect, options)
        self.ramps = ramps if callable(ramps) else lambda: ramps
        self.columns, self.gap = columns, gap

    def state(self) -> Hashable:
        return tuple(zip(super().state(), map(id, self.ramps()), strict=True))

    @staticmethod
    def height(count: int, columns: int = 3, chip: float = 28, gap: float = 10) -> float:
        """How high the widget has to be for chips of the given height."""
        rows = -(-count // columns)
        return rows * chip + (rows - 1) * gap

    def option_rect(self, i: int) -> Rect:
        x, y, w, h = self.rect
        rows = -(-len(self.options) // self.columns)
        cw = (w - (self.columns - 1) * self.gap) / self.columns
        ch = (h - (rows - 1) * self.gap) / rows
        return Rect(x + i % self.columns * (cw + self.gap), y + i // self.columns * (ch + self.gap), cw, ch)

    def tip(self) -> Tip | None:
        return Tip(self.options[self.part].label, self.options[self.part].help) if self.part >= 0 else None

    def focus_shape(self) -> tuple[Rect, float]:
        return self.rect.inset(-6), T.R_CTRL + 3

    def draw(self, c: Ctx) -> None:
        for i, ramp in enumerate(self.ramps()):
            box = self.option_rect(i)
            active, lit, on, _ = self._look_of(i)
            if active or lit:
                c.stroke(box.inset(-3), T.KNOB_OFF if not on else T.KNOB if active else T.TRACK, 9, 2)
            c.gradient(box, ramp, 6)
            if not on:
                c.fill(box, T.VEIL, 6)
