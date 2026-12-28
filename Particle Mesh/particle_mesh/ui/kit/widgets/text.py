"""Text to read, and the field a number is typed into."""
import math
import re
from collections.abc import Hashable

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import KeyPress, Tip, Touch
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import Value
from particle_mesh.ui.kit.widgets.base import Ctx, Live, Widget, current

_TYPED = re.compile(r"[0-9+\-.,eEkKmMgG]")
_SELECTION = T.Color(122, 184, 255, 0.38)


class Text(Widget):
    """One line, centred on the height of its rectangle and cut at its width."""

    def __init__(self, key: str, rect: Rect, text: Live[str], role: str = "body", color: T.Color = T.TEXT,
                 align: str = "l", tip: Tip | None = None):
        super().__init__(key, rect, tip)
        self.text, self.role, self.color, self.align = text, role, color, align

    def state(self) -> Hashable:
        return current(self.text)

    def draw(self, c: Ctx) -> None:
        x, y, w, h = self.rect
        left = {"l": x, "c": x + w / 2, "r": x + w}[self.align]
        c.text(left, y + h / 2, current(self.text), self.role, self.color, self.align, room=w)


def editable(value: Value) -> str:
    """The number to start typing from: as exact as six digits if the Value reads that back, else as it is shown."""
    number = value.get()
    exact = f"{number:.6g}"
    read = value.parse(exact)
    if read is not None and math.isclose(read, number, rel_tol=1e-4, abs_tol=1e-12):
        return exact
    shown = re.match(r"\s*[+-]?[\d.,]+\s*[kM]?(?![A-Za-z])", value.text(number))
    return shown[0].replace(" ", "") if shown else exact


class NumberField(Widget):
    """Opens over the number it changes, with everything selected. Enter and Tab accept, Escape leaves the value alone.
    What is not a number gets a red edge and the field stays open. While it is open it gets all keys (Ui.keys)."""
    interactive = True

    def __init__(self, key: str, rect: Rect, value: Value):
        super().__init__(key, rect)
        self.value = value
        self.text = self._before = editable(value)
        self.caret, self.anchor = len(self.text), 0         # what lies between them is selected
        self.wrong = False
        self._stops = [0.0]                                 # x of every caret position when it was painted

    def state(self) -> Hashable:
        return self.text, self.caret, self.anchor, self.wrong

    def tip(self) -> Tip | None:
        return Tip("Not a number", "Type a number such as 0.5, 1.5k or 2e3.") if self.wrong else None

    # ---- editing

    def type(self, text: str) -> None:
        """Puts typed characters in place of the selection. What cannot be part of a number is ignored."""
        for char in text:
            if _TYPED.match(char):
                self._replace(char)

    def _replace(self, text: str) -> None:
        low, high = sorted((self.caret, self.anchor))
        self.text = self.text[:low] + text + self.text[high:]
        self.caret = self.anchor = low + len(text)
        self.wrong = False

    def key_down(self, press: KeyPress) -> bool:
        key, selected = press.key, self.caret != self.anchor
        if key in ("enter", "tab"):
            if not press.repeat:                            # Enter may still be down from opening the field
                self.accept()
        elif key == "escape":
            self.panel.close_editor()
        elif key == "a" and press.ctrl:
            self.anchor, self.caret = 0, len(self.text)
        elif key in ("backspace", "delete"):
            if not selected:
                self._move(self.caret + (-1 if key == "backspace" else 1), extend=True)
            self._replace("")
        elif key in ("home", "end"):
            self._move(0 if key == "home" else len(self.text), press.shift)
        elif key in ("left", "right"):
            if selected and not press.shift:
                self._move(min(self.caret, self.anchor) if key == "left" else max(self.caret, self.anchor), False)
            else:
                self._move(self.caret + (1 if key == "right" else -1), press.shift)
        return True

    def _move(self, to: int, extend: bool) -> None:
        self.caret = min(max(to, 0), len(self.text))
        if not extend:
            self.anchor = self.caret

    def accept(self) -> bool:
        """Sets the value and closes. False: not a number, the field stays open."""
        if self.text != self._before:                       # untouched: do not round the value to what is shown
            number = self.value.parse(self.text)
            if number is None:
                self.wrong = True
                return False
            self.value.set(number)
        self.panel.close_editor()
        return True

    # ---- mouse

    def _nearest(self, x: float) -> int:
        return min(range(len(self._stops)), key=lambda i: abs(self._stops[i] - x))

    def press(self, touch: Touch) -> None:
        if touch.double:
            self.anchor, self.caret = 0, len(self.text)
        else:
            self._move(self._nearest(touch.x), touch.shift)

    def drag(self, touch: Touch) -> None:
        self._move(self._nearest(touch.x), True)

    # ---- painting

    def draw(self, c: Ctx) -> None:
        x, y, w, h = self.rect
        c.fill(self.rect, T.FIELD, 6)
        c.stroke(self.rect, T.DANGER if self.wrong else T.ACCENT, 6, 2)
        room, cy = w - 16, y + h / 2
        stops = [c.width(self.text[:i], "strong") for i in range(len(self.text) + 1)]
        length = stops[-1]
        # right-aligned like the number it replaces; a text that is too long shows the part with the caret
        hidden = max(0.0, min(stops[self.caret] - room, length - room))
        left = x + 8 + (room - length if length <= room else -hidden)
        self._stops = [left + s for s in stops]
        low, high = sorted((self._stops[self.caret], self._stops[self.anchor]))
        inside = c.p.clipped((round(c.x(x + 4)), round(c.y(y)), round(c.x(x + w - 4)), round(c.y(y + h))))
        with inside:
            if high > low:
                c.fill(Rect(low - 1, cy - 9, high - low + 2, 18), _SELECTION, 3)
            c.text(left, cy, self.text, "strong", T.TEXT)
            c.fill(Rect(self._stops[self.caret] - .5, cy - 8, 1.25, 16), T.ACCENT)
