"""Sliders for a Value: a row with label and number above the track, one line for bars, and a dial for directions."""
import math
from collections.abc import Callable, Hashable

from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import KeyPress, Tip, Touch
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import Value
from particle_mesh.ui.kit.widgets.base import Ctx, Widget

KNOB, HALO = 7, 11.5            # radius of the knob, and of the glow round it under the cursor
FINE = 0.1                      # speed of a drag with Shift
KEY_STEP, KEY_STEP_FINE = 0.01, 0.001


class Slider(Widget):
    """The whole row is the target. A press jumps there, except on the knob, which keeps its place under the cursor, and
    on the number, which opens for typing. Shift makes the drag ten times finer; a double click sets the default."""
    interactive = holds = True

    def __init__(self, key: str, rect: Rect, value: Value, *, enabled: Callable[[], bool] | None = None):
        super().__init__(key, rect, Tip(value.label, value.help), enabled)
        self.value = value
        self._grip: tuple[float, float, bool] | None = None     # where the drag counts from: x, track position, Shift
        self._unit = 0.0                                        # track position of the running drag
        self._typing = False                                    # the press was on the number

    def state(self) -> Hashable:
        return self.value.get()

    def track(self) -> tuple[float, float, float]:
        """(left end, width, centre line)."""
        x, y, w, h = self.rect
        return x, w, y + h - 13

    def number_box(self) -> Rect:
        """Where a press opens the number for typing."""
        x, y, w, _ = self.rect
        room = min(w / 2, max(40.0, fonts.text_width(self.value.text(self.value.get()), "strong") + 8))
        return Rect(x + w - room, y, room, 21)

    def field_box(self) -> Rect:
        """Where the number field opens."""
        return Rect(self.rect.right - 84, self.rect.y - 1, 88, 24)

    def focus_shape(self) -> tuple[Rect, float]:
        return self.rect.inset(-6, 0), T.R_CTRL

    # ---- painting

    def draw(self, c: Ctx) -> None:
        x, y, w, _ = self.rect
        n = self._draw_number(c, y + 11, w)
        c.text(x, y + 11, self.value.label, "label", self._label_color(), room=w - n - 8)
        self._draw_track(c)

    def _label_color(self) -> T.Color:
        return T.TEXT_OFF if not self.enabled() else T.TEXT if self.hover or self.pressed or self.focused else T.TEXT_2

    def _draw_number(self, c: Ctx, cy: float, room: float) -> float:
        color = T.TEXT if self.enabled() else T.TEXT_OFF
        return c.text(self.rect.right, cy, self.value.text(self.value.get()), "strong", color, "r", room)

    def _at(self, unit: float) -> float:
        x, w, _ = self.track()
        return x + KNOB + min(max(unit, 0.0), 1.0) * (w - 2 * KNOB)

    def _draw_track(self, c: Ctx) -> None:
        """A range that crosses zero fills from its zero mark, so the sign is visible."""
        x, w, y = self.track()
        value, on = self.value, self.enabled()
        knob, zero = self._at(value.to_unit(value.get())), value.zero
        home = value.to_unit(value.default)
        c.fill(Rect(x, y - 2, w, 4), T.TRACK if on else T.FILL_2, 2)
        start = x if zero is None else self._at(zero)
        low, high = min(start, knob), max(start, knob)
        if on and high - low > .5:
            c.fill(Rect(low, y - 2, high - low, 4), T.ACCENT, 2)
        if zero is not None:
            c.fill(Rect(start - 1, y - 5, 2, 10), T.TEXT_3, 1)
        if abs(self._at(home) - (knob if zero is None else start)) > 2 and abs(self._at(home) - knob) > KNOB:
            c.fill(Rect(self._at(home) - 1, y + 5, 2, 5), T.HOME, 1)
        if on and (self.hover or self.pressed):
            c.circle(knob, y, HALO, T.ACCENT_SOFT_HOVER if self.pressed else T.ACCENT_SOFT)
        c.circle(knob, y, KNOB + .8, T.SHADE)
        c.circle(knob, y, KNOB, T.KNOB if on else T.KNOB_OFF)

    # ---- mouse and keys

    def press(self, touch: Touch) -> None:
        self._grip, self._typing = None, False
        if touch.double:
            self.value.set(self.value.default)
            return
        if self.number_box().contains(touch.x, touch.y):
            self._typing = True
            return
        x, w, _ = self.track()
        self._unit = self.value.to_unit(self.value.get())
        if abs(touch.x - self._at(self._unit)) > KNOB + 2:
            self._move((touch.x - x - KNOB) / (w - 2 * KNOB))
        self._grip = (touch.x, self._unit, touch.shift)

    def drag(self, touch: Touch) -> None:
        if self._grip is None:
            return
        start, unit, fine = self._grip
        _, w, _ = self.track()
        self._move(unit + (touch.x - start) / (w - 2 * KNOB) * (FINE if fine else 1))
        if touch.shift != fine:
            self._grip = (touch.x, self._unit, touch.shift)     # go on from here at the other speed

    def release(self, touch: Touch, inside: bool) -> None:
        if self._typing and self.number_box().contains(touch.x, touch.y):
            self.panel.edit(self.value, self.key, self.field_box())
        self._grip, self._typing = None, False

    def _move(self, unit: float) -> None:
        unit = min(max(unit, 0.0), 1.0)
        if unit != self._unit:
            self._unit = unit
            self.value.set(self.value.from_unit(unit))

    def key_down(self, press: KeyPress) -> bool:
        if press.key == "enter":
            if not press.repeat:
                self.panel.edit(self.value, self.key, self.field_box())
        elif press.key in ("left", "right"):
            step = (KEY_STEP_FINE if press.shift else KEY_STEP) * (1 if press.key == "right" else -1)
            self._unit = self.value.to_unit(self.value.get())
            self._move(self._unit + step)
        else:
            return False
        return True


class InlineSlider(Slider):
    """Label, track and number on one line, for bars."""

    def __init__(self, key: str, rect: Rect, value: Value, number_width: float, *,
                 enabled: Callable[[], bool] | None = None):
        """number_width: the room for the widest number."""
        super().__init__(key, rect, value, enabled=enabled)
        self.number_width = number_width

    def track(self) -> tuple[float, float, float]:
        x, y, w, h = self.rect
        label = fonts.text_width(self.value.label, "label") + 14
        return x + label, w - label - self.number_width - 10, y + h / 2

    def number_box(self) -> Rect:
        return Rect(self.rect.right - self.number_width, self.rect.y, self.number_width, self.rect.h)

    def field_box(self) -> Rect:
        width = max(64, self.number_width + 12)
        return Rect(self.rect.right + 4 - width, self.rect.y + self.rect.h / 2 - 13, width, 26)

    def draw(self, c: Ctx) -> None:
        cy = self.rect.y + self.rect.h / 2
        c.text(self.rect.x, cy, self.value.label, "label", self._label_color())
        self._draw_number(c, cy, self.number_width + 6)         # the track ends 10 before the number's place
        self._draw_track(c)


class Dial(Widget):
    """A direction. The Value is in degrees, counter-clockwise, 0 to the right."""
    interactive = holds = True

    def __init__(self, key: str, rect: Rect, value: Value, *, enabled: Callable[[], bool] | None = None):
        super().__init__(key, rect, Tip(value.label, value.help), enabled)
        self.value = value

    def state(self) -> Hashable:
        return self.value.get()

    def focus_shape(self) -> tuple[Rect, float]:
        return self.rect.inset(-3), self.rect.w / 2 + 3

    def draw(self, c: Ctx) -> None:
        (x, y), r, on = self.rect.centre, self.rect.w / 2, self.enabled()
        angle = math.radians(self.value.get())
        dx, dy = math.cos(angle), -math.sin(angle)
        c.circle(x, y, r, T.FILL_2 if on and (self.hover or self.pressed) else T.FILL_1)
        for i in range(8):
            a = math.pi / 4 * i
            c.circle(x + (r - 4) * math.cos(a), y + (r - 4) * math.sin(a), 1, T.TRACK)
        end = r - 8
        c.line([(x, y), (x + end * dx, y + end * dy)], T.ACCENT if on else T.TRACK, 2)
        c.circle(x, y, 2.5, T.ACCENT if on else T.TRACK)
        c.circle(x + end * dx, y + end * dy, 5, T.KNOB if on else T.KNOB_OFF)

    def press(self, touch: Touch) -> None:
        if touch.double:
            self.value.set(self.value.default)
        else:
            self.drag(touch)

    def drag(self, touch: Touch) -> None:
        x, y = self.rect.centre
        if math.hypot(touch.x - x, touch.y - y) > 2:
            self.value.set(math.degrees(math.atan2(y - touch.y, touch.x - x)) % 360)

    def key_down(self, press: KeyPress) -> bool:
        if press.key not in ("left", "right"):
            return False
        self.value.set((self.value.get() + (1 if press.shift else 5) * (1 if press.key == "left" else -1)) % 360)
        return True
