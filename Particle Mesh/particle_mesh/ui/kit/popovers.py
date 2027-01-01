"""
What floats above the cards: menu, tooltip, toasts and the shortcut overlay. Each is a layer with an image of its own
that fades in and out. The functions here say what is on them and where they go; floating.py decides when.
"""
import itertools
import math
from collections.abc import Callable, Mapping, Sequence
from typing import NamedTuple

import numpy as np

from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Dirty, Tip, Touch
from particle_mesh.ui.kit.layout import Column, Rect, Row
from particle_mesh.ui.kit.model import DIVIDER, Action, SimpleAction
from particle_mesh.ui.kit.painter import Box, intersect
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.surface import Surface
from particle_mesh.ui.kit.widgets.base import Ctx, Widget
from particle_mesh.ui.kit.widgets.buttons import Button
from particle_mesh.ui.kit.widgets.readouts import Divider, Glyph, Keycaps
from particle_mesh.ui.kit.widgets.text import Text

EDGE = 8                        # how close to the edge of the window a popover may come
MENU_ROW, MENU_ROWS, MENU_LINE, MENU_TITLE = 32, 18, 9, 24         # MENU_ROWS: at once
TIP_WIDTH = 280
TOASTS, TOAST_WIDTH = 3, 480


class Fade:
    """How visible something is that comes and goes. It starts fast, ends slowly, and may turn round anywhere."""

    def __init__(self, opacity: float, moves: bool = True):
        """moves: False: at once."""
        self.opacity, self.moves = opacity, moves

    def move(self, comes: bool, passed: float) -> None:
        """passed: seconds."""
        self.opacity = 1.0 - self._less(1.0 - self.opacity, passed) if comes else self._less(self.opacity, passed)

    def _less(self, distance, passed):
        """What is left of the way."""
        return max(0.0, math.sqrt(distance) - passed / T.Motion.FADE) ** 2 if self.moves else 0.0


class Layer:
    """One floating image. Once it is painted it fades in, and out when it is hidden. A fade only changes `opacity`."""

    def __init__(self, name: str, width: int, height: int, kept: bool = False, moves: bool = True):
        """width, height: of the screen in pixels. Nothing is reported outside of it. kept: what is on it stays while it
        is hidden, so that it opens at once. moves: False: no fades."""
        self.name, self.width, self.height, self.kept, self.moves = name, width, height, kept, moves
        self.open = False
        self._fade = Fade(0.0, moves)
        self.panels: list[Panel] = []
        self._surface: Surface | None = None
        self._painted = self._told = False      # all of the image is there; and somebody has it
        self._there = False                     # there is something of this layer on the screen, perhaps an older image
        self._time: float | None = None

    @property
    def panel(self) -> Panel | None:
        """The only card of a layer that has one."""
        return self.panels[0] if self.open else None

    @property
    def opacity(self) -> float:
        return self._fade.opacity

    def load(self, panels: Sequence[Panel], scale: float, places: Sequence[Rect] = ()) -> None:
        """Replaces what is on it. All of it is laid out at once, so widgets can be found right away. Until it is
        painted the screen shows what was there before. places: where else cards of it may be later."""
        self.panels = list(panels)
        places = [*places, *(p.rect for p in panels)]
        x0 = min(round(place.x * scale) for place in places)
        y0 = min(round(place.y * scale) for place in places)
        x1 = max(round(place.right * scale) for place in places)
        y1 = max(round(place.bottom * scale) for place in places)
        m = round(T.SHADOW * scale)
        self._surface = Surface(self.name, x1 - x0 + 2 * m, y1 - y0 + 2 * m, scale, x0 - m, y0 - m)
        self._surface.panels = self.panels
        self._painted = self._told = False
        for panel in self.panels:
            panel.stale = True                  # the image is another one
        self._surface.lay_out()

    @property
    def told(self) -> bool:
        """Whether take() has given all of it."""
        return self._told

    def covered(self) -> list[Box]:
        """Where its cards are, in pixels of the screen."""
        return self._surface.covered() if self._surface else []

    def show(self, panels: Sequence[Panel], scale: float) -> None:
        self.load(panels, scale)
        self.open = True

    def hide(self) -> None:
        self.open = False

    def vanish(self) -> None:
        """Hides it at once."""
        self.open, self._fade.opacity = False, 0.0

    def look_again(self) -> None:
        """What is on it may have changed although it is hidden."""
        self._painted = False

    def hand_out_again(self) -> None:
        """Another one had its place on the screen: take() begins with everything."""
        self._told = False
        if self._surface:
            self._surface.forget_told()

    def refresh(self, time: float, budget: float = math.inf) -> bool:
        """Paints for so many seconds at most and moves the fade on. False: there is more to paint."""
        passed = max(0.0, time - self._time) if self._time is not None else 0.0
        self._time = time
        if not self.open or self._told and self._painted:
            self._fade.move(self.open, passed)
        if self._surface is None or not (self.open or self.kept):
            return True
        if self.open or not self._painted:
            for panel in self.panels:
                panel.animate(time, self.moves)
                panel.refresh()
        self._painted = self._surface.settle(budget)
        return self._painted

    def take(self, room: float = math.inf) -> list[Dirty]:
        """What changed: all of the image if it is a new one, and an empty one when it is gone. room: as in
        Surface.take, for a layer that is kept: until all of it is there it stays hidden."""
        if not (self.open or self.opacity or self.kept and self._surface):
            self._surface, self.panels, there, self._there = None, [], self._there, False
            return [Dirty(self.name, 0, 0, np.zeros((0, 0, 4), np.uint8), (0, 0, 0, 0))] if there else []
        if not self._painted:
            return []
        out, screen = [], (0, 0, self.width, self.height)
        for _, x, y, pixels, of, *_ in self._surface.take(room if self.kept else math.inf):
            seen = intersect(of, screen)
            if part := seen and intersect((x, y, x + pixels.shape[1], y + pixels.shape[0]), seen):
                cut = pixels[part[1] - y:part[3] - y, part[0] - x:part[2] - x]
                out.append(Dirty(self.name, *part[:2], np.ascontiguousarray(cut), seen))
        self._told = self._surface.told
        self._there = self._there or bool(out)
        return out


# ---- menu


class MenuRow(Widget):
    interactive = True

    def __init__(self, key: str, rect: Rect, action: Action, pick: Callable[[Action], None], indent: tuple[bool, bool]):
        """pick: called with the action when the row is chosen. indent: whether rows of this menu have check marks and
        icons, so that the labels line up."""
        super().__init__(key, rect)
        self.action, self.pick, self.indent = action, pick, indent

    def enabled(self) -> bool:
        return self.action.enabled()

    def state(self) -> tuple[bool, str]:
        return self.action.active(), self.action.label

    def tip(self) -> Tip | None:
        return Tip(self.action.label, self.action.help) if self.action.help or self.cut else None

    def draw(self, c: Ctx) -> None:
        on, active, cy = self.enabled(), self.action.active(), self.rect.y + self.rect.h / 2
        if on and self.hover:
            c.fill(self.rect, T.FILL_3 if self.pressed else T.FILL_2, T.R_SEG)
        color = T.TEXT if on else T.TEXT_OFF
        x, right = self.rect.x + 10, self.rect.right - 10
        checks, icons = self.indent
        if checks:
            if active:
                c.icon(x + 7, cy, "check", 15, T.ACCENT if on else color, 2.2)
            x += 24
        if icons:
            if self.action.icon:
                c.icon(x + 8, cy, self.action.icon, 17, color if self.hover or not on else T.TEXT_2)
            x += 26
        if keys := self.action.shortcut.split(", ")[0]:
            right -= c.text(right, cy, keys, "caption", color if self.hover or not on else T.TEXT_3, "r") + 16
        c.text(x, cy, self.action.label, "body", color, room=right - x)

    def release(self, touch: Touch, inside: bool) -> None:
        if inside:
            self.pick(self.action)


def menu_panel(anchor: Rect, actions: Sequence[Action], window: Rect, pick: Callable[[Action], None],
               scale: float) -> Panel:
    """A menu under `anchor` (above it if there is more room), as wide as its texts need. One that has more than
    fits ends in the middle of a row, so that it can be seen to go on."""
    rows = [a for a in actions if a.id != DIVIDER.id]
    checks, icons = any(a.active() for a in rows), any(a.icon for a in rows)
    texts = max((fonts.text_width(a.label, "body", scale) + 28 * bool(a.shortcut)
                 + fonts.text_width(a.shortcut.split(", ")[0], "caption", scale) for a in actions), default=0)
    width = min(360.0, max(anchor.w, 176.0, texts + 40 + 24 * checks + 26 * icons))
    column, widgets, middles = Column(Rect(6, 6, width - 12, 0)), [], []
    for i, action in enumerate(actions):
        if action.id == DIVIDER.id:
            if widgets:
                widgets.append(Divider(f"line{i}", Rect(6, column.y + MENU_LINE // 2, width - 12, 1)))
                column.skip(MENU_LINE)
            if action.label:
                place = column.take(MENU_TITLE).inset(10, 0)
                widgets.append(Text(f"title{i}", place, action.label, "caption", T.TEXT_3))
            continue
        widgets.append(MenuRow(action.id, column.take(MENU_ROW), action, pick, (checks, icons)))
        middles.append(widgets[-1].rect.centre[1])
    below, above = window.bottom - EDGE - anchor.bottom - 6, anchor.y - 6 - window.y - EDGE
    height = column.y + 6
    if height > max(below, above) or len(rows) > MENU_ROWS:
        height = max((y for y in middles[:MENU_ROWS + 1] if y <= max(below, above)), default=max(below, above))
    y = anchor.bottom + 6 if height <= below or below >= above else anchor.y - 6 - height
    place = Rect(anchor.x, y, width, height).fitted(window.inset(EDGE))
    return Panel("menu", place, widgets, fit=True, foot=6, radius=T.R_TIP, color=T.POPOVER)


# ---- tooltip


def tooltip_panel(tip: Tip, target: Rect, card: Rect, window: Rect, scale: float) -> Panel:
    """Beside the card if that is tall (inspector, tool rail), else above or below it: a tooltip never covers the
    widgets around the one it explains. target: that widget, both on the screen."""
    title = fonts.text_width(tip.title, "strong", scale)
    keys = Keycaps.width(tip.shortcut) + 16 if tip.shortcut else 0
    room = TIP_WIDTH - 2 * T.MD
    lines = fonts.wrap(tip.help, "label", room, scale) if tip.help else []
    titles = fonts.wrap(tip.title, "strong", room - keys, scale)
    inner = min(room, max([title + keys, *(fonts.text_width(line, "label", scale) for line in lines),
                           *(fonts.text_width(line, "strong", scale) for line in titles)]))
    column, widgets = Column(Rect(T.MD, 8, inner, 0)), []
    if tip.shortcut:
        widgets.append(Keycaps("keys", Rect(T.MD, 8, inner, 20), tip.shortcut))
    for i, line in enumerate(titles):
        widgets.append(Text(f"title{i}", column.take(20), line, "strong"))
    for i, line in enumerate(lines):
        widgets.append(Text(f"line{i}", column.take(18), line, "label", T.TEXT_2))
    w, h, (x, y) = inner + 2 * T.MD, column.y + 9, target.centre
    if card.h > card.w:
        left = card.x + card.w / 2 > window.x + window.w / 2
        place = Rect(card.x - 10 - w if left else card.right + 10, y - h / 2, w, h)
    else:
        above = card.y + card.h / 2 > window.y + window.h / 2
        place = Rect(x - w / 2, card.y - 10 - h if above else card.bottom + 10, w, h)
    return Panel("tooltip", place.fitted(window.inset(EDGE)), widgets, radius=T.R_TIP, color=T.POPOVER)


def tag_panel(text: str, x: float, y: float, window: Rect, scale: float) -> Panel:
    """A few words centred at a place of the screen."""
    w, h = fonts.text_width(text, "strong", scale) + 2 * T.MD, 28
    return Panel("tag", Rect(x - w / 2, y - h / 2, w, h).fitted(window.inset(EDGE)),
                 [Text("text", Rect(0, 0, w, h), text, "strong", align="c")], radius=T.R_TIP, color=T.POPOVER)


# ---- toasts

_LEVELS = {"info": ("info", T.ACCENT), "ok": ("check", T.OK), "warning": ("warning", T.WARN),
           "error": ("error", T.DANGER)}


class Toast(NamedTuple):
    text: str
    level: str                  # "info", "ok", "warning" or "error"
    until: float
    action: Action | None = None        # what its button does, if it has one


def toast_panels(toasts: Sequence[Toast], centre: float, bottom: float, scale: float,
                 have: Mapping[str, Panel], answer: Callable[[Toast], None]) -> list[Panel]:
    """The messages one above the other, the newest at the bottom. have: panels by name; those that are still right are
    only moved, which paints nothing. answer: called with the message whose button is pressed."""
    panels = []
    for toast in reversed(toasts):
        name = f"{toast.level}: {toast.text}"
        if panel := have.get(name):
            _, _, w, h = panel.rect
            place = Rect(centre - w / 2, bottom - h, w, h)
            if place != panel.rect:
                panel.place(place)
            panels.append(panel)
            bottom -= h + T.SM
            continue
        button = fonts.text_width(toast.action.label, "body", scale) + 26 if toast.action else 0.0
        side = 58 + button + T.MD * bool(button)
        lines = fonts.wrap(toast.text, "body", TOAST_WIDTH - side, scale)
        if len(lines) > 3:
            lines = [*lines[:2], " ".join(lines[2:])]
        w = min(TOAST_WIDTH, max(fonts.text_width(line, "body", scale) for line in lines) + side)
        h = 20 + 20 * len(lines) + 4 * bool(button)
        icon, color = _LEVELS[toast.level]
        top = (h - 20 * len(lines)) / 2
        column = Column(Rect(42, top, w - side, 0))
        widgets = [Glyph("icon", Rect(14, top, 20, 20), icon, color),
                   *(Text(f"line{i}", column.take(20), line) for i, line in enumerate(lines))]
        if toast.action:
            widgets.append(Button("answer", Rect(w - 10 - button, (h - 28) / 2, button, 28), SimpleAction(
                toast.action.id, toast.action.label, command=lambda toast=toast: answer(toast))))
        panels.append(Panel(name, Rect(centre - w / 2, bottom - h, w, h), widgets, radius=T.R_TIP,
                            color=T.POPOVER))
        bottom -= h + T.SM
    return panels


# ---- shortcut overlay


def overlay_panel(groups: Sequence[tuple[str, Sequence[Action]]], window: Rect) -> Panel:
    """All shortcuts, in as many columns as it takes to fit the window, one to four, but not more than its width has
    room for: then its lines move closer together, and if that is not enough it scrolls."""
    width, gap = 268, 40
    room = max(1, int((window.w - 2 * EDGE - 2 * T.XL + gap) // (width + gap)))         # for columns
    counts = range(min(3, len(groups), room), min(4, room) + 1)
    for (row, head, below), count in itertools.product(((28, 34, T.MD), (23, 30, T.SM)), counts):
        heights = [head + row * len(actions) + below for _, actions in groups]
        limit = max(sum(heights) / count, *heights)
        columns, filled, tallest = [[]], 0.0, 0.0
        for group, h in zip(groups, heights, strict=True):
            if filled and filled + h > limit + row and len(columns) < count:
                columns.append([])
                filled = 0.0
            columns[-1].append(group)
            filled += h
            tallest = max(tallest, filled)
        if tallest + 100 <= window.h - 2 * T.XL:
            break
    total = len(columns) * (width + gap) - gap + 2 * T.XL
    header = Row(Rect(T.XL, 18, total - 2 * T.XL, 28))
    widgets: list[Widget] = [Text("title", header.take(300), "Keys and mouse", "heading"),
                             Text("hint", header.rest(), "Esc closes this", "label", T.TEXT_3, "r")]
    for i, column in enumerate(columns):
        places = Column(Rect(T.XL + i * (width + gap), 62, width, 0))
        for title, actions in column:
            widgets.append(Text(f"group {title}", places.take(head - 6), title, "strong", T.ACCENT_TEXT))
            widgets.append(Divider(f"line {title}", places.take(1, gap=5)))
            for action in actions:
                line = places.take(row)
                keys, label = line.split_right(Keycaps.width(action.shortcut), T.MD)
                widgets += [Keycaps(f"keys {action.id}", keys, action.shortcut),
                            Text(action.id, label, action.label, "body", T.TEXT_2)]
            places.skip(below)
    height = min(max(w.rect.bottom for w in widgets) + 20, window.h - 2 * T.LG)
    place = Rect(window.x + (window.w - total) / 2, window.y + (window.h - height) / 2, total, height)
    return Panel("overlay", place.fitted(window.inset(EDGE)), widgets, fit=True, foot=20, color=T.POPOVER)
