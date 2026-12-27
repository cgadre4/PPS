"""
A floating card with widgets on it.

It paints into the image of the Surface it is shown on. One widget at a time is repainted: the empty card under it is put
back from a copy, then it and its neighbours are drawn again inside that rectangle, which gives the same pixels as
painting everything.
"""
from collections.abc import Callable, Hashable, Sequence

import numpy as np

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import Value
from particle_mesh.ui.kit.painter import Box, Painter, intersect
from particle_mesh.ui.kit.widgets.base import Ctx, Widget
from particle_mesh.ui.kit.widgets.text import NumberField


class Panel:
    def __init__(self, name: str, rect: Rect, widgets: Sequence[Widget] = (), *,
                 build: Callable[["Panel"], Sequence[Widget]] | None = None,
                 structure: Callable[[], Hashable] | None = None,
                 fit: bool = False, foot: float = T.MD, radius: float = T.R_CARD, color: T.Color = T.SURFACE):
        """
        rect: its place on the screen, in logical pixels. Widgets are placed relative to it.
        build: makes the widgets, instead of `widgets`. Called again when a section is folded (is_open) and when
        structure() returns something else than before, for a panel whose widgets depend on the simulation.
        fit: as high as its widgets plus `foot`, at most rect.h.
        """
        self.name, self.room, self.rect = name, rect, rect
        self.radius, self.color = radius, color
        self.fit, self.foot = fit, foot
        self.visible = True
        self.stale = True                       # its place or its widgets changed: the Surface paints all of it again
        self.dirty: list[Box] = []              # what changed since the Surface last asked, in its pixels
        self.widgets: list[Widget] = []
        self.editor: NumberField | None = None  # the number that is being typed
        self.scale = 1.0
        self.box: Box = (0, 0, 0, 0)            # its place in the image of the Surface
        self._pixels: np.ndarray | None = None  # that image, once it is shown
        self._clean: np.ndarray | None = None   # the card without its widgets
        self._folded: set[str] = set()
        self._build, self._structure, self._built_for = build, structure, None
        if build:
            self.rebuild()
        else:
            self.add(*widgets)

    # ---- widgets

    def add(self, *widgets: Widget) -> None:
        for widget in widgets:
            if self.get(widget.key):
                raise ValueError(f"panel {self.name!r} has two widgets {widget.key!r}")
            widget.panel = self
            self.widgets.append(widget)
        self._measure()

    def get(self, key: str) -> Widget | None:
        return next((w for w in self.widgets if w.key == key), None)

    def rebuild(self) -> None:
        """Makes the widgets again. One with the same key as before stays hovered or focused."""
        before = {w.key: w for w in self.widgets}
        for widget in self.widgets:
            widget.panel = None
        self.widgets, self.editor = [], None
        self._built_for = self._structure() if self._structure else None
        self.add(*self._build(self))
        for widget in self.widgets:
            if old := before.get(widget.key):
                widget.hover, widget.focused = old.hover, old.focused

    def _measure(self) -> None:
        if self.fit:
            height = max((w.rect.bottom for w in self.widgets), default=0) + self.foot
            self.rect = self.room._replace(h=min(height, self.room.h))
        self.stale = True

    def is_open(self, section: str) -> bool:
        return section not in self._folded

    def toggle(self, section: str) -> None:
        """Folds or unfolds a section."""
        self._folded ^= {section}
        self.rebuild()

    def edit(self, value: Value, key: str, rect: Rect) -> None:
        """Opens a number field for the value. key: of the widget that shows it."""
        self.close_editor()
        self.editor = NumberField(f"{key}.edit", rect, value)
        self.editor.panel = self
        self.widgets.append(self.editor)
        self.redraw(self.editor)

    def close_editor(self) -> None:
        if self.editor:
            field, self.editor = self.editor, None
            self.widgets.remove(field)
            self.redraw(field)
            field.panel = None

    # ---- places

    @property
    def size(self) -> tuple[int, int]:
        """In device pixels."""
        return self.box[2] - self.box[0], self.box[3] - self.box[1]

    def contains(self, x: float, y: float) -> bool:
        """Whether a point of the screen (logical pixels) is on the card."""
        return self.rect.contains(x, y)

    def to_content(self, x: float, y: float) -> tuple[float, float]:
        """From logical pixels of the screen to those of the panel's widgets."""
        return x - self.rect.x, y - self.rect.y

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        """From logical pixels of the panel to device pixels of the screen."""
        return (self.rect.x + x) * self.scale, (self.rect.y + y) * self.scale

    def widget_at(self, x: float, y: float) -> Widget | None:
        """The topmost widget at a point of the screen (logical pixels) that reacts or has a tooltip."""
        x, y = self.to_content(x, y)
        return next((w for w in reversed(self.widgets) if w.hit(x, y) and (w.interactive or w.tip())), None)

    # ---- painting

    def mount(self, pixels: np.ndarray, scale: float, x: int, y: int) -> None:
        """Puts it on an image whose first pixel is at (x, y) of the screen. The Surface then lays the empty card and
        calls paint()."""
        self._pixels, self.scale = pixels, scale
        left, top, right, bottom = (round(v * scale) for v in (self.rect.x, self.rect.y, self.rect.right, self.rect.bottom))
        self.box = left - x, top - y, right - x, bottom - y
        self._clean = np.zeros((*self.size[::-1], 4), np.uint8)
        self.stale = False
        self.dirty = []

    def _clean_part(self, box: Box) -> np.ndarray:
        left, top = self.box[:2]
        return self._clean[box[1] - top:box[3] - top, box[0] - left:box[2] - left]

    def paint(self, part: Box) -> None:
        """Everything inside `part`, over the empty card that lies there now."""
        x0, y0, x1, y1 = part
        self._clean_part(part)[...] = self._pixels[y0:y1, x0:x1]
        for widget in self.widgets:
            self._draw(widget, part)

    def _bounds(self, widget: Widget) -> Box | None:
        """What the widget may paint, in the image; None if that is outside of the card."""
        k, reach, r = self.scale, T.REACH, widget.rect
        left, top = self.box[:2]
        return intersect(self._visible(), (int(left + (r.x - reach) * k), int(top + (r.y - reach) * k),
                                           int(left + (r.right + reach) * k) + 1, int(top + (r.bottom + reach) * k) + 1))

    def _visible(self) -> Box | None:
        height, width = self._pixels.shape[:2]
        return intersect(self.box, (0, 0, width, height)) or (0, 0, 0, 0)

    def _draw(self, widget: Widget, part: Box) -> None:
        bounds = self._bounds(widget)
        clip = intersect(bounds, part) if bounds else None
        if clip:
            c = Ctx(Painter(self._pixels, clip), self.scale, *self.box[:2])
            widget.draw(c)
            if widget.focused:
                ring, radius = widget.focus_shape()
                c.stroke(ring, T.ACCENT, radius, 2)
            widget.cut = c.cut
        if clip == bounds:                      # else a part of it still shows what it was
            widget.shown = widget.look()

    def redraw(self, widget: Widget) -> None:
        """Repaints the rectangle of one widget."""
        bounds = self._bounds(widget) if self._pixels is not None and not self.stale else None
        if bounds is None:
            return
        x0, y0, x1, y1 = bounds
        self._pixels[y0:y1, x0:x1] = self._clean_part(bounds)
        for other in self.widgets:
            self._draw(other, bounds)
        self.dirty.append(bounds)

    def refresh(self) -> None:
        """Repaints the widgets that would look different now."""
        if self._structure and self._structure() != self._built_for:
            self.rebuild()
        if not self.stale:
            for widget in self.widgets:
                if widget.look() != widget.shown:
                    self.redraw(widget)
