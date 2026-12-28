"""
A floating card with widgets on it.

It paints into the image of the Surface it is shown on. One widget at a time is repainted: the empty card under it is
put back, then it and its neighbours are drawn again inside that rectangle, which gives the same pixels as painting
everything. A panel that is higher than its card paints its widgets into a Viewport, which shows a part of them.
"""
from collections.abc import Callable, Hashable, Sequence

import numpy as np

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import Value
from particle_mesh.ui.kit.painter import Box, Painter, intersect
from particle_mesh.ui.kit.scroll import ScrollBar, Viewport, draw_bar
from particle_mesh.ui.kit.widgets.base import Ctx, Widget
from particle_mesh.ui.kit.widgets.text import NumberField

_NOWHERE: Box = (0, 0, 0, 0)


class Panel:
    def __init__(self, name: str, rect: Rect, widgets: Sequence[Widget] = (), *,
                 build: Callable[["Panel"], Sequence[Widget]] | None = None,
                 structure: Callable[[], Hashable] | None = None,
                 fit: bool = False, foot: float = T.MD, radius: float = T.R_CARD, color: T.Color = T.SURFACE):
        """
        rect: its place on the screen, in logical pixels. Widgets are placed relative to it.
        build: makes the widgets, instead of `widgets`. Called again when a section is folded (is_open) and when
        structure() returns something else than before, for a panel whose widgets depend on the simulation.
        fit: as high as its widgets plus `foot`, at most rect.h; it scrolls if that is not enough.
        """
        self.name = name
        self.radius, self.color = radius, color
        self.fit, self.foot = fit, foot
        self.visible = True
        self.stale = True                       # its place or its widgets changed: the Surface paints all of it again
        self.dirty: list[Box] = []              # what changed since the Surface last asked, in its pixels
        self.widgets: list[Widget] = []
        self.editor: NumberField | None = None  # the number that is being typed
        self.scale = 1.0
        self.box: Box = _NOWHERE                # its place in the image of the Surface
        self._image: np.ndarray | None = None   # that image, once it is shown
        self._clean: np.ndarray | None = None   # the card without its widgets
        self._view: Viewport | None = None      # only if it scrolls
        self._bar: ScrollBar | None = None
        self._folded: set[str] = set()
        self.place(rect)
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
        self.place(self.room)

    def place(self, rect: Rect) -> None:
        """Gives it another place on the screen, in logical pixels. With `fit`, rect.h is the most it may take."""
        self.room = self.rect = rect
        self.extent = rect.h                    # height of everything on it
        if self.fit:
            self.extent = max((w.rect.bottom for w in self.widgets), default=0) + self.foot
            self.rect = rect._replace(h=min(self.extent, rect.h))
        self.stale = True

    def get(self, key: str) -> Widget | None:
        return next((w for w in self.widgets if w.key == key), None)

    def rebuild(self) -> None:
        """Makes the widgets again. One with the same key as before keeps the focus."""
        focused = {w.key for w in self.widgets if w.focused}
        for widget in self.widgets:
            widget.panel = None
        self.widgets, self.editor = [], None
        self._built_for = self._structure() if self._structure else None
        self.add(*self._build(self))
        for widget in self.widgets:
            widget.focused = widget.key in focused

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
        self.reveal(self.editor)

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
        return x - self.rect.x, y - self.rect.y + self.scroll

    def to_screen(self, x: float, y: float) -> tuple[float, float]:
        """From logical pixels of the panel's widgets to device pixels of the screen."""
        return (self.rect.x + x) * self.scale, (self.rect.y + y - self.scroll) * self.scale

    def widget_at(self, x: float, y: float) -> Widget | None:
        """The topmost widget at a point of the screen (logical pixels) that reacts or has a tooltip."""
        x, y = self.to_content(x, y)
        if self._bar and self._bar.hit(x, y):
            return self._bar
        return next((w for w in reversed(self.widgets) if w.hit(x, y) and (w.interactive or w.tip())), None)

    # ---- scrolling

    @property
    def scroll(self) -> float:
        """Logical pixels hidden above the card."""
        return self._view.offset / self.scale if self._view else 0.0

    @property
    def scroll_limit(self) -> float:
        return self._view.limit / self.scale if self._view else 0.0

    def scroll_to(self, y: float) -> None:
        if self._view:
            offset = min(max(round(y * self.scale), 0), self._view.limit)
            if offset != self._view.offset:
                self._view.offset = offset
                self._show(self.box)

    def reveal(self, widget: Widget) -> None:
        """Scrolls just as far as it takes to see the widget."""
        low, high = widget.rect.bottom + T.LG - self.rect.h, widget.rect.y - T.LG
        if self._view and not low <= self.scroll <= high:
            self.scroll_to(high if self.scroll > high else low)

    # ---- painting

    def mount(self, image: np.ndarray, scale: float, x: int, y: int) -> None:
        """Puts it on an image whose first pixel is at (x, y) of the screen. The Surface then lays the empty card and
        calls paint()."""
        rect, offset = self.rect, self._view.offset if self._view else 0
        self._image, self.scale = image, scale
        self.box = (round(rect.x * scale) - x, round(rect.y * scale) - y,
                    round(rect.right * scale) - x, round(rect.bottom * scale) - y)
        self._clean = np.zeros((*self.size[::-1], 4), np.uint8)
        self._view = None
        height = round(self.extent * scale)
        if self.fit and height > self.size[1] + 1:              # the edges are rounded: no scrolling for one pixel
            self._view = Viewport(self.size, height, scale, self.radius * scale, self.color)
            self._view.offset = min(offset, self._view.limit)
            self._bar = self._bar or ScrollBar(self)            # the same one: it may be held just now
            self._bar.place()
            for widget in self.widgets:
                self._draw(widget)
        elif self._bar:
            self._bar.panel = self._bar = None
        self.stale, self.dirty = False, []

    def unmount(self) -> None:
        """It is hidden or gone. It paints nothing any more, and a number that was being typed is dropped."""
        self._image, self.dirty = None, []
        self.close_editor()

    def paint(self, part: Box) -> None:
        """Everything inside `part`, over the empty card that lies there now."""
        x0, y0, x1, y1 = part
        self._clean_part(part)[...] = self._image[y0:y1, x0:x1]
        if self._view:
            self._show(part, mark=False)
        else:
            for widget in self.widgets:
                self._draw(widget, part)

    def _clean_part(self, box: Box) -> np.ndarray:
        left, top = self.box[:2]
        return self._clean[box[1] - top:box[3] - top, box[0] - left:box[2] - left]

    def _show(self, part: Box, mark: bool = True) -> None:
        """Copies what the viewport shows inside `part` to the image."""
        if self._image is None:
            return
        height, width = self._image.shape[:2]
        part = intersect(intersect(part, self.box) or _NOWHERE, (0, 0, width, height))
        if part:
            self._view.show(self._image, self.box, self._clean, part)
            draw_bar(self._bar, self._image, self.box, part, self.scale)
            if mark:
                self.dirty.append(part)

    def _target(self) -> tuple[np.ndarray, int, int, Box]:
        """(where widgets are painted, the panel's corner in it, what of it may be painted)."""
        if self._view:
            height, width = self._view.content.shape[:2]
            return self._view.content, 0, 0, (0, 0, width, height)
        height, width = self._image.shape[:2]
        return self._image, *self.box[:2], intersect(self.box, (0, 0, width, height)) or _NOWHERE

    def _bounds(self, place: Rect) -> Box | None:
        """What a widget at this place may paint; None if that is outside of the card."""
        _, left, top, room = self._target()
        k, reach, r = self.scale, T.REACH, place
        return intersect(room, (int(left + (r.x - reach) * k), int(top + (r.y - reach) * k),
                                int(left + (r.right + reach) * k) + 1, int(top + (r.bottom + reach) * k) + 1))

    def _draw(self, widget: Widget, part: Box | None = None) -> None:
        """The widget, or only what of it lies inside `part`."""
        bounds = self._bounds(widget.rect)
        clip = intersect(bounds, part) if bounds and part else bounds
        if clip:
            image, left, top, _ = self._target()
            c = Ctx(Painter(image, clip), self.scale, left, top)
            widget.draw(c)
            if widget.focused:
                ring, radius = widget.focus_shape()
                c.stroke(ring, T.ACCENT, radius, 2)
            widget.cut = c.cut
        if clip == bounds:                      # else the rest of it still shows what it was
            widget.shown = widget.look()

    def redraw(self, widget: Widget) -> None:
        """Repaints what of one widget has changed."""
        if self._image is None or self.stale:
            return
        if widget is self._bar:
            x0, y0, x1, y1 = self.box
            self._show((x1 - round(ScrollBar.ZONE * self.scale), y0, x1, y1))
            return
        for place in widget.changed():
            self._repaint(place)
        widget.shown = widget.look()

    def _repaint(self, place: Rect) -> None:
        """The empty card inside `place` and a little around it, then all widgets that reach into that."""
        bounds = self._bounds(place)
        if bounds is None:
            return
        x0, y0, x1, y1 = bounds
        if self._view:
            self._view.content[y0:y1, x0:x1] = self._view.flat
        else:
            self._image[y0:y1, x0:x1] = self._clean_part(bounds)
        near = place.inset(-2 * T.REACH - 2)                    # what is further away cannot reach into the bounds
        for widget in self.widgets:
            if widget.rect.overlaps(near):
                self._draw(widget, bounds)
        if self._view:
            left, top = self.box[0], self.box[1] - self._view.offset
            self._show((left + x0, top + y0, left + x1, top + y1))
        else:
            self.dirty.append(bounds)

    def refresh(self) -> None:
        """Repaints the widgets that would look different now."""
        if self._structure and self._structure() != self._built_for:
            self.rebuild()
        if self.stale or self._image is None:
            return
        for widget in self.widgets:
            if widget.look() != widget.shown:
                self.redraw(widget)
        if self._bar and self._bar.look() != self._bar.shown:
            self.redraw(self._bar)
