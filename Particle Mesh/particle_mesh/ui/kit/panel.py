"""
A floating card with widgets on it.

It paints its widgets into an image of its own, a Viewport, and keeps that while it is hidden. The Surface it is shown
on lays the empty card and gets a copy of what the viewport shows. A new layout is painted a few widgets at a time
(paint_some), and the Surface keeps what it had until all of them are there. After that one widget at a time is
repainted: the flat colour under it is put back, then it and its neighbours are drawn again inside that rectangle, which
gives the same pixels as painting everything.
"""
import math
import time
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
                 fit: bool = False, foot: float = T.MD, radius: float = T.R_CARD, color: T.Color = T.SURFACE,
                 folded: set[str] | None = None):
        """
        rect: its place on the screen, in logical pixels. Widgets are placed relative to it.
        build: makes the widgets, instead of `widgets`. Called again when a section is folded (is_open) and when
        structure() returns something else than before, for a panel whose widgets depend on the simulation.
        fit: as high as its widgets plus `foot`, at most rect.h; it scrolls if that is not enough.
        folded: the sections that are folded at first. The panel changes this set.
        """
        self.name = name
        self.radius, self.color = radius, color
        self.fit, self.foot = fit, foot
        self.visible = True
        self.stale = True                       # its place or its widgets changed: the Surface has to show it anew
        self.dirty: list[Box] = []              # what changed since the Surface last asked, in its pixels
        self.widgets: list[Widget] = []
        self.editor: NumberField | None = None  # the number that is being typed
        self.scale = 1.0
        self.box: Box = _NOWHERE                # its place in the image of the Surface
        self._image: np.ndarray | None = None   # that image, while it is shown there
        self._clean: np.ndarray | None = None   # the card without its widgets
        self._view: Viewport | None = None      # what the widgets are painted into
        self._new = True                        # the widgets are others than those in the viewport
        self._bar: ScrollBar | None = None      # only if it scrolls
        self.folded: set[str] = set() if folded is None else folded     # the sections that are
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
        self._new = True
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
        """Makes the widgets again. One with the same key as before keeps the focus. The one that is being pressed
        stays, and so does a number that is being typed: a note that appears must not end them."""
        focused = {w.key for w in self.widgets if w.focused}
        pressed, field = {w.key: w for w in self.widgets if w.pressed}, self.editor
        for widget in self.widgets:
            widget.panel = None
        self.widgets, self.editor = [], None
        self._built_for = self._structure() if self._structure else None
        made = list(self._build(self))
        for i, widget in enumerate(made):
            if type(held := pressed.get(widget.key)) is type(widget):
                held.rect, made[i] = widget.rect, held
        self.add(*made)
        for widget in self.widgets:
            widget.focused = widget.key in focused
        if field and hasattr(slider := self.get(field.key.removesuffix(".edit")), "field_box"):
            field.rect, self.editor = slider.field_box(), field
            self.add(field)

    def is_open(self, section: str) -> bool:
        return section not in self.folded

    def toggle(self, section: str) -> None:
        """Folds or unfolds a section."""
        self.folded ^= {section}
        self.rebuild()

    def edit(self, value: Value, key: str, rect: Rect) -> None:
        """Opens a number field for the value. key: of the widget that shows it."""
        self.close_editor()
        if not self.stale:
            self.paint_some()                   # what lies under the field, if that is still to come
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
        if self.scroll_limit and not low <= self.scroll <= high:
            self.scroll_to(high if self.scroll > high else low)

    # ---- on a Surface

    def lay_out(self, scale: float, x: int, y: int) -> None:
        """Gives it its place in an image whose first pixel is at (x, y) of the screen. If only that is new, what its
        widgets look like is kept."""
        rect, view = self.rect, self._view
        self.scale, self.stale, self._image = scale, False, None        # it still shows what was there before
        self.box = (round(rect.x * scale) - x, round(rect.y * scale) - y,
                    round(rect.right * scale) - x, round(rect.bottom * scale) - y)
        height = round(self.extent * scale)
        scrolls = self.fit and height > self.size[1] + 1        # the edges are rounded: no scrolling for one pixel
        height = height if scrolls else self.size[1]
        if self._new or not view.fits(self.size, height, scale):
            self._view = Viewport(self.size, height, scale, self.radius * scale, self.color)
            self._view.offset = min(view.offset, self._view.limit) if view else 0
            self._new = False
            for widget in self.widgets:
                widget.shown = None
        if scrolls:
            self._bar = self._bar or ScrollBar(self)            # the same one: it may be held just now
            self._bar.place()
        elif self._bar:
            self._bar.panel = self._bar = None

    def paint_some(self, deadline: float = math.inf) -> bool:
        """Paints the widgets that are not painted yet, until time.perf_counter() is past the deadline. Whether it had
        to stop before the last one."""
        for widget in self.widgets:
            if widget.shown is None:
                if time.perf_counter() > deadline:
                    return True
                self._draw(widget)
        return False

    @property
    def attached(self) -> bool:
        """Whether an image shows its widgets where they are now."""
        return self._image is not None and not self.stale

    def attach(self, image: np.ndarray) -> None:
        """From now on this image shows it. The Surface calls lie() next."""
        self._image, self.dirty = image, []
        self._clean = np.zeros((*self.size[::-1], 4), np.uint8)

    def detach(self) -> None:
        """It is hidden or gone: it changes nothing in the image any more. A number that was being typed is dropped."""
        self._image, self.dirty = None, []
        self.close_editor()

    def lie(self, part: Box) -> None:
        """The empty card lies in this part of the image, and its widgets come on it."""
        (x0, y0, x1, y1), (left, top) = part, self.box[:2]
        self._clean[y0 - top:y1 - top, x0 - left:x1 - left] = self._image[y0:y1, x0:x1]
        self._paste(part)

    def _paste(self, part: Box) -> None:
        self._view.show(self._image, self.box, self._clean, part)
        if self._bar:
            draw_bar(self._bar, self._image, self.box, part, self.scale)

    def _show(self, part: Box) -> None:
        """Brings a part of the image up to date, if that shows this layout."""
        if self.attached:
            height, width = self._image.shape[:2]
            if seen := intersect(intersect(part, self.box) or _NOWHERE, (0, 0, width, height)):
                self._paste(seen)
                self.dirty.append(seen)

    # ---- painting

    def _bounds(self, place: Rect) -> Box | None:
        """What a widget at this place may paint in the viewport; None if that is outside of it."""
        height, width = self._view.content.shape[:2]
        k, reach, r = self.scale, T.REACH, place
        return intersect((0, 0, width, height), (int((r.x - reach) * k), int((r.y - reach) * k),
                                                 int((r.right + reach) * k) + 1, int((r.bottom + reach) * k) + 1))

    def _draw(self, widget: Widget, part: Box | None = None) -> None:
        """The widget, or only what of it lies inside `part`."""
        bounds = self._bounds(widget.rect)
        clip = intersect(bounds, part) if bounds and part else bounds
        if clip:
            c = Ctx(Painter(self._view.content, clip), self.scale, 0, 0)
            widget.draw(c)
            if widget.focused:
                ring, radius = widget.focus_shape()
                c.stroke(ring, T.ACCENT, radius, 2)
            widget.cut = c.cut
        if clip == bounds:                      # else the rest of it still shows what it was
            widget.shown = widget.look()

    def redraw(self, widget: Widget) -> None:
        """Repaints what of one widget has changed."""
        if self.stale or widget.shown is None and widget is not self.editor:        # its turn is still to come
            return
        if widget is self._bar:
            x0, y0, x1, y1 = self.box
            self._show((x1 - round(ScrollBar.ZONE * self.scale), y0, x1, y1))
            return
        for place in widget.changed():
            self._repaint(place)
        widget.shown = widget.look()

    def _repaint(self, place: Rect) -> None:
        """The flat card inside `place` and a little around it, then all widgets that reach into that."""
        bounds = self._bounds(place)
        if bounds is None:
            return
        x0, y0, x1, y1 = bounds
        self._view.content[y0:y1, x0:x1] = self._view.flat
        near = place.inset(-2 * T.REACH - 2)                    # what is further away cannot reach into the bounds
        for widget in self.widgets:
            if widget.rect.overlaps(near) and (widget.shown is not None or widget is self.editor):
                self._draw(widget, bounds)
        left, top = self.box[0], self.box[1] - self._view.offset
        self._show((left + x0, top + y0, left + x1, top + y1))

    def refresh(self) -> None:
        """Repaints the widgets that would look different now."""
        if self._structure and self._structure() != self._built_for:
            self.rebuild()
        if self.stale:
            return
        for widget in self.widgets:
            if widget.shown is not None and widget.look() != widget.shown:
                self.redraw(widget)
        if self._bar and self._bar.look() != self._bar.shown:
            self.redraw(self._bar)
