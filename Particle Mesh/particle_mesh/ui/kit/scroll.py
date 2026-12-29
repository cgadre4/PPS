"""
The image that the widgets of a panel are painted into, as high as everything there is, on the flat colour of the card.
The card gets a copy of the visible part. So a scroll step paints no widget, and neither does showing a card again.
"""
from __future__ import annotations

import math
from collections.abc import Hashable
from typing import TYPE_CHECKING

import numpy as np

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Touch
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.painter import Box, Painter, intersect, premultiplied, round_rect_mask
from particle_mesh.ui.kit.widgets.base import Ctx, Widget

if TYPE_CHECKING:
    from particle_mesh.ui.kit.panel import Panel


class Viewport:
    def __init__(self, size: tuple[int, int], height: int, scale: float, radius: float, color: T.Color):
        """size: of the card in device pixels. height: of everything there is to see."""
        self.w, self.h = size
        self.flat = premultiplied(color).astype(np.uint8)
        self.scale = scale
        self.content = np.empty((height, self.w, 4), np.uint8)
        self.content.view(np.uint32)[...] = self.flat.view(np.uint32)
        self.offset = 0                         # device pixels hidden above the card
        self.limit = height - self.h
        self._fade = round(T.SCROLL_FADE * scale)
        self._edge = math.ceil(max(1.0, .75 * scale))                       # the hairline round the card stays free
        self._band = min(max(self._fade, math.ceil(radius)), self.h // 2)   # rows that are blended, not copied
        inner = round_rect_mask(self.w - 2 * self._edge, self.h - 2 * self._edge, radius - self._edge)
        self._inside = np.pad(inner, self._edge)

    def fits(self, size: tuple[int, int], height: int, scale: float) -> bool:
        """Whether it is still right for a card of this size."""
        return (self.w, self.h) == size and len(self.content) == height and self.scale == scale

    def _weight(self, inside: np.ndarray, hidden: int, from_edge: np.ndarray) -> np.ndarray:
        """How much of the content shows in some rows near an edge, 0-255. inside: how much of that is on the card;
        hidden: pixels scrolled away behind the edge; from_edge: distance of each row to it."""
        strength = min(1.0, hidden / self._fade)
        fade = 1 - strength * (1 - np.clip((from_edge + .5) / self._fade, 0, 1))
        return (inside * fade[:, None] + .5).astype(np.uint16)[..., None]

    def show(self, image: np.ndarray, card: Box, clean: np.ndarray, part: Box) -> None:
        """Copies the visible content to the card. card: its place in `image`; clean: the empty card; part: the piece to
        update, in the image."""
        left, top = card[:2]
        x0, y0, x1, y1 = part[0] - left, part[1] - top, part[2] - left, part[3] - top       # on the card
        out = image[part[1]:part[3], part[0]:part[2]]
        content = self.content[y0 + self.offset:y1 + self.offset, x0:x1]
        out[...] = content
        for a, b in ((0, self._edge), (self.w - self._edge, self.w)):
            a, b = max(a, x0), min(b, x1)
            if a < b:
                out[:, a - x0:b - x0] = clean[y0:y1, a:b]
        for a, b, hidden in ((0, self._band, self.offset), (self.h - self._band, self.h, self.limit - self.offset)):
            low, high = max(a, y0), min(b, y1)
            if low < high:
                rows = np.arange(low, high)
                weight = self._weight(self._inside[low:high, x0:x1], hidden, rows if a == 0 else self.h - 1 - rows)
                seen, empty = content[low - y0:high - y0], clean[low:high, x0:x1]
                out[low - y0:high - y0] = (seen * weight + empty * (255 - weight) + 127) // 255


class ScrollBar(Widget):
    """The bar at the right edge of the card. It is not among the panel's widgets, because it does not scroll."""
    interactive = holds = True
    ZONE = 11                                   # width of the strip that reacts

    def __init__(self, panel: Panel):
        super().__init__("scrollbar", Rect(0, 0, 0, 0))
        self.panel = panel
        self._grip = 0.0                        # where on the bar the cursor holds it

    def place(self) -> None:
        """Along the right edge of the card, which may have another size than before."""
        card = self.panel.rect
        self.rect = Rect(card.w - self.ZONE, 0, self.ZONE, card.h)

    def bar(self) -> Rect:
        """On the card, in logical pixels."""
        panel, wide = self.panel, self.hover or self.pressed
        room = self.rect.h - 2 * T.R_CARD
        length = max(28.0, room * self.rect.h / panel.extent)
        y = T.R_CARD + (room - length) * panel.scroll / panel.scroll_limit
        width = 6 if wide else 4
        return Rect(self.rect.right - 3 - width, y, width, length)

    def centre(self) -> tuple[float, float]:
        x, y = self.bar().centre
        return self.panel.to_screen(x, y + self.panel.scroll)

    def state(self) -> Hashable:
        return self.panel.scroll

    def hit(self, x: float, y: float) -> bool:
        return self.rect.contains(x, y - self.panel.scroll)

    def draw(self, c: Ctx) -> None:
        bar = self.bar()
        c.fill(bar, T.TEXT_3 if self.pressed else T.TEXT_OFF if self.hover else T.TRACK, bar.w / 2)

    def press(self, touch: Touch) -> None:
        """On the bar: hold it there. Beside it: its middle jumps to the cursor."""
        bar, y = self.bar(), touch.y - self.panel.scroll
        self._grip = y - bar.y if bar.y <= y < bar.bottom else bar.h / 2
        self.drag(touch)

    def drag(self, touch: Touch) -> None:
        room = self.rect.h - 2 * T.R_CARD - self.bar().h
        y = touch.y - self.panel.scroll - self._grip - T.R_CARD
        self.panel.scroll_to(y / room * self.panel.scroll_limit)


def draw_bar(bar: ScrollBar, image: np.ndarray, card: Box, part: Box, scale: float) -> None:
    """Paints the bar over what Viewport.show() copied into `part`."""
    if clip := intersect(card, part):
        bar.draw(Ctx(Painter(image, clip), scale, *card[:2]))
        bar.shown = bar.look()
