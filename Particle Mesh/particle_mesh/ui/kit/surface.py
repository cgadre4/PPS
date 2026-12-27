"""
An image with cards on it. The fixed cards of the screen share one, because blending ten images over a 4K picture took
3.0 ms on the GPU and one merged image 0.38 ms (measured in the UI spike). Every popover has one of its own.

The panels paint straight into it. It lays the shadows and the empty cards under them, and it knows which rectangles
changed since they were last taken. Cards may lie over one another, in the order of the list; what is repainted under
another card costs more.
"""
import itertools
from collections.abc import Iterable

import numpy as np

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Dirty
from particle_mesh.ui.kit.painter import Box, Painter, intersect, round_rect_mask, shadow_mask
from particle_mesh.ui.kit.panel import Panel


def merged(boxes: Iterable[Box]) -> list[Box]:
    """The boxes with those that overlap joined into one."""
    out: list[Box] = []
    for box in boxes:
        while (other := next((o for o in out if intersect(o, box)), None)) is not None:
            out.remove(other)
            box = min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3])
        out.append(box)
    return out


def _within(box: Box, origin: Box) -> tuple[slice, slice]:
    """Index of `box` in an array whose first pixel is the corner of `origin`."""
    return (slice(box[1] - origin[1], box[3] - origin[1]), slice(box[0] - origin[0], box[2] - origin[0]))


class Surface:
    def __init__(self, name: str, width: int, height: int, scale: float, x: int = 0, y: int = 0):
        """width, height: in device pixels. (x, y): where its first pixel is on the screen."""
        self.name, self.scale, self.x, self.y = name, scale, x, y
        self.pixels = np.zeros((height, width, 4), np.uint8)
        self._packed = self.pixels.view(np.uint32)[..., 0]
        self.panels: list[Panel] = []
        self._shown: dict[int, tuple[Panel, Box]] = {}      # what the image shows, from the lowest up, and where
        self._above: dict[Box, list[Box]] = {}              # place of a card: those of the cards that lie over it
        self._dirty: list[Box] = [self.area]

    @property
    def area(self) -> Box:
        return 0, 0, self.pixels.shape[1], self.pixels.shape[0]

    @property
    def margin(self) -> int:
        return round(T.SHADOW * self.scale)

    def _outer(self, box: Box) -> Box:
        m = self.margin
        return box[0] - m, box[1] - m, box[2] + m, box[3] + m

    def settle(self) -> None:
        """Brings the image up to date with the list of panels: which there are, where, in what order, which are hidden.
        """
        wanted = {id(p): p for p in self.panels if p.visible}
        if list(wanted) == list(self._shown) and not any(p.stale for p in wanted.values()):
            return
        changed = [self._outer(box) for i, (p, box) in self._shown.items() if i not in wanted or p.stale]
        for i, (panel, _) in self._shown.items():
            if i not in wanted:
                panel.unmount()
        if [i for i in self._shown if i in wanted] != [i for i in wanted if i in self._shown]:
            changed.append(self.area)               # another order
        for i, panel in wanted.items():
            if panel.stale or i not in self._shown:
                panel.mount(self.pixels, self.scale, self.x, self.y)
                changed.append(self._outer(panel.box))
        self._shown = {i: (p, p.box) for i, p in wanted.items()}
        self._above = {}
        for (_, low), (_, high) in itertools.combinations(self._shown.values(), 2):
            if intersect(low, high):
                self._above.setdefault(low, []).append(high)
        for region in merged(changed if len(changed) < 5 else [self.area]):
            if region := intersect(region, self.area):
                self._compose(region)

    def _compose(self, region: Box) -> None:
        """Paints everything inside `region` anew: shadows, cards, widgets."""
        panels, m = [p for p, _ in self._shown.values()], self.margin
        shadow = np.zeros((region[3] - region[1], region[2] - region[0]), np.uint8)
        for p in panels:
            outer = self._outer(p.box)
            if part := intersect(outer, region):
                view = shadow[_within(part, region)]
                np.maximum(view, shadow_mask(*p.size, p.radius * self.scale, m)[_within(part, outer)], out=view)
        for p in panels:
            for q in panels:                    # the cards are translucent: no shadow of another one may lie under them
                part = intersect(p.box, self._outer(q.box)) if q is not p else None
                if part and (part := intersect(part, region)):
                    view = shadow[_within(part, region)]
                    coverage = round_rect_mask(*p.size, p.radius * self.scale)[_within(part, p.box)]
                    view[...] = view * (255 - coverage.astype(np.uint16)) // 255
        self._packed[_within(region, self.area)] = shadow.astype(np.uint32) << 24
        for p in panels:
            if part := intersect(p.box, region):
                r = p.radius * self.scale
                painter, line = Painter(self.pixels, part), max(1.0, .75 * self.scale)
                painter.mask(*p.box[:2], round_rect_mask(*p.size, r), p.color)
                painter.stroke(*p.box[:2], *p.size, T.HAIRLINE, r, line)
                painter.upper_edge(*p.box[:2], *p.size, T.EDGE_LIGHT, r, line)
                p.paint(part)
        self._dirty.append(region)

    def take(self) -> list[Dirty]:
        """Copies of the rectangles that changed since the last call."""
        self.settle()
        for panel, place in self._shown.values():
            painted, panel.dirty = panel.dirty, []
            for box in painted:
                if any(intersect(box, card) for card in self._above.get(place, ())):
                    self._compose(box)              # it was painted over a card that lies above it
                else:
                    self._dirty.append(box)
        boxes, self._dirty = self._dirty, []
        return [Dirty(self.name, self.x + x0, self.y + y0, self.pixels[y0:y1, x0:x1].copy())
                for x0, y0, x1, y1 in (merged(boxes) if boxes else ())]
