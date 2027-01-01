"""
An image with cards on it. The fixed cards of the screen share one, because blending ten images over a 4K picture took
3.0 ms on the GPU and one merged image 0.38 ms (measured in the UI spike). Every popover has one of its own.

It lays the shadows and the empty cards, on which the panels then show their widgets, and it knows which rectangles
changed since they were last taken (handover.py). A new layout is first painted by its panel, out of sight, for as many
calls of settle() as its budget makes of that. Until then the image shows what it did. Cards may lie over one another,
in the order of the list: a card hides what is under it, and what is repainted under another one costs more.
"""
import itertools
import math
import time

import numpy as np

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Dirty
from particle_mesh.ui.kit.handover import Handover, merged
from particle_mesh.ui.kit.painter import Box, Painter, intersect, round_rect_mask, shadow_mask
from particle_mesh.ui.kit.panel import Panel, within

BAND = 8                    # rows: a large change is cut at multiples of this, as high as a tile of render/ui_tiles.py
# Pixels that are laid at a time: 0.2 to 0.4 ms at 4K, but up to 2 ms where the edges and the shadows of several cards
# are. Fewer pixels would not make that one shorter
SLICE = 150_000


def slices(box: Box) -> list[Box]:
    """The box in pieces of about SLICE pixels, from the top down."""
    x0, y0, x1, y1 = box
    rows = max(SLICE // (x1 - x0) // BAND, 4) * BAND
    cuts = [y0, *range((y0 // BAND + 1) * BAND + rows, y1, rows), y1]
    return [(x0, a, x1, b) for a, b in itertools.pairwise(cuts)]


class Surface:
    def __init__(self, name: str, width: int, height: int, scale: float, x: int = 0, y: int = 0):
        """width, height: in device pixels. (x, y): where its first pixel is on the screen."""
        self.name, self.scale, self.x, self.y = name, scale, x, y
        self.pixels = np.zeros((height, width, 4), np.uint8)
        self._packed = self.pixels.view(np.uint32)[..., 0]
        self.panels: list[Panel] = []
        self._shown: dict[int, tuple[Panel, Box]] = {}      # what the image shows, from the lowest up, and where
        self._above: dict[Box, list[Box]] = {}              # place of a card: those of the cards that lie over it
        self._unlaid: list[Box] = []                        # where the image is not up to date yet
        self._late = False                                  # the last call of settle() had no time left for more
        self._handover = Handover(self.pixels)

    @property
    def area(self) -> Box:
        return 0, 0, self.pixels.shape[1], self.pixels.shape[0]

    @property
    def margin(self) -> int:
        return round(T.SHADOW * self.scale)

    def _outer(self, box: Box) -> Box:
        m = self.margin
        return box[0] - m, box[1] - m, box[2] + m, box[3] + m

    def covered(self) -> list[Box]:
        """Where there are cards in the image, in pixels of the screen."""
        return [(x0 + self.x, y0 + self.y, x1 + self.x, y1 + self.y) for _, (x0, y0, x1, y1) in self._shown.values()]

    @property
    def told(self) -> bool:
        """Whether take() has handed out everything."""
        return self._handover.told

    def forget_told(self) -> None:
        """Nobody has any of it now: take() begins again with everything."""
        self._handover.start_again()

    # ---- up to date

    def lay_out(self) -> None:
        """Gives all widgets of the visible panels their places, at once. Hidden ones drop what was being typed."""
        for panel in self.panels:
            if not panel.visible:
                panel.detach()
            elif panel.stale:
                panel.lay_out(self.scale, self.x, self.y)

    def settle(self, budget: float = math.inf) -> bool:
        """Brings the image up to date with the list of panels: which there are, where, in what order, which are hidden.
        False: this call has used up its budget, in seconds, and there is more to do, if only to hand on a new layout.
        With any budget at all something gets done, however slow the computer is."""
        deadline = time.perf_counter() + budget
        self._late = False
        self.lay_out()
        wanted = {id(p): p for p in self.panels if p.visible}
        for panel in wanted.values():
            if panel.paint_some(deadline, least=int(budget > 0.0)):
                return False
        fits = [i for i, (p, box) in self._shown.items() if wanted.get(i) is p and p.box == box and p.attached]
        if not list(self._shown) == list(wanted) == fits:
            self._change(wanted, fits)
        while self._unlaid:
            if budget <= 0.0:
                return False
            region = self._unlaid.pop(0)
            self._compose(region)
            self._handover.add(region, laid=True)
            self._late = time.perf_counter() > deadline
            if self._late:
                return False
        return True

    def _change(self, wanted: dict[int, Panel], fits: list[int]) -> None:
        """From now on it shows these panels, all painted. fits: those of them that are shown already as they are."""
        changed = [self._outer(box) for i, (_, box) in self._shown.items() if i not in fits]
        changed += [self._outer(p.box) for i, p in wanted.items() if i not in fits]
        for i, (panel, _) in self._shown.items():
            if i not in wanted:                             # perhaps not even in the list any more
                panel.detach()
                panel.dirty = []
        if [i for i in self._shown if i in wanted] != [i for i in wanted if i in self._shown]:
            changed, fits = [self.area], []                 # another order
        self._shown = {i: (p, p.box) for i, p in wanted.items()}
        self._above = {}
        for (_, low), (_, high) in itertools.combinations(self._shown.values(), 2):
            if intersect(low, high):
                self._above.setdefault(low, []).append(high)
        for i, panel in wanted.items():
            if i not in fits:
                panel.attach(self.pixels)
        for region in merged(changed):
            if region := intersect(region, self.area):
                self._unlaid += slices(region)

    def _compose(self, region: Box) -> None:
        """Lays everything inside `region` anew: shadows, cards, widgets."""
        panels, m = [p for p, _ in self._shown.values()], self.margin
        shadow = np.zeros((region[3] - region[1], region[2] - region[0]), np.uint8)
        for p in panels:
            outer = self._outer(p.box)
            if part := intersect(outer, region):
                view = shadow[within(part, region)]
                np.maximum(view, shadow_mask(*p.size, p.radius * self.scale, m)[within(part, outer)], out=view)
        for p in panels:
            for q in panels:                    # the cards are translucent: no shadow of another one may lie under them
                part = intersect(p.box, self._outer(q.box)) if q is not p else None
                if part and (part := intersect(part, region)):
                    view = shadow[within(part, region)]
                    coverage = round_rect_mask(*p.size, p.radius * self.scale)[within(part, p.box)]
                    view[...] = view * (255 - coverage.astype(np.uint16)) // 255
        packed = self._packed[within(region, self.area)]
        np.left_shift(shadow, 24, out=packed, dtype=np.uint32, casting="unsafe")
        for p in panels:
            if part := intersect(p.box, region):
                r = p.radius * self.scale
                painter, line = Painter(self.pixels, part), max(1.0, .75 * self.scale)
                painter.card(*p.box[:2], *p.size, p.color, r)
                painter.stroke(*p.box[:2], *p.size, T.HAIRLINE, r, line)
                painter.upper_edge(*p.box[:2], *p.size, T.EDGE_LIGHT, r, line)
                p.lie(part)

    # ---- for the caller

    def take(self, room: float = math.inf) -> list[Dirty]:
        """Copies of the rectangles that changed since the last call, the first time of everything. room: about how many
        pixels at most. The rest comes with the next calls."""
        complete = all(panel.attached for panel, _ in self._shown.values())
        for panel, place in self._shown.values():
            painted, panel.dirty = panel.dirty, []
            for box in painted:
                if any(intersect(box, card) for card in self._above.get(place, ())):
                    if not complete:
                        panel.dirty.append(box)     # a card above it is just being painted
                        continue
                    self._compose(box)              # it was painted over that card
                self._handover.add(box)
        of = self.x, self.y, self.x + self.area[2], self.y + self.area[3]
        return [Dirty(self.name, self.x + box[0], self.y + box[1], pixels, of, *group)
                for box, pixels, *group in self._handover.take(room, ready=not (self._unlaid or self._late))]
