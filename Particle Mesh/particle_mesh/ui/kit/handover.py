"""
Which parts of an image have changed, and in what pieces they are handed on.

What is small is handed on at once. What is larger than the room in a frame, and all that a new layout has changed, is a
group: its pixels are taken at one moment and handed on in pieces over several frames, and none of them may be shown
before the last one is there. So nobody ever sees a part of a card. Other changes go on meanwhile, but one that touches
the same tiles waits until the group is through.
"""
import math
from collections import deque
from collections.abc import Iterable
from typing import NamedTuple

import numpy as np

from particle_mesh.ui.kit.painter import Box, intersect

TILE = 8                    # a group consists of whole tiles of render/ui_tiles.py


class Piece(NamedTuple):
    box: Box
    pixels: np.ndarray          # a copy
    together: bool = False      # a part of a group
    last: bool = True           # of its group
    eases: bool = False         # the group is a new layout, which may take the place of the old one little by little


def merged(boxes: Iterable[Box]) -> list[Box]:
    """The boxes with those that overlap joined into one."""
    out: list[Box] = []
    for box in boxes:
        while (other := next((o for o in out if intersect(o, box)), None)) is not None:
            out.remove(other)
            box = min(box[0], other[0]), min(box[1], other[1]), max(box[2], other[2]), max(box[3], other[3])
        out.append(box)
    return out


def _size(box: Box) -> int:
    return (box[2] - box[0]) * (box[3] - box[1])


class Handover:
    def __init__(self, pixels: np.ndarray):
        """pixels: the image, which stays the same array."""
        self._pixels = pixels
        self._area: Box = (0, 0, pixels.shape[1], pixels.shape[0])
        self.start_again()

    def start_again(self) -> None:
        """Nobody has any of it now."""
        self._fresh = True                      # the first round: nobody sees the image before it is over
        self._loose: list[Box] = [self._area]   # changed since take()
        self._laid: list[Box] = []              # changed by a new layout
        self._group: deque[Piece] = deque()     # what is left of one
        self._held: list[Box] = []              # where that group is

    @property
    def told(self) -> bool:
        """Whether take() has handed on everything."""
        return not (self._fresh or self._loose or self._laid or self._group)

    def add(self, box: Box, laid: bool = False) -> None:
        """Something has changed there. laid: because of a new layout."""
        (self._laid if laid and not self._fresh else self._loose).append(box)

    def take(self, room: float, ready: bool) -> list[Piece]:
        """What comes next, about `room` pixels at most, but at least one piece of a group. ready: the new layout is all
        in the image."""
        if self._fresh:
            return self._first_round(room)
        out: list[Piece] = []
        if ready and self._laid and not self._group:
            self._begin(self._laid, room, eases=True)
            self._laid = []
        first = True
        for _ in range(2):                      # what had to wait for a group may follow it at once
            loose, large, self._loose = merged(self._loose), [], []
            for box in sorted(loose, key=_size):
                if any(intersect(self._tiles(box), held) for held in (*self._held, *map(self._tiles, self._laid))):
                    self._loose.append(box)
                elif _size(box) <= room:
                    out.append(self._piece(box))
                    room -= _size(box)
                else:
                    large.append(box)
            if large and not self._group:
                self._begin([large.pop()], room, eases=False)
            self._loose += large
            if not self._group:
                break
            while self._group and (first or _size(self._group[0].box) <= room):
                out.append(self._group.popleft())
                room, first = room - _size(out[-1].box), False
            if self._group:
                break
            self._held = []
        return out

    def _first_round(self, room):
        """From the top down, what is small first."""
        out, boxes, self._loose = [], merged(self._loose), []
        for x0, y0, x1, y1 in sorted(boxes, key=lambda box: box[3] - box[1]):
            end = y1 if room >= (x1 - x0) * (y1 - y0) else max(y0, int(y0 + room / (x1 - x0)) // TILE * TILE)
            if end > y0:
                out.append(self._piece((x0, y0, x1, end)))
                room -= (end - y0) * (x1 - x0)
            if end < y1:
                self._loose.append((x0, end, x1, y1))
        self._fresh = bool(self._loose)
        return out

    def _begin(self, boxes, room, eases):
        """Takes what the image shows now there, in pieces of half the room, or small changes would hold it up."""
        self._held = merged(self._tiles(box) for box in boxes)
        for x0, y0, x1, y1 in self._held:
            rows = y1 - y0 if room == math.inf else max(int(room / 2 / (x1 - x0)) // TILE, 1) * TILE
            for top in range(y0, y1, rows):
                self._group.append(self._piece((x0, top, x1, min(top + rows, y1)))._replace(
                    together=True, last=False, eases=eases))
        self._group[-1] = self._group[-1]._replace(last=True)
        self._loose = [box for box in self._loose if not any(intersect(box, held) == box for held in self._held)]

    def _tiles(self, box):
        """The box made up to whole tiles."""
        x0, y0, x1, y1 = (v // TILE * TILE for v in (*box[:2], box[2] + TILE - 1, box[3] + TILE - 1))
        return intersect((x0, y0, x1, y1), self._area)

    def _piece(self, box):
        x0, y0, x1, y1 = box
        return Piece(box, self._pixels[y0:y1, x0:x1].copy())
