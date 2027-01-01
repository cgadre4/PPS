"""
The user interface as the window's shader reads it (render/window_shader.py), on the CPU.

It is cut into tiles of 8 x 8 pixels. A map says for each place of the screen which tile is there, and an atlas holds every
different tile once. At 4K the interface takes 33 MB as an image. As tiles it takes 2, because most of the screen is empty and
most of a card has one colour, which stands in the map itself.

The cards of the screen are one plane. Menus, messages, tooltips and the overlay are layers above it, each with a map of its
own, so that showing one of them changes nothing else and fading it changes one number.
"""
from collections import deque
from collections.abc import Iterable
from typing import NamedTuple, Protocol

import numpy as np

from particle_mesh.render import window_shader as W
from particle_mesh.render.ring import Ring, numbers
from particle_mesh.render.window_shader import TILE

# Slots for what comes and goes over the cards, per unit of scale, besides those that the cards need at the start: the largest
# card twice, or every message, a menu and both cards of a tool. A larger atlas is a new texture, which would come just when the
# user does something. But every frame takes all of it to the window, so the overlay, the largest of all, does make it grow
RESERVE = 2900                  # the most is 2,800, at 4K and 1.7 times the usual size: all but the overlay, some cards twice
SLOT_STEP = 512                 # the number of slots is a multiple of this
GROWTH = 1.25                   # if they run out after all
# Tiles in the maps of all layers together, per unit of scale squared: the overlay takes 9,900, what stands there instead of
# hidden cards 4,900, a menu 2,600, and the settings as they were before a change 6,700 (counted). Without room for an old
# picture the change is seen at once
LAYER_ROOM = 26_000
# In a map: 0 is nothing, a number below this is a slot (from 1), any other the premultiplied colour of the whole tile, whose
# alpha is in the upper 8 bits
COLOR = 1 << 24
REMEMBERED = 256                # changes. Who asks for older ones gets everything
GAP = 8                         # slots: changed ones that are closer together are handed out in one piece
_MIX = np.random.default_rng(5).integers(1, 1 << 63, TILE * TILE, dtype=np.uint64) | np.uint64(1)


class Dirty(Protocol):
    """ui.kit.events.Dirty: a rectangle of the interface that has changed."""
    x: int                      # screen pixels, y down
    y: int
    pixels: np.ndarray          # (h, w, 4) premultiplied RGBA8, contiguous
    of: tuple[int, int, int, int] | None        # x0, y0, x1, y1 of all of the layer it belongs to


class _Part(NamedTuple):
    """A Dirty."""
    x: int
    y: int
    pixels: np.ndarray
    of: tuple[int, int, int, int]


class Interface(Protocol):
    """What the cards are handed to: UiTiles, or compose.UiPlane."""
    def put(self, dirty: Dirty) -> None: ...
    def show(self, layer: str, dirty: Dirty) -> None: ...
    def place(self, layer: str, opacity: float) -> None: ...
    def dim(self, amount: float) -> None: ...


class Change(NamedTuple):
    """Texels that are different now."""
    first: int
    data: np.ndarray            # uint32. A view of what is there now: copy it at once


class _Layer(NamedTuple):
    """A layer that is shown: where its map is, where it is on the screen, in tiles, and the same in pixels."""
    at: int
    x: int
    y: int
    across: int
    down: int
    box: tuple[int, int, int, int]

    @property
    def end(self):
        return self.at + self.across * self.down


class UiTiles:
    """
    `texels`, one after the other: the map of the cards, room for the maps of the layers, the atlas. Whoever has a copy of
    them keeps it up to date with changes_since().
    """

    def __init__(self, width: int, height: int, scale: float):
        """width, height: of the screen in pixels. scale: device pixels per logical pixel of the interface."""
        self.width, self.height, self.scale = width, height, scale
        self.across, self.down = -(-width // TILE), -(-height // TILE)
        self._cards = self.across * self.down
        self._room = round(LAYER_ROOM * scale ** 2)
        self.slots = 0                                      # set by the first put()
        self.texels = np.zeros(self._cards + self._room, np.uint32)
        self._users = np.ones(1, np.int64)                  # of each slot. Number 0 is none, and so never free
        self._key_of = np.zeros(1, np.uint64)
        self._slot_of: dict[int, int] = {}
        self._layers: dict[str, _Layer] = {}
        self._opacity: dict[str, float] = {"cards": 1.0}
        self._next = np.zeros(self._cards, np.uint32)       # of the map of the cards: what switch() puts there
        self._is_next = np.zeros(self._cards, bool)         # and where
        self._dim = 0.0
        self._ring: Ring | None = None
        self.version = 1                                    # of the texels
        self._log: deque[tuple[int, list[tuple[int, int]]]] = deque(maxlen=REMEMBERED)      # (version, [(first, end)])

    # ---- what is shown

    def put(self, dirty: Dirty) -> None:
        """A part of the cards. If the first one is not all of them, call make_room() after the last one."""
        if dirty.pixels.size:
            self._write(0, self.across, dirty, dirty.x, dirty.y)

    def prepare(self, dirty: Dirty) -> None:
        """A part of the cards that is not shown before switch(). Meanwhile put() must not change the same tiles."""
        if not dirty.pixels.size:
            return
        rect = self._rect_of(dirty, dirty.x, dirty.y)
        following, is_next = (array.reshape(self.down, self.across)[rect] for array in (self._next, self._is_next))
        whole = self._whole(dirty, dirty.x, dirty.y,
                            np.where(is_next, following, self._map(0, self.across, self.down)[rect]))
        following[:] = self._exchange(_tiles(whole), np.where(is_next, following, 0).ravel()).reshape(following.shape)
        is_next[:] = True

    def switch(self, eases: bool) -> None:
        """Shows all at once what prepare() was given. eases: what was there before stays as the layer window_shader.BEFORE,
        if its map has room: place() says how much of it is still seen."""
        at = np.flatnonzero(self._is_next)
        self.place(W.BEFORE, 0.0)
        if not len(at):
            return
        rows, columns = np.divmod(at, self.across)
        left, top, right, bottom = (int(n) for n in (columns.min(), rows.min(), columns.max() + 1, rows.max() + 1))
        if eases:
            self._keep(left, top, right, bottom)
        old, self.texels[at], self._is_next[:] = self.texels[at], self._next[at], False
        self._give_up(old)
        self._note([(top * self.across + left, (bottom - 1) * self.across + right)])

    def _keep(self, left, top, right, bottom):
        """This part of the cards, in tiles, as the layer BEFORE."""
        across, down = right - left, bottom - top
        if across * down + sum(layer.end - layer.at for layer in self._layers.values()) > self._room:
            return
        at = self._find_room(across * down)
        entries = self._map(0, self.across, self.down)[top:bottom, left:right].ravel()
        self.texels[at:at + len(entries)] = entries
        self._users += np.bincount(entries[(entries > 0) & (entries < COLOR)], minlength=len(self._users))
        self._layers[W.BEFORE] = _Layer(at, left, top, across, down, (left * TILE, top * TILE, right * TILE, bottom * TILE))
        self._opacity[W.BEFORE] = 1.0
        self._note([(at, at + len(entries))])

    def show(self, layer: str, dirty: Dirty) -> None:
        """A part of one of window_shader.LAYERS or of BARE. With another box than before (dirty.of) it takes the place of what
        the layer was, and the rest of the box is empty until its parts come. An empty array: the layer is gone."""
        before = self._layers.get(layer)
        if before and (not dirty.pixels.size or before.box != dirty.of):
            self._give_up(self.texels[before.at:before.end])
            del self._layers[layer]
        if not dirty.pixels.size:
            self._opacity.pop(layer, None)
            return
        if layer not in self._layers:
            x0, y0, x1, y1 = dirty.of
            left, top = x0 // TILE, y0 // TILE
            across, down = -(-x1 // TILE) - left, -(-y1 // TILE) - top
            at = self._find_room(across * down)
            self.texels[at:at + across * down] = 0
            self._layers[layer] = _Layer(at, left, top, across, down, dirty.of)
            self._opacity.setdefault(layer, 1.0)
            self._note([(at, at + across * down)])
        at, left, top, across, *_ = self._layers[layer]
        self._write(at, across, dirty, dirty.x - left * TILE, dirty.y - top * TILE)

    def place(self, layer: str, opacity: float) -> None:
        """How visible a layer that is shown is, 0 to 1, or "cards", all of them together. At first it is 1."""
        if layer == W.BEFORE and opacity <= 0.0 and (gone := self._layers.pop(layer, None)):
            self._give_up(self.texels[gone.at:gone.end])
        elif layer == "cards" or layer in self._layers:
            self._opacity[layer] = opacity

    @property
    def cards_seen(self) -> bool:
        """Whether they are visible at all."""
        return self._opacity["cards"] > 0.0

    def dim(self, amount: float) -> None:
        """Darkens the cards and the picture under the layers, 0 to 1."""
        self._dim = amount

    def ring(self, ring: Ring | None) -> None:
        self._ring = ring

    def make_room(self) -> None:
        """Slots for what is still to come: before the window sees any of this. Later they would be another texture."""
        wanted = self.used + round(RESERVE * self.scale)
        if wanted > self.slots:
            self._resize(wanted, self._room)

    # ---- for the window

    @property
    def used(self) -> int:
        """How many slots have a tile."""
        return len(self._slot_of)

    @property
    def size(self) -> int:
        """How many texels there are. It grows if the atlas has to."""
        return len(self.texels)

    def changes_since(self, seen: int) -> tuple[int, list[Change]]:
        """(the present version, what is different from the version `seen`). seen: 0 for who has nothing yet."""
        if seen == self.version:
            return seen, []
        if not self._log or seen < self._log[0][0] - 1:
            return self.version, [Change(0, self.texels)]
        ranges = _joined(part for version, parts in self._log if version > seen for part in parts)
        return self.version, [Change(first, self.texels[first:end]) for first, end in ranges]

    def write_header(self, header: np.ndarray, first: int) -> None:
        """Fills in the numbers about the interface (window_shader): header[k] is number k. first: the texel of the window's
        image where the texels of this begin."""
        header[W.CARDS_OPACITY] = seen = round(255 * self._opacity["cards"])
        header[W.MAP], header[W.ATLAS] = first if seen else 0, first + self._cards + self._room
        header[W.WIDTH], header[W.HEIGHT] = self.width, self.height
        header[W.RING_COLOR] = 0
        if ring := self._ring:
            header[W.RING:W.SIZE] = np.array(numbers(ring, self.height), np.int32).view(np.uint32)
            header[W.RING_COLOR] = 0xFF000000 | ring.color[2] << 16 | ring.color[1] << 8 | ring.color[0]
        header[W.DIM] = round(255 * self._dim)
        for i, name in enumerate((W.BEFORE, W.BARE, *W.LAYERS)):
            fields = header[W.OLD + i * W.LAYER_FIELDS:][:W.LAYER_FIELDS]
            layer, opacity = self._layers.get(name), round(255 * self._opacity.get(name, 0.0))
            if name == W.BARE:
                opacity = round(255 * W.bare_share(self._opacity["cards"], self._opacity.get(name, 0.0)))
            fields[W.LAYER_MAP] = first + layer.at if layer and opacity else 0
            if layer:
                fields[W.LAYER_X:] = *layer[1:5], opacity
        header[W.ABOVE] = bool(header[W.DIM] or header[W.LAYER:W.ABOVE:W.LAYER_FIELDS].any())

    def image(self, layer: str = "cards") -> np.ndarray:
        """The picture that the tiles make, packed, (tiles down * 8, tiles across * 8): of all cards, or of a layer."""
        if layer == "cards":
            return self._decoded(self._map(0, self.across, self.down))
        shown = self._layers[layer]
        return self._decoded(self._map(shown.at, shown.across, shown.down))

    def copy_to(self, other: "Interface") -> None:
        """Has another one show the same as this does now, but for the ring."""
        for name, (_, x, y, *_, box) in {"cards": (0, 0, 0, (0, 0, self.width, self.height)), **self._layers}.items():
            if name != W.BEFORE:
                left, top, right, bottom = box
                pixels = self.image(name)[top - y * TILE:bottom - y * TILE, left - x * TILE:right - x * TILE]
                part = _Part(left, top, np.ascontiguousarray(pixels).view(np.uint8).reshape(*pixels.shape, 4), box)
                other.put(part) if name == "cards" else other.show(name, part)
                other.place(name, self._opacity[name])
        other.dim(self._dim)

    # ---- tiles and slots

    def _map(self, at, across, down):
        """The first rows of a map as a rectangle, to read and to write."""
        return self.texels[at:at + across * down].reshape(down, across)

    @property
    def _atlas(self):
        return self.texels[self._cards + self._room:].reshape(-1, TILE * TILE)

    def _decoded(self, entries):
        """The pixels of a rectangle of a map."""
        flat = entries.ravel()
        tiles = np.repeat(flat[:, None], TILE * TILE, 1)
        slots = np.flatnonzero((flat > 0) & (flat < COLOR))
        tiles[slots] = self._atlas[flat[slots] - 1]
        down, across = entries.shape
        return tiles.reshape(down, across, TILE, TILE).swapaxes(1, 2).reshape(down * TILE, across * TILE)

    def _decode_line(self, entries, row, column, pixels):
        """Puts what is in one row or one column (-1: the last one) of a rectangle of a map into its pixels."""
        part = tuple(slice(None) if i is None else slice(i, i + 1 or None) for i in (row, column))
        place = tuple(slice(None) if i is None else slice(i * TILE, (i + 1) * TILE or None) for i in (row, column))
        pixels[place] = self._decoded(entries[part])

    def _write(self, at, across, dirty, x0, y0):
        """Puts pixels into a map that begins at the texel `at`, their corner at (x0, y0) of it."""
        rect = self._rect_of(dirty, x0, y0)
        (top, bottom), (left, right) = ((part.start, part.stop) for part in rect)
        entries = self._map(at, across, bottom)[rect]
        new = self._exchange(_tiles(self._whole(dirty, x0, y0, entries)), entries.ravel())
        self._map(at, across, bottom)[rect] = new.reshape(entries.shape)        # perhaps a larger array by now
        self._note([(at + top * across + left, at + (bottom - 1) * across + right)])

    @staticmethod
    def _rect_of(dirty, x0, y0):
        """The tiles that it reaches into, if its corner is at (x0, y0)."""
        h, w = dirty.pixels.shape[:2]
        return slice(y0 // TILE, -(-(y0 + h) // TILE)), slice(x0 // TILE, -(-(x0 + w) // TILE))

    def _whole(self, dirty, x0, y0, entries):
        """Its pixels, made up to whole tiles. entries: what is in the map there."""
        pixels = _packed(dirty)
        h, w = pixels.shape
        whole = _room_for(pixels, *entries.shape[::-1])
        if whole is not pixels:                 # tiles at its edges that are only partly new
            cut = {(0, None): y0 % TILE, (-1, None): (y0 + h) % TILE, (None, 0): x0 % TILE, (None, -1): (x0 + w) % TILE}
            for (row, column), is_cut in cut.items():
                if is_cut:
                    self._decode_line(entries, row, column, whole)
            whole[y0 % TILE:, x0 % TILE:][:h, :w] = pixels
        return whole

    def _exchange(self, tiles, old):
        """The entries for these tiles, (n, 64), which take the place of the entries `old`. First come those that the atlas
        has already, then the old ones are given up, and only then new ones are stored: or a card that is painted anew
        would take twice its place."""
        new = tiles[:, 0].copy()
        plain = (tiles == new[:, None]).all(1) & ((new == 0) | (new >= COLOR))
        detail = np.flatnonzero(~plain)
        tiles = tiles[detail]
        keys, slots, first, which, count = self._told_apart(tiles)
        self._users[slots] += np.where(slots > 0, count, 0)
        self._give_up(old)
        fresh = np.flatnonzero(slots == 0)
        if len(fresh):
            slots[fresh] = free = self._free(len(fresh))
            self._users[free], self._key_of[free] = count[fresh], keys[fresh]
            self._slot_of.update(zip(keys[fresh].tolist(), free.tolist(), strict=True))
            self._atlas[free - 1] = tiles[first[fresh]]
            start = self._cards + self._room - TILE * TILE
            self._note((start + a * TILE * TILE, start + b * TILE * TILE) for a, b in _runs(free))
        new[detail] = slots[which]
        return new

    def _told_apart(self, tiles):
        """(their keys, their slots or 0, first, which, count) of the different ones among the tiles, the last three as
        np.unique gives them. Tiles with the same key are compared; one that is another tile in spite of it gets another key.
        """
        slot_of = self._slot_of.get
        keys = tiles.astype(np.uint64) @ _MIX
        while True:
            unique, first, which, count = np.unique(keys, return_index=True, return_inverse=True, return_counts=True)
            slots = np.array([slot_of(key, 0) for key in unique.tolist()], np.int64)
            like = tiles[first]
            known = np.flatnonzero(slots)
            like[known] = self._atlas[slots[known] - 1]
            different = (like[which] != tiles).any(1)
            if not different.any():
                return unique, slots, first, which, count
            keys[different] += np.uint64(1)

    def _give_up(self, entries):
        """Entries of a map that nobody uses there any more."""
        slots = entries[(entries > 0) & (entries < COLOR)]
        if len(slots):
            self._users -= np.bincount(slots, minlength=len(self._users))
            for slot in np.unique(slots[self._users[slots] == 0]).tolist():
                del self._slot_of[int(self._key_of[slot])]

    def _free(self, count):
        """The numbers of so many slots that nobody uses, the lowest first."""
        free = np.flatnonzero(self._users == 0)
        if len(free) < count and W.BEFORE in self._layers:
            self.place(W.BEFORE, 0.0)
            free = np.flatnonzero(self._users == 0)
        if len(free) < count:
            wanted = self.used + count + (0 if self.slots else round(RESERVE * self.scale))
            self._resize(max(wanted, round(self.slots * GROWTH)), self._room)
            free = np.flatnonzero(self._users == 0)
        return free[:count]

    def _find_room(self, count):
        """Where the map of a layer with so many tiles can be."""
        at = 0
        taken = sorted(self._layers.items(), key=lambda item: item[1].at)
        for _, other in taken:
            if other.at - self._cards - at >= count:
                return self._cards + at
            at = other.end - self._cards
        if at + count <= self._room:
            return self._cards + at
        # Move the others together
        end = self._cards
        for name, other in taken:
            self.texels[end:end + other.end - other.at] = self.texels[other.at:other.end].copy()
            self._layers[name] = other._replace(at=end)
            end = self._layers[name].end
        self._note([(self._cards, end)])
        if end - self._cards + count > self._room:
            self._resize(self.slots, end - self._cards + count)
        return end

    def _resize(self, slots, room):
        slots = -(-slots // SLOT_STEP) * SLOT_STEP
        texels = np.zeros(self._cards + room + slots * TILE * TILE, np.uint32)
        kept = self._cards + min(room, self._room)
        texels[:kept] = self.texels[:kept]
        atlas = self.texels[self._cards + self._room:]
        texels[self._cards + room:][:len(atlas)] = atlas
        self.texels, self.slots, self._room = texels, slots, room
        self._users, self._key_of = (np.concatenate((old, np.zeros(slots + 1 - len(old), old.dtype)))
                                     for old in (self._users, self._key_of))
        self._log.clear()                   # everything is in another place
        self.version += 1

    def _note(self, ranges):
        self.version += 1
        self._log.append((self.version, list(ranges)))


def _packed(dirty):
    pixels = dirty.pixels
    return pixels.reshape(-1).view(np.uint32).reshape(pixels.shape[:2]) if pixels.size else np.zeros((0, 0), np.uint32)


def _room_for(pixels, across, down):
    """An empty image of so many tiles, or the pixels themselves if they are just that large."""
    size = down * TILE, across * TILE
    return pixels if pixels.shape == size else np.zeros(size, np.uint32)


def _tiles(pixels):
    """An image as tiles, (n, 64)."""
    down, across = pixels.shape[0] // TILE, pixels.shape[1] // TILE
    return pixels.reshape(down, TILE, across, TILE).swapaxes(1, 2).reshape(-1, TILE * TILE)


def _runs(slots):
    """Sorted numbers of slots as ranges (first, end). Small gaps are filled."""
    cuts = [0, *(np.flatnonzero(slots[1:] - slots[:-1] > GAP) + 1).tolist(), len(slots)]
    return [(int(slots[a]), int(slots[b - 1]) + 1) for a, b in zip(cuts[:-1], cuts[1:], strict=True)]


def _joined(ranges: Iterable[tuple[int, int]]) -> list[tuple[int, int]]:
    """Sorted, and those that touch or overlap as one."""
    out: list[tuple[int, int]] = []
    for first, end in sorted(ranges):
        if out and first <= out[-1][1]:
            out[-1] = out[-1][0], max(end, out[-1][1])
        else:
            out.append((first, end))
    return out
