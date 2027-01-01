"""The user interface as tiles: whatever changes, the tiles make the same picture, and nothing is stored twice or kept."""
from types import SimpleNamespace

import numpy as np
import pytest

from particle_mesh.render import ui_tiles
from particle_mesh.render import window_shader as W
from particle_mesh.render.ring import Ring
from particle_mesh.render.ui_tiles import UiTiles


def dirty(pixels, x=0, y=0, of=None):
    """pixels: (h, w) packed. of: the box of the layer they are a part of, all of it if None."""
    return SimpleNamespace(x=x, y=y, pixels=np.ascontiguousarray(pixels, np.uint32).view(np.uint8).reshape(*pixels.shape, 4),
                           of=of or (x, y, x + pixels.shape[1], y + pixels.shape[0]))


GONE = dirty(np.zeros((0, 0)))


def drawing(rng, h, w):
    """Something like an interface: empty places, plain ones, and some detail. Premultiplied."""
    image = np.zeros((h, w), np.uint32)
    for _ in range(4):
        y, x = rng.integers(0, h), rng.integers(0, w)
        part = image[y:y + rng.integers(1, 40), x:x + rng.integers(1, 40)]
        part[...] = 0x80102030 if rng.random() < 0.5 else 0xFF000000 + rng.integers(0, 4, part.shape)
    return image


def detailed(image):
    """How many different tiles there are that are not of one colour."""
    h, w = image.shape
    whole = np.zeros((-(-h // 8) * 8, -(-w // 8) * 8), np.uint32)
    whole[:h, :w] = image
    tiles = whole.reshape(len(whole) // 8, 8, -1, 8).swapaxes(1, 2).reshape(-1, 64)
    return {tile.tobytes() for tile in tiles if (tile != tile[0]).any()}


class Copy:
    """Somebody who follows the changes, as a slot of the presenter does."""

    def __init__(self, tiles):
        self.tiles, self.texels, self.seen = tiles, np.zeros(0, np.uint32), 0

    def follow(self):
        if len(self.texels) != self.tiles.size:
            self.texels, self.seen = np.zeros(self.tiles.size, np.uint32), 0
        self.seen, changes = self.tiles.changes_since(self.seen)
        for first, data in changes:
            self.texels[first:first + len(data)] = data
        assert np.array_equal(self.texels, self.tiles.texels)
        return sum(len(data) for _, data in changes)


@pytest.mark.parametrize("size", [(200, 320), (203, 317)])
def test_random_changes_give_the_same_picture_as_a_new_plane(size):
    rng = np.random.default_rng(1)
    h, w = size
    plane = drawing(rng, h, w)
    tiles = UiTiles(w, h, 0.1)
    often, seldom = Copy(tiles), Copy(tiles)
    tiles.put(dirty(plane))
    for k in range(120):
        x, y = rng.integers(0, w), rng.integers(0, h)
        new = drawing(rng, h, w)[y:y + rng.integers(1, 90), x:x + rng.integers(1, 90)]
        plane[y:y + new.shape[0], x:x + new.shape[1]] = new
        tiles.put(dirty(new, x, y))
        often.follow()
        if k % 7 == 0:
            seldom.follow()
        if k % 10 == 0:
            assert np.array_equal(tiles.image()[:h, :w], plane)
            assert tiles.used == len(detailed(plane))
    seldom.follow()
    tiles.put(dirty(np.zeros((h, w))))
    assert tiles.used == 0 and tiles._users.sum() == 1 and not tiles.image().any()


def test_two_tiles_with_the_same_key_stay_two(monkeypatch):
    monkeypatch.setattr(ui_tiles, "_MIX", np.zeros(64, np.uint64))
    rng = np.random.default_rng(2)
    plane = 0xFF000000 + rng.integers(0, 3, (32, 32), np.uint32)
    tiles = UiTiles(32, 32, 1.0)
    tiles.put(dirty(plane))
    tiles.put(dirty(plane[8:24, 8:24], 0, 0))           # some of them again, in another place
    plane[:16, :16] = plane[8:24, 8:24].copy()
    assert np.array_equal(tiles.image(), plane) and tiles.used == len(detailed(plane))
    tiles.put(dirty(np.zeros((32, 32))))
    assert tiles.used == 0


def noise(seed, count, across):
    """Tiles that are all different."""
    return np.random.default_rng(seed).integers(1, 255, (count // across * 8, across * 8), np.uint32) + 0xFF000000


def test_the_atlas_grows_only_if_it_has_to(monkeypatch):
    monkeypatch.setattr(ui_tiles, "RESERVE", 0)
    tiles = UiTiles(256, 128, 1.0)
    tiles.put(dirty(noise(0, 512, 32)))
    copy = Copy(tiles)
    copy.follow()
    assert tiles.slots == tiles.used == 512
    tiles.put(dirty(noise(1, 512, 32)))                 # all of them are new: the old ones make room first
    assert tiles.slots == 512 and copy.follow() < tiles.size
    menu = noise(2, 64, 8)
    tiles.show("menu", dirty(menu, 16, 24))
    assert tiles.slots == 1024 and np.array_equal(tiles.image("menu"), menu)
    assert np.array_equal(tiles.image(), noise(1, 512, 32))
    assert copy.follow() == tiles.size
    tiles.show("menu", GONE)
    assert tiles.used == 512 and tiles.slots == 1024


def test_layers_find_room_for_their_maps(monkeypatch):
    monkeypatch.setattr(ui_tiles, "LAYER_ROOM", 100)
    tiles = UiTiles(400, 400, 1.0)
    tiles.put(dirty(np.zeros((400, 400))))
    pictures = {"toasts": noise(1, 40, 4), "menu": noise(2, 40, 5), "tooltip": noise(3, 20, 5)}
    copy = Copy(tiles)

    def check():
        copy.follow()
        for name, picture in pictures.items():
            assert np.array_equal(tiles.image(name), picture)
        places = sorted(tiles._layers.values())
        assert all(a.end <= b.at for a, b in zip(places, places[1:], strict=False))
        assert places[-1].end <= tiles._cards + tiles._room
    for name, picture in pictures.items():
        tiles.show(name, dirty(picture, 8, 16))
    check()
    size = tiles.size
    del pictures["toasts"]
    tiles.show("toasts", GONE)
    pictures["tooltip"] = noise(4, 60, 6)               # fits only after the menu has been moved
    tiles.show("tooltip", dirty(pictures["tooltip"], 8, 16))
    check()
    assert tiles.size == size
    pictures["overlay"] = noise(5, 90, 10)
    tiles.show("overlay", dirty(pictures["overlay"], 0, 0))
    check()
    assert tiles.size > size


def test_a_layer_between_the_tiles():
    tiles = UiTiles(400, 400, 1.0)
    tiles.put(dirty(np.zeros((400, 400))))
    picture = noise(1, 6, 3)[:13, :21]
    tiles.show("menu", dirty(picture, 11, 30))
    shown = tiles.image("menu")
    assert shown.shape == (24, 24) and np.array_equal(shown[6:19, 3:24], picture)
    shown[6:19, 3:24] = 0
    assert not shown.any()


def test_a_layer_comes_in_parts_and_changes_in_place():
    tiles = UiTiles(400, 400, 1.0)
    tiles.put(dirty(np.zeros((400, 400))))
    copy, picture, of = Copy(tiles), noise(1, 60, 10)[:45, :77], (13, 21, 90, 66)
    for top, bottom in ((0, 11), (11, 30), (30, 45)):
        tiles.show("overlay", dirty(picture[top:bottom], 13, 21 + top, of))
        copy.follow()
    left, top = 13 % 8, 21 % 8
    assert np.array_equal(tiles.image("overlay")[top:top + 45, left:left + 77], picture)
    picture[20:29, 30:50] = 0xFF123456
    tiles.show("overlay", dirty(picture[20:29, 30:50], 43, 41, of))
    assert copy.follow() < 1000 and np.array_equal(tiles.image("overlay")[top:top + 45, left:left + 77], picture)
    tiles.show("overlay", dirty(noise(2, 6, 3), 13, 21))        # another box: another layer
    assert tiles.image("overlay").shape == (24, 32) and tiles.used == 12
    tiles.show("overlay", GONE)
    assert tiles.used == 0


def test_a_prepared_change_shows_at_once_and_the_old_picture_goes_slowly(monkeypatch):
    monkeypatch.setattr(ui_tiles, "LAYER_ROOM", 600)
    monkeypatch.setattr(ui_tiles, "RESERVE", 0)
    tiles, plane = UiTiles(400, 400, 1.0), np.zeros((400, 400), np.uint32)
    plane[80:240, 40:200] = noise(1, 400, 20)
    tiles.put(dirty(plane))
    copy, old, new = Copy(tiles), plane.copy(), noise(2, 400, 20)
    copy.follow()
    for top in range(0, 160, 40):
        tiles.prepare(dirty(new[top:top + 40], 44, 80 + top))
        plane[300:310, 300 + top:310 + top] = 0xFF00FF00 + top
        tiles.put(dirty(plane[300:310, 300 + top:310 + top], 300 + top, 300))       # something else goes on
        old[300:310] = plane[300:310]
        copy.follow()
        assert np.array_equal(tiles.image()[:400, :400], old)
    tiles.switch(True)
    plane[80:240, 44:204] = new
    copy.follow()
    before = tiles._layers[W.BEFORE]
    assert np.array_equal(tiles.image()[:400, :400], plane)
    assert before.box == (40, 80, 208, 240) and np.array_equal(tiles.image(W.BEFORE), old[80:240, 40:208])
    size = tiles.size
    tiles.put(dirty(noise(3, 256, 32), 0, 0))           # needs the slots: the old picture goes before the atlas grows
    assert W.BEFORE not in tiles._layers and tiles.size == size
    tiles.prepare(dirty(np.zeros((400, 400))))                  # its map would not fit: no old picture, but all at once
    tiles.switch(True)
    assert W.BEFORE not in tiles._layers and not tiles.image().any() and tiles.used == 0 and tiles._users.sum() == 1
    tiles.switch(True)
    header = np.zeros(W.SIZE, np.uint32)
    tiles.place("cards", 0.0)
    tiles.write_header(header, 1000)
    assert not header[[W.MAP, W.CARDS_OPACITY]].any() and not tiles.cards_seen


def test_the_header():
    tiles = UiTiles(400, 301, 1.0)
    tiles.put(dirty(np.zeros((301, 400))))
    header = np.full(W.SIZE, 7, np.uint32)
    tiles.write_header(header, 1000)
    assert (header[W.MAP], header[W.WIDTH], header[W.HEIGHT]) == (1000, 400, 301)
    assert header[W.ATLAS] == 1000 + 50 * 38 + ui_tiles.LAYER_ROOM
    assert not header[[W.RING_COLOR, W.DIM, W.ABOVE]].any() and header[W.CARDS_OPACITY] == 255
    tiles.ring(Ring((10.5, -2.0), 20.0, (1, 2, 3)))
    tiles.dim(0.5)
    tiles.show("menu", dirty(noise(1, 6, 3), 16, 40))
    tiles.show("tooltip", dirty(noise(1, 6, 3), 16, 40))
    tiles.place("menu", 0.25)
    tiles.place("tooltip", 0.0)
    tiles.write_header(header, 1000)
    assert header.astype(np.int32)[[W.RING_COLOR, W.DIM]].tolist() == [0xFF030201 - 2 ** 32, 128]
    assert header.astype(np.int32)[W.RING:].tolist() == [168, 303 * 16, 320, 0, 1 << 14, *[0] * (W.SIZE - W.RING - 5)]
    menu = header[W.LAYER + W.LAYER_FIELDS:][:W.LAYER_FIELDS]
    assert header[W.ABOVE] == 1 and menu.tolist() == [1000 + 50 * 38, 2, 5, 3, 2, 64]
    assert not header[[W.OLD, W.INSTEAD, W.LAYER, W.LAYER + 2 * W.LAYER_FIELDS, W.LAYER + 3 * W.LAYER_FIELDS]].any()
    tiles.show("menu", GONE)
    tiles.show("menu", dirty(noise(1, 6, 3), 16, 40))                   # begins anew
    tiles.write_header(header, 1000)
    assert menu[W.LAYER_OPACITY] == 255
