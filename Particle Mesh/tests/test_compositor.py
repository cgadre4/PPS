"""The picture and the user interface in one frame: what the shader of the window makes of them, against torch."""
import dataclasses
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from particle_mesh.render import screenshot
from particle_mesh.render import window_shader as W
from particle_mesh.render.colormap import ALPHA, MAX_COLORS, SHORT_COLORS, SHORT_MARK, Indexed, compact
from particle_mesh.render.compose import UiPlane, blend
from particle_mesh.render.density import DensityPicture, Picture
from particle_mesh.render.frame_presenter import FramePresenter
from particle_mesh.render.ggui_present import draw_host_image
from particle_mesh.render.ggui_window import Window, join
from particle_mesh.render.palettes import Palettes
from particle_mesh.render.ring import MARKS, Ring
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.render.viewport import EDGE
from particle_mesh.view_state import ViewState
from support import DEVICE

SIZES = (640, 360), (633, 355)
RINGS = Ring((300.5, 120.0), 60.0, (122, 184, 255)), Ring((3.0, 350.0), 25.3, (255, 107, 107))
OUTLINES = (Ring((311.3, 140.5), 170.2, (122, 184, 255), 90.7), Ring((630.0, 4.0), 40.0, (255, 107, 107), 0.1),
            Ring((311.3, 140.5), 120.2, (122, 184, 255), 60.7, angle=0.6), Ring((90.0, 90.0), 70.0, (255, 107, 107), 4.0, -1.2),
            Ring((200.4, 200.0), 80.0, (122, 184, 255), hole=64.0, arrow=(100.0, 30.0)))
MARKED = [Ring((300.5 + 9 * k, 131.3), 88.0 - 11 * k, (122, 184, 255), mark=mark) for k, mark in enumerate(MARKS)] + [
    Ring((200.0, 97.0), 60.0, (255, 107, 107), arrow=(171.3, -52.0)),
    Ring((40.0, 300.0), 30.0, (255, 107, 107), arrow=(-3.0, 0.0)), Ring((320.3, 200.0), 70.0, (255, 107, 107), mark="out",
                                                                                        arrow=(0.0, 119.0))]
# x, y, across, down in pixels. Most lie between the tiles, and the last one ends at the corner of the smaller screen
PLACES = {"toasts": (203, 61, 130, 90), "menu": (240, 80, 160, 120), "tooltip": (3, 0, 64, 24), "overlay": (473, 195, 160, 160)}
GONE = SimpleNamespace(x=0, y=0, pixels=np.zeros((0, 0, 4), np.uint8))


def colors(w, h, seed=0, contrast=256):
    """Random packed colours, at most so many levels apart."""
    generator = torch.Generator().manual_seed(seed)
    r, g, b = torch.randint(128 - contrast // 2, 128 + contrast // 2, (3, w, h), generator=generator, dtype=torch.int32)
    return (r + (g << 8) + (b << 16) + ALPHA).to(DEVICE)


def numbers(w, h, each=2):
    """each: how many share a texel."""
    if each == 2:
        table, few = colors(1, MAX_COLORS)[0], None
    else:
        table = colors(1, 900)[0].repeat_interleave(5)          # neighbours are often the same
        few = compact(table)
    index = torch.randint(0, len(table) + 1, (w, h), generator=torch.Generator().manual_seed(1), dtype=torch.int32)
    return Indexed(index.to(DEVICE), table, colors(1, 1, seed=5)[0], few)


def colors_of(picture):
    """In packed colours."""
    return torch.cat((picture.colors, picture.marks))[picture.index] if isinstance(picture, Indexed) else picture


def bytes_of(packed):
    """[x, y, rgb] on the host."""
    return packed.contiguous().view(torch.uint8).view(*packed.shape, 4)[..., :3].cpu().numpy()


def drawing(x, y, w, h, seed):
    """Premultiplied: nothing, shadows, solid places and half-transparent ones, as cards have them."""
    rng = np.random.default_rng(seed)
    alpha = np.kron(rng.choice([0, 60, 128, 200, 214, 255], (h // 12 + 1, w // 12 + 1)), np.ones((12, 12), int))[:h, :w]
    pixels = np.dstack((rng.integers(0, 256, (h, w, 3)), np.full((h, w), 255))) * alpha[..., None] // 255
    pixels[h // 2:, :, :3] = 0
    return SimpleNamespace(x=x, y=y, pixels=np.ascontiguousarray(pixels, np.uint8),
                           of=(x, y, x + pixels.shape[1], y + pixels.shape[0]))


class Screen:
    """A window, and the same interface for the shader and for torch."""

    def __init__(self, width, height):
        self.width, self.height = width, height
        self.window = Window("tests", (width, height), show_window=False)
        self.canvas = self.window.get_canvas()

    def fresh(self, overlap=False):
        self.presenter = FramePresenter(self.width, self.height, overlap, shader=True)
        self.tiles, self.plane = UiTiles(self.width, self.height, 0.5), UiPlane(self.width, self.height, DEVICE)
        self.tell("put", drawing(0, 0, self.width, self.height, seed=0))
        return self

    def tell(self, what, *arguments):
        for interface in self.tiles, self.plane:
            getattr(interface, what)(*arguments)

    def read(self):
        """Draws what the window has been given. Returns it, 0 to 255."""
        self.frame = self.window.get_image_buffer_as_numpy()[..., :3] * 255.0
        return self.frame

    def apart(self, picture, glass=None):
        """How many levels the window and torch are apart at most."""
        self.presenter.submit(picture, glass=glass, ui=self.tiles)
        self.presenter.present(self.canvas, self.tiles)
        return np.abs(self.read() - bytes_of(blend(colors_of(picture), self.plane, glass))).max()


@pytest.fixture(scope="module", params=SIZES, ids=lambda size: f"{size[0]}x{size[1]}")
def one_screen(request):
    screen = Screen(*request.param)
    try:
        if not screen.window.has_shader:
            pytest.skip("another version of Taichi")
        yield screen
    finally:
        del screen.canvas
        screen.window.destroy()


@pytest.fixture
def screen(one_screen):
    return one_screen.fresh()


@pytest.mark.parametrize("frosted", [False, True])
@pytest.mark.parametrize("kind", ["two numbers", "three numbers", 1, 2, 4])
def test_the_window_shows_what_torch_makes(screen, kind, frosted):
    """Every kind of picture under the brush, the cards, the dimmed screen and all layers."""
    w, h = screen.width, screen.height
    if kind == "two numbers" and h % 2:
        pytest.skip("two of them share a texel, so such a screen gets colours")
    # The sampler mixes in steps of 1 / 256: the colours of larger cells must not be too far apart
    if isinstance(kind, str):
        picture = numbers(w, h, 2 if kind == "two numbers" else 3)
    else:
        picture = colors(w // kind, h // kind, contrast=256 if kind == 1 else 64)
    glass = colors(*W.glass_size(w, h), seed=2) if frosted else None
    assert screen.apart(picture, glass) <= 1.0
    for ring in (*RINGS, *OUTLINES, *MARKED):
        screen.tell("ring", ring)
        assert screen.apart(picture, glass) <= 1.0
    screen.tell("dim", 0.4)
    for k, (name, place) in enumerate(PLACES.items()):
        screen.tell("show", name, drawing(*place, seed=k + 1))
        screen.tell("place", name, 0.7)
    assert screen.apart(picture, glass) <= 1.0


def test_each_layer_at_each_opacity(screen):
    picture = colors(screen.width, screen.height)
    for k, (name, place) in enumerate(PLACES.items()):
        x, y, w, h = place
        screen.tell("show", name, drawing(*place, seed=k + 1))
        frames = []
        for opacity in (0.0, 128 / 255, 1.0):
            screen.tell("place", name, opacity)
            assert screen.apart(picture) <= 1.0
            frames.append(screen.frame)
        for one, other in zip(frames, frames[1:], strict=False):
            changed = (one != other).any(2)[:, ::-1]                    # y down
            assert changed[x:x + w, y:y + h].any()
            changed[x:x + w, y:y + h] = False
            assert not changed.any()
        screen.tell("show", name, GONE)
        assert screen.apart(picture) <= 1.0 and np.array_equal(screen.frame, frames[0])


@pytest.mark.parametrize("frosted", [False, True])
def test_the_cards_change_and_go_as_one(screen, frosted):
    """A change that is prepared is not seen before switch(). Then every frame is a mixture of the old picture and the new one,
    the same in all places, and so is every frame while the cards go."""
    w, h = screen.width, screen.height
    picture, glass = colors(w, h, contrast=100), colors(*W.glass_size(w, h), seed=2, contrast=100) if frosted else None
    new = drawing(0, 0, w, h, seed=8).pixels

    def frame(**opacity):
        for layer, part in opacity.items():
            screen.tell("place", layer, part)
        assert screen.apart(picture, glass) <= 1.0
        return screen.frame[:, ::-1].transpose(1, 0, 2)         # y down

    old = frame()
    for top, bottom in (40, 104), (104, 192):
        screen.tell("prepare", SimpleNamespace(x=80, y=top, pixels=np.ascontiguousarray(new[top:bottom, 80:400])))
        screen.tell("put", SimpleNamespace(x=480, y=200, pixels=np.ascontiguousarray(new[200:210, 480:490])))
        seen = frame()
        assert np.array_equal(seen[:200, :480], old[:200, :480]) and np.array_equal(seen[210:], old[210:])
    old = seen
    screen.tell("switch", True)
    assert np.abs(frame() - old).max() <= 1.0, "it begins with the old picture"
    half, there = frame(before=128 / 255), frame(before=0.0)
    changed = (there != old).any(2)
    assert changed[40:192, 80:400].mean() > 0.3
    changed[40:192, 80:400] = False
    assert not changed.any() and np.abs(half - (old * 128 + there * 127) / 255).max() <= 1.5
    gone = frame(cards=0.0)
    assert np.abs(gone - bytes_of(picture)[:, ::-1].transpose(1, 0, 2)).max() <= 1.0
    assert np.abs(frame(cards=51 / 255) - (gone * 0.8 + there * 0.2)).max() <= 1.5
    assert np.array_equal(frame(cards=1.0), there)
    screen.tell("show", W.BARE, drawing(330, 60, 200, 150, seed=9))             # what comes in their place as they go
    bare = frame(cards=0.0, bare=1.0)
    assert (bare != gone).any(2)[60:210, 330:530].mean() > 0.3
    assert np.abs(frame(cards=51 / 255, bare=204 / 255) - (bare * 0.8 + there * 0.2)).max() <= 1.5
    assert np.array_equal(frame(cards=1.0, bare=0.0), there)


def test_the_interface_is_always_the_newest(screen):
    """Of overlapped frames the picture is the one before. Only what has changed goes to the window, also when the atlas
    grows and when the kind of the picture changes."""
    w, h = screen.width, screen.height
    screen.fresh(overlap=True)
    pictures = [colors(w, h, seed=k) for k in range(6)]
    pictures[2] = numbers(w, h, 3)
    if h % 2 == 0:
        pictures[4] = numbers(w, h)
    for k, picture in enumerate(pictures):
        screen.tell("put", drawing(20 * k, 11, 100, 90, seed=k))
        screen.presenter.submit(picture, ui=screen.tiles)
        size = screen.tiles.size
        screen.tell("put", drawing(20 * k, 130, 80, 60, seed=k))        # between the two calls
        if k == 3:
            noise = np.random.default_rng(9).integers(0, 256, (h, w, 4), np.uint8)
            noise[..., 3] = 255
            screen.tell("put", SimpleNamespace(x=0, y=0, pixels=noise))
        assert (screen.tiles.size > size) == (k == 3)
        screen.tell("ring", RINGS[k % 2])
        screen.presenter.present(screen.canvas, screen.tiles)
        expected = blend(colors_of(pictures[max(k - 1, 0)]), screen.plane)
        assert np.abs(screen.read() - bytes_of(expected)).max() <= 1.0


@pytest.mark.parametrize("kind", [1, 2, "three numbers"])
def test_a_picture_of_the_window_shows_what_it_does(screen, kind):
    """All but the ring, or nothing of the interface at all. Both kinds of interface give the same."""
    w, h = screen.width, screen.height
    picture = numbers(w, h, 3) if kind == "three numbers" else colors(w // kind, h // kind, contrast=256 if kind == 1 else 64)
    glass = colors(*W.glass_size(w, h), seed=2)
    for k, (name, place) in enumerate(PLACES.items()):
        screen.tell("show", name, drawing(*place, seed=k + 1))
        screen.tell("place", name, 0.3 + 0.2 * k)
    screen.tell("place", "cards", 0.9)
    screen.tell("dim", 0.2)
    shown = blend(colors_of(picture), screen.plane, glass)
    screen.tell("ring", RINGS[0])
    for interface in screen.tiles, screen.plane:
        assert torch.equal(screenshot.screen(picture, glass, interface, True, (w, h)), shown)
        assert screen.apart(picture, glass) <= 1.0, "the ring is still there"
        alone = screenshot.screen(picture, glass, interface, False, (w, h))
        assert torch.equal(alone, blend(colors_of(picture), UiPlane(w, h, DEVICE)))


def test_without_an_interface(screen):
    picture = colors(screen.width, screen.height)
    screen.presenter.submit(picture)
    screen.presenter.present(screen.canvas)
    assert np.array_equal(screen.read().round(), bytes_of(picture))
    # An image that is not ours is drawn as Taichi's own shader draws it
    draw_host_image(screen.canvas, picture.cpu().numpy().view(np.uint32))
    assert np.array_equal(screen.read().round(), bytes_of(picture))


def test_a_card_is_glass_only_where_it_is_opaque(screen):
    """Under its shadow and its edge the picture stays sharp."""
    w, h = screen.width, screen.height
    pixels = np.zeros((h, w, 4), np.uint8)
    pixels[:, :100, 3], pixels[:, 100:, 3] = 210, 200               # window_shader.FROSTED is 204 of 255
    screen.tell("put", SimpleNamespace(x=0, y=0, pixels=pixels))
    red, green = (torch.full(size, ALPHA + color, device=DEVICE, dtype=torch.int32)
                  for size, color in (((w, h), 0xFF), (W.glass_size(w, h), 0xFF00)))
    assert screen.apart(red, green) <= 1.0
    frame = screen.frame
    assert frame[:100, :, 1].min() > 40.0 and not frame[:100, :, 0].any()
    assert frame[100:, :, 0].min() > 50.0 and not frame[100:, :, 1].any()


def test_join():
    w, h = 30, 160
    picture, glass = numbers(w, h), colors(2, 6)
    joined = join(picture, glass)
    texels = joined.texels.cpu().numpy().reshape(-1).view(np.uint32)
    assert (joined.rows, joined.numbers, joined.height) == (w, 2, h)
    assert np.array_equal(texels[:w * h // 2].view(np.uint16).reshape(w, h), picture.index.cpu().numpy())
    table = texels[w * h // 2:][:MAX_COLORS + 1].view(np.int32)
    assert np.array_equal(table, torch.cat((picture.colors, picture.marks)).cpu().numpy())
    assert np.array_equal(texels[joined.glass_at:][:12].view(np.int32), glass.view(-1).cpu().numpy())
    plain = join(colors(w, h))
    assert plain.texels.shape == (w, h) and (plain.numbers, plain.glass_at) == (0, 0)
    with pytest.raises(ValueError):
        join(colors(40, 20))            # the header would not fit


@pytest.mark.parametrize("h", [240, 241, 242])
def test_join_three_numbers(h):
    w, picture, glass = 30, numbers(30, h, 3), colors(2, 6)
    joined = join(picture._replace(index=torch.stack((picture.index, picture.index), 2)[..., 0]), glass)    # not contiguous
    texels = joined.texels.cpu().numpy()
    half = -(-h // 3)
    assert (joined.rows, joined.numbers, joined.height, texels.shape[1]) == (w, 3, h, half)
    short = np.stack([texels[:w] >> 10 * k & 1023 for k in range(3)], 2).reshape(w, -1)
    table = texels[w:].reshape(-1)[:SHORT_COLORS]
    assert table[SHORT_MARK] == int(picture.marks[0]) and not short[:, h:].any()
    assert np.array_equal(table[short[:, :h]], colors_of(picture).cpu().numpy())
    assert np.array_equal(texels.reshape(-1)[joined.glass_at:][:12], glass.view(-1).cpu().numpy())


@pytest.mark.parametrize("one_screen", [(640, 360), pytest.param((3840, 2160), marks=pytest.mark.machine)], indirect=True)
def test_the_particles_look_the_same_in_each_kind_of_picture(one_screen):
    """Three numbers in a texel or two: not one pixel may differ. The colours themselves go through a sampler, which rounds."""
    screen = one_screen.fresh()
    size = screen.width, screen.height
    crowds = 40.0 * torch.linspace(0.0, 1.0, size[0], device=DEVICE)[:, None].pow(4).expand(size)
    counts = torch.poisson(crowds, generator=torch.Generator(DEVICE).manual_seed(4)).int()
    palettes, view = Palettes(DEVICE), dataclasses.replace(ViewState(), exposure=0.5, contrast=1.3)
    large = size[0] > 1000                  # it takes GGUI most of a second to give such a picture back: only what matters
    for number, point in ((0, 1.0), (1, 1.0), (0, 0.0))[:1 if large else 3]:        # tables of densities, and one of counts
        picture = DensityPicture().draw(Picture(counts.clone(), 1.0, point=point), palettes.get(number), view)
        assert picture.compact is not None and (len(picture.colors) > SHORT_COLORS) == (point > 0.0)
        three = picture._replace(index=picture.index.clone(), marks=picture.colors.new_tensor([EDGE]))
        two = three._replace(index=picture.index.clone(), compact=None)
        for each in three, two:
            each.index[:2], each.index[:, -2:] = each.mark, each.mark
        frames = []
        for kind in (three, two) if large else (three, two, colors_of(three)):
            screen.presenter.submit(kind, ui=screen.tiles)
            screen.presenter.present(screen.canvas, screen.tiles)
            frames.append(screen.read())
        assert len(np.unique(frames[-1][::7, ::7].reshape(-1, 3), axis=0)) > 30
        assert np.array_equal(frames[0], frames[1]) and np.abs(frames[1] - frames[-1]).max() <= 1.0
