"""The picture and the user interface in one frame: what the shader of the window makes of them, against torch."""
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from particle_mesh.render import window_shader as W
from particle_mesh.render.colormap import ALPHA, MAX_COLORS, Indexed
from particle_mesh.render.compose import UiPlane, blend
from particle_mesh.render.frame_presenter import FramePresenter
from particle_mesh.render.ggui_present import draw_host_image
from particle_mesh.render.ggui_window import Window, join
from particle_mesh.render.ui_tiles import Ring, UiTiles
from support import DEVICE

SIZES = (640, 360), (633, 355)
RINGS = Ring((300.5, 120.0), 60.0, (122, 184, 255)), Ring((3.0, 350.0), 25.3, (255, 107, 107))
OUTLINES = Ring((311.3, 140.5), 170.2, (122, 184, 255), 90.7), Ring((630.0, 4.0), 40.0, (255, 107, 107), 0.1)
# x, y, across, down in pixels. Most lie between the tiles, and the last one ends at the corner of the smaller screen
PLACES = {"toasts": (203, 61, 130, 90), "menu": (240, 80, 160, 120), "tooltip": (3, 0, 64, 24), "overlay": (473, 195, 160, 160)}
GONE = SimpleNamespace(x=0, y=0, pixels=np.zeros((0, 0, 4), np.uint8))


def colors(w, h, seed=0, contrast=256):
    """Random packed colours, at most so many levels apart."""
    generator = torch.Generator().manual_seed(seed)
    r, g, b = torch.randint(128 - contrast // 2, 128 + contrast // 2, (3, w, h), generator=generator, dtype=torch.int32)
    return (r + (g << 8) + (b << 16) + ALPHA).to(DEVICE)


def numbers(w, h):
    index = torch.randint(0, MAX_COLORS + 1, (w, h), generator=torch.Generator().manual_seed(1), dtype=torch.int32)
    return Indexed(index.to(DEVICE), colors(1, MAX_COLORS)[0], colors(1, 1, seed=5)[0])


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
@pytest.mark.parametrize("kind", ["numbers", 1, 2, 4])
def test_the_window_shows_what_torch_makes(screen, kind, frosted):
    """Every kind of picture under the brush, the cards, the dimmed screen and all layers."""
    w, h = screen.width, screen.height
    if kind == "numbers" and h % 2:
        pytest.skip("two numbers share a texel, so such a screen gets colours")
    # The sampler mixes in steps of 1 / 256: the colours of larger cells must not be too far apart
    picture = numbers(w, h) if kind == "numbers" else colors(w // kind, h // kind, contrast=256 if kind == 1 else 64)
    glass = colors(*W.glass_size(w, h), seed=2) if frosted else None
    assert screen.apart(picture, glass) <= 1.0
    for ring in RINGS + OUTLINES:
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


def test_the_interface_is_always_the_newest(screen):
    """Of overlapped frames the picture is the one before. Only what has changed goes to the window, also when the atlas
    grows and when the kind of the picture changes."""
    w, h = screen.width, screen.height
    screen.fresh(overlap=True)
    pictures = [colors(w, h, seed=k) for k in range(6)]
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
    w, h = 30, 90
    picture, glass = numbers(w, h), colors(2, 6)
    joined = join(picture, glass)
    texels = joined.texels.cpu().numpy().reshape(-1).view(np.uint32)
    assert (joined.rows, joined.numbers) == (w, True)
    assert np.array_equal(texels[:w * h // 2].view(np.uint16).reshape(w, h), picture.index.cpu().numpy())
    table = texels[w * h // 2:][:MAX_COLORS + 1].view(np.int32)
    assert np.array_equal(table, torch.cat((picture.colors, picture.marks)).cpu().numpy())
    assert np.array_equal(texels[joined.glass_at:][:12].view(np.int32), glass.view(-1).cpu().numpy())
    plain = join(colors(w, h))
    assert plain.texels.shape == (w, h) and (plain.numbers, plain.glass_at) == (False, 0)
    with pytest.raises(ValueError):
        join(colors(40, 20))            # the header would not fit
