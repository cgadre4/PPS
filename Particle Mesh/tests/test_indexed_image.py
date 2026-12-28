"""Pictures of numbers: what the window makes of them, against the same pictures in colour."""
import dataclasses
import hashlib
import math

import numpy as np
import pytest
import torch

from particle_mesh.app import takes_indexed
from particle_mesh.render import ggui_window
from particle_mesh.render import mesh_renderer as MR
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.color_modes import MODES, shades
from particle_mesh.render.colormap import ALPHA, MAX_COLORS, Indexed
from particle_mesh.render.ggui_present import draw_host_image
from particle_mesh.render.ggui_window import color_rows, join, numbers
from particle_mesh.render.overlays import BrushOverlay, RingPainter
from particle_mesh.render.palettes import Palettes
from particle_mesh.view_state import ViewState
from support import DEVICE, TEST_SETTINGS, VIEW, WORLD_H, WORLD_W

RAMPS = Palettes(DEVICE)


def colors_of(picture):
    """The packed colours of a picture that is numbers or not, on the host."""
    if not isinstance(picture, Indexed):
        return picture.cpu().numpy()
    colors = np.zeros(1 << 16, dtype=np.int32)
    colors[:len(picture.colors)] = picture.colors.cpu().numpy()
    if picture.marks is not None:
        colors[MAX_COLORS:MAX_COLORS + len(picture.marks)] = picture.marks.cpu().numpy()
    return colors[picture.index.cpu().numpy()]


def random_picture(w, h, count, seed=0):
    generator = torch.Generator().manual_seed(seed)
    colors = torch.randint(0, 1 << 24, (count,), generator=generator) + ALPHA
    marks = torch.randint(0, 1 << 24, (900,), generator=generator) + ALPHA
    index = torch.randint(0, count + 900, (w, h), generator=generator)
    index = torch.where(index < count, index, index - count + MAX_COLORS)
    return Indexed(index.int().to(DEVICE), colors.int().to(DEVICE), marks.int().to(DEVICE))


def shown(window):
    return (window.get_image_buffer_as_numpy() * 255.0).round().astype(np.uint8)[..., :3]


@pytest.mark.parametrize("count", [3, 5000, MAX_COLORS])
def test_the_window_looks_the_colors_up(headless_canvas, count):
    """Every number in every column and row, those of the marks as well."""
    window, canvas = headless_canvas
    if not window.takes_indexed:
        pytest.skip("another version of Taichi")
    picture = random_picture(VIEW.width, VIEW.height, count)
    draw_host_image(canvas, join(picture).cpu().numpy().view(np.uint32))
    assert np.array_equal(shown(window), colors_of(picture).view(np.uint8).reshape(VIEW.width, VIEW.height, 4)[..., :3])


@pytest.mark.parametrize("cell", [1, 4])
def test_the_window_still_shows_colors(headless_canvas, cell):
    """Also in larger cells, between which GGUI makes a gradient, and right after a picture of numbers."""
    window, canvas = headless_canvas
    draw_host_image(canvas, join(random_picture(VIEW.width, VIEW.height, 100)).cpu().numpy().view(np.uint32))
    shown(window)
    w, h = VIEW.width // cell, VIEW.height // cell
    image = colors_of(random_picture(w, h, 100, seed=1))
    draw_host_image(canvas, image.view(np.uint32))
    rgb = image.view(np.uint8).reshape(w, h, 4)[..., :3].astype(np.float64)
    for axis, cells in enumerate((w, h)):
        at = np.clip((np.arange(cells * cell) + 0.5) / cell - 0.5, 0.0, cells - 1.0)
        low = np.minimum(at.astype(int), cells - 2) if cells > 1 else np.zeros(len(at), int)
        part = (at - low).reshape(-1, *[1] * (2 - axis))
        rgb = np.take(rgb, low, axis) * (1.0 - part) + np.take(rgb, low + 1, axis) * part
    # A sampler mixes in steps of 1 / 256
    assert np.abs(shown(window) - rgb).max() <= (0.5 if cell == 1 else 2.5)


def test_join():
    for w, h, count in ((40, 30, 500), (13, 2, MAX_COLORS), (30, 2048, 7)):
        picture = random_picture(w, h, count)
        image = join(picture)
        assert image.shape == (w + color_rows(h // 2), h // 2) and image.is_contiguous()
        host = image.cpu().numpy().view(np.uint32)
        assert np.array_equal(numbers(host, h), picture.index.cpu().numpy())
        assert host[-1, -1] == 0 and np.array_equal(host[w:].reshape(-1)[:count], picture.colors.cpu().numpy().view(np.uint32))


def test_another_shader_of_taichi_is_left_alone(monkeypatch):
    monkeypatch.setattr(ggui_window, "KNOWN", hashlib.sha256(b"another").hexdigest())
    assert ggui_window._package.__wrapped__() is None


def test_what_the_setting_does(monkeypatch):
    class Mine:
        takes_indexed = True
    for choice, on_cuda, elsewhere in (("auto", True, False), (True, True, True), (False, False, False)):
        for device, expected in (("cuda", on_cuda), ("xpu", elsewhere)):
            monkeypatch.setattr("particle_mesh.app.get_torch_device", lambda device=device: torch.device(device))
            assert takes_indexed(choice, Mine()) is expected
            assert takes_indexed(choice, object()) is False


# ---------------------------------------------------------------------- the renderer

@pytest.fixture
def pictures(make_engine):
    """pictures(view, zoom, **settings): the same frame of a renderer as it is given to a window that takes numbers, and to
    one that does not."""
    def make(view, zoom=1.0, multiplier=1, potential="gravity", **settings):
        eng = make_engine(20000)
        eng.set_potential(potential)
        eng.step(1e-3)
        camera = SimulationCamera(VIEW.screen_w, VIEW.screen_h, WORLD_W, WORLD_H)
        camera.zoom_around_mouse(VIEW.screen_w / 2, VIEW.screen_h / 2, zoom)
        renderer = MR.MeshRenderer(eng.kernels, dataclasses.replace(TEST_SETTINGS, **settings), indexed=True)
        renderer.set_render_multiplier(multiplier)
        # Computed once: the sums of the particles' speeds differ in their last bit from one time to the next
        if view.show_potential:
            once = renderer._potential_image(eng, camera, RAMPS.get(0), view)
        else:
            once = renderer._density_image(None, eng, camera, RAMPS.get(0), view)
        renderer._potential_image = renderer._density_image = lambda *_: once._replace(index=once.index.clone())
        indexed = renderer._image(eng, camera, RAMPS.get(0), view)
        renderer._numbers = False
        return indexed, renderer._image(eng, camera, RAMPS.get(0), view)
    return make


@pytest.mark.parametrize("zoom", [0.3, 1.0])
@pytest.mark.parametrize("key", [*MODES, "potential"])
def test_numbers_and_colors_are_the_same_picture(pictures, key, zoom):
    potential = "coulomb" if key == "charge" else "gravity"
    view = ViewState(show_potential=True) if key == "potential" else ViewState(color_by=key)
    for point_size in (0, 2):
        index, plain = pictures(view, zoom, potential=potential, point_size=point_size)
        # The directions have more colours than there are numbers
        assert isinstance(index, Indexed) == (key != "direction") and not isinstance(plain, Indexed)
        assert np.array_equal(colors_of(index), colors_of(plain))


def test_coarse_cells_are_never_numbers(pictures):
    assert not any(isinstance(picture, Indexed) for picture in pictures(ViewState(), multiplier=2))


def test_all_shades_fit():
    for mode in MODES.values():
        if mode.hues is not None and mode.key != "direction":
            assert len(shades(mode, RAMPS.get(0))) == MAX_COLORS


# ---------------------------------------------------------------------- the ring

@pytest.mark.parametrize("centre, radius", [((0.5, 0.5), 40.0), ((0.31, 0.77), 7.3), ((0.02, 0.98), 60.0), ((0.5, 0.5), 0.0),
                                            ((0.25, 0.5), 500.0), ((1.5, 0.5), 20.0), ((0.4, 0.4), 1.0)])
def test_the_painted_ring(centre, radius):
    w, h = 300, 200
    for dtype in (np.uint16, np.uint32):
        image = np.zeros((w, h), dtype=dtype)
        undo = RingPainter().paint(image, centre, radius, 7)
        x, y = np.meshgrid(np.arange(w) + 0.5 - centre[0] * w, np.arange(h) + 0.5 - centre[1] * h, indexing="ij")
        off = np.abs(np.hypot(x, y) - radius)
        width = max(1.0, BrushOverlay.RING_WIDTH * h)
        assert (image[off < width / 2 - 1e-6] == 7).all() and not image[off > width / 2 + 1e-6].any()
        undo()
        assert not image.any()


@pytest.mark.parametrize("indexed", [True, False])
@pytest.mark.parametrize("erasing", [True, False])
def test_the_ring_is_in_the_newest_place(make_engine, monkeypatch, indexed, erasing):
    """The picture is one frame old, the ring is not. And no trace of it is left in the next one."""
    images = []
    monkeypatch.setattr("particle_mesh.render.ggui_present.draw_host_image", lambda canvas, image: images.append(image.copy()))
    eng = make_engine(0)
    eng.add_disk(100.0, 100.0, 5.0, count=10)
    renderer = MR.MeshRenderer(eng.kernels, TEST_SETTINGS, overlap=True, indexed=indexed)
    camera = SimulationCamera(VIEW.screen_w, VIEW.screen_h, WORLD_W, WORLD_H)
    assert renderer.paints_ring
    for x in (0.3, 0.4, 0.5, 0.6):
        renderer.render_particles(None, eng, camera, RAMPS.get(0), ViewState(), ring=MR.Ring((x, 0.5), 50.0, erasing))
    for x, image in zip((0.3, 0.4, 0.5, 0.6), images, strict=True):
        pixels = numbers(image, VIEW.height) if indexed else image
        color = getattr(MR.MARK_NUMBERS if indexed else MR.MARK_COLORS, "erasing" if erasing else "ring") & 0xFFFFFFFF
        found = np.argwhere(pixels == color)
        assert len(found) == pytest.approx(2.0 * math.pi * 50.0 * max(1.0, 0.002 * VIEW.height), rel=0.05)
        assert found.mean(axis=0) + 0.5 == pytest.approx([x * VIEW.width, 0.5 * VIEW.height], abs=0.5)
