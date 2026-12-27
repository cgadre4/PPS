"""The cell size of the picture at run time: larger render cells show the same scene in the same place, as bright as before."""
import dataclasses
import math

import numpy as np
import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.geometry import RENDER_MULTIPLIERS, ViewSpec
from particle_mesh.render import mesh_renderer as MR
from particle_mesh.render.arrows import VERTICES_PER_ARROW, ForceArrows
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.ui.image_loader import load_image_particles
from particle_mesh.view_state import ViewState
from support import DEVICE, TEST_SETTINGS, VIEW, WORLD_H, WORLD_W
from test_presenter import RecordingCanvas

EACH = pytest.mark.parametrize("multiplier", RENDER_MULTIPLIERS)


@pytest.fixture
def ramp():
    """A palette whose red is the place on the colour scale, 0 to 255, so that a pixel tells its colour index. Its green
    marks everything that is not empty."""
    return torch.tensor([[i * 255.0 / 8.0, 255.0, 0.0] for i in range(9)], device=DEVICE)


def _camera(zoom=1.0):
    camera = SimulationCamera(VIEW.screen_w, VIEW.screen_h, WORLD_W, WORLD_H)
    camera.zoom_around_mouse(VIEW.screen_w / 2, VIEW.screen_h / 2, zoom)
    return camera


def _renderer(multiplier, overlap=False, **settings):
    renderer = MR.MeshRenderer(K.make_backend(DEVICE), dataclasses.replace(TEST_SETTINGS, **settings), overlap=overlap)
    renderer.set_render_multiplier(multiplier)
    return renderer


def _image(renderer, positions, camera, palette):
    """(red, green) of the density picture of these positions, per render cell."""
    counts = renderer.kernels.splat_view(positions, len(positions), renderer.window(camera))
    image = renderer._density_image(counts, camera, palette)
    return (image & 0xFF).cpu(), (image >> 8 & 0xFF).cpu()


def _at_pixels(camera, pixels):
    """World positions of (n, 2) screen pixels."""
    return torch.stack(camera.screen_to_world(*pixels.to(DEVICE).unbind(1)), dim=1)


# ---------------------------------------------------------------------- the picture

@pytest.mark.parametrize("float_path", [False, True])
def test_a_patch_keeps_its_brightness(ramp, float_path):
    """16 particles per screen pixel, whether counts are coloured through the table or one by one."""
    camera = _camera(1.5)
    generator = torch.Generator().manual_seed(1)
    size = 256
    positions = _at_pixels(camera, 1000.0 + torch.rand((16 * size * size, 2), generator=generator) * size)
    means = []
    for multiplier in RENDER_MULTIPLIERS:
        # A curve that ends at 10^7.5 particles per pixel needs too long a table
        renderer = _renderer(multiplier, max_log_density=7.5 if float_path else 3.0)
        patch = slice(1000 // multiplier, (1000 + size) // multiplier)
        red, green = _image(renderer, positions, camera, ramp)
        assert (renderer._count_lut is None) == float_path
        assert int((green > 0).sum()) == (size // multiplier) ** 2 == int((green[patch, patch] > 0).sum())
        means.append(float(red[patch, patch].float().mean()))
    assert means == pytest.approx([means[0]] * 3, rel=0.10)
    assert means[0] == pytest.approx(math.log10(16.0) / (7.5 if float_path else 3.0) * 255.0, rel=0.05)


@pytest.mark.parametrize("zoom", [1.0, 40.0])
@EACH
def test_a_lone_particle_stays_visible(ramp, multiplier, zoom):
    camera = _camera(zoom)
    position = _at_pixels(camera, torch.tensor([[1234.5, 777.5]]))
    finest = _image(_renderer(1), position, camera, ramp)[0].max()
    red, green = _image(_renderer(multiplier), position, camera, ramp)
    assert (green > 0).nonzero().tolist() == [[1234 // multiplier, 777 // multiplier]]
    assert red.max() >= finest > 0


@EACH
def test_the_colour_stands_for_particles_per_pixel(ramp, multiplier):
    """From one per pixel on, on the plain log10 curve, which is all there is at multiplier 1. More are never darker."""
    renderer = _renderer(multiplier)
    lut = renderer._counts_lut(ramp, 0.0, 3.0, 1.0 / multiplier ** 2, 1.0).cpu() & 0xFF
    assert (lut[1:].diff() >= 0).all() and int(lut[-1]) == 255
    counts = torch.arange(1.0, len(lut)) / multiplier ** 2
    plain = (torch.log10(counts + 0.1) / 3.0).clamp(0.0, 1.0) * 255.0
    # The index is rounded (0.5) and the ramp's red cut to a whole number (1)
    assert (lut[1:] - plain).abs()[multiplier ** 2 - 1:].max() <= 1.5


@EACH
def test_things_are_drawn_where_the_cursor_put_them(make_engine, headless_canvas, ramp, multiplier):
    """The brush ring is drawn at the cursor in screen pixels, and what it paints lies at the world position under it.
    The picture has to show it there, stretched to the window by GGUI."""
    window, canvas = headless_canvas
    canvas.set_background_color((0.0, 0.0, 0.0))
    eng = make_engine(0)
    camera, pixel = _camera(3.0), (1810, 605)
    renderer = _renderer(multiplier)
    eng.pos[:50] = torch.tensor(camera.screen_to_world(pixel[0] + 0.5, pixel[1] + 0.5))
    eng.num_active = 50
    renderer.render_pm(canvas, eng, camera, ramp, ViewState())
    lit = np.argwhere(window.get_image_buffer_as_numpy()[..., 1] > 0.5)
    assert len(lit) >= multiplier ** 2 / 2                  # GGUI blends neighbouring cells, which rounds the corners
    cell = np.array(pixel) // multiplier * multiplier       # its lower left pixel
    assert (lit >= cell - 1).all() and (lit <= cell + multiplier).all()


# ---------------------------------------------------------------------- arrows, images

def test_the_arrows_stay_as_they_are_on_the_screen(make_engine, ramp):
    eng = make_engine(0)
    eng.load_particles_from_array(np.array([[WORLD_W / 2, WORLD_H / 2]], dtype=np.float32))
    eng.step(1e-6)
    camera, pixels = _camera(), torch.tensor([VIEW.screen_w, VIEW.screen_h], dtype=torch.float32)
    drawn = []
    for multiplier in RENDER_MULTIPLIERS:
        renderer = _renderer(multiplier)
        v = renderer._arrows.vertices(eng, renderer.window(camera), ramp, -4.0, -2.0)
        drawn.append(v.view(-1, VERTICES_PER_ARROW, 12)[..., :2].cpu() * pixels)
    step = TEST_SETTINGS.pixels_per_arrow
    nx, ny = VIEW.screen_w // step, VIEW.screen_h // step
    for v in drawn:
        feet = v[:, 0].view(nx, ny, 2)
        assert torch.allclose(feet.diff(dim=0), torch.tensor([float(step), 0.0]), atol=1e-2)
        assert torch.allclose(feet.diff(dim=1), torch.tensor([0.0, float(step)]), atol=1e-2)
        # Sampled at the middle of a cell, so up to 1.5 pixels apart, which matters close to the particle
        near = (feet.view(-1, 2) - pixels / 2).norm(dim=1) < 100.0
        assert torch.allclose(v[~near], drawn[0][~near], atol=1.0)
    assert float((drawn[0][:, 1] - drawn[0][:, 0]).norm(dim=1).max()) > step / 2


def test_a_wide_cell_still_has_an_arrow():
    assert ForceArrows(ViewSpec(8, 8, 4), dataclasses.replace(TEST_SETTINGS, pixels_per_arrow=1)).spacing == 1


def test_images_do_not_depend_on_the_render_cells(tmp_path):
    """The loader works in screen pixels: spawn_density particles in each under a white image, wherever that is."""
    from PIL import Image
    path = tmp_path / "white.png"
    Image.new("RGB", (40, 20), (255, 255, 255)).save(path)
    camera = _camera(4.0)
    coords = load_image_particles(str(path), camera.cam_x, camera.cam_y, camera.zoom, 0.5, 400, 300, WORLD_W, WORLD_H)
    assert len(coords) == pytest.approx(400 * 200 * 0.5, rel=0.02)              # as wide as the window, half as high
    x, y = (coords[:, 0] - camera.cam_x) * camera.zoom, (coords[:, 1] - camera.cam_y) * camera.zoom
    assert x.min() == pytest.approx(0, abs=1) and x.max() == pytest.approx(400, abs=1)
    assert y.min() == pytest.approx(50, abs=1) and y.max() == pytest.approx(250, abs=1)


# ---------------------------------------------------------------------- switching

def test_a_switch_shows_no_old_picture(make_engine, monkeypatch, ramp):
    """Overlapped frames appear one frame late. The one that is waiting when the size changes never does."""
    canvas = RecordingCanvas(monkeypatch)
    eng = make_engine(5000)
    view = ViewState(show_field=True)
    camera, renderer = _camera(), _renderer(1, overlap=True)
    latest = []

    def draw():
        counts = eng.step(1e-2, renderer.window(camera))
        separate = eng.kernels.splat_view(eng.pos, eng.num_active, renderer.window(camera))
        latest.append(renderer._density_image(separate, camera, ramp).cpu().numpy().view(np.uint32))
        renderer.render_pm(canvas, eng, camera, ramp, view, counts)
        return canvas.images[-1]
    draw()
    assert np.array_equal(draw(), latest[0])
    for multiplier in (2, 4, 1, 2):
        renderer.set_render_multiplier(multiplier)
        assert renderer.render_multiplier == multiplier
        assert np.array_equal(draw(), latest[-1])           # the first one shows itself
        assert canvas.images[-1].shape == (VIEW.screen_w // multiplier, VIEW.screen_h // multiplier)
        assert np.array_equal(draw(), latest[-2])           # and then one frame late again
    assert len(canvas.lines) == len(canvas.images)


def test_the_current_multiplier_changes_nothing():
    renderer = _renderer(2)
    presenter = renderer._presenter
    renderer.set_render_multiplier(2)
    assert renderer._presenter is presenter
    for wrong in (0, 3, 8, None):
        with pytest.raises(ValueError):
            renderer.set_render_multiplier(wrong)
    assert renderer._presenter is presenter and renderer.render_multiplier == 2


@pytest.mark.skipif(DEVICE.type != "cuda", reason="torch counts pinned memory for CUDA only")
def test_twenty_switches_leave_no_memory_behind(make_engine, headless_canvas, ramp):
    _, canvas = headless_canvas
    eng = make_engine(5000)
    view = ViewState(show_field=True)
    camera, renderer = _camera(), _renderer(1, overlap=True)

    def round_trip():
        for multiplier in (2, 4, 1):
            renderer.set_render_multiplier(multiplier)
            for view.show_potential in (False, True):
                for _ in range(2):
                    renderer.render_pm(canvas, eng, camera, ramp, view, eng.step(1e-3, renderer.window(camera)))
        torch.cuda.synchronize()
        # The pinned memory that torch has, in use or kept for later
        return torch.cuda.memory_allocated(), torch.cuda.host_memory_stats()["allocated_bytes.current"]
    round_trip()
    first = round_trip()
    for _ in range(6):
        last = round_trip()
    assert first[1] > 0
    assert all(b - a <= 2 ** 20 for a, b in zip(first, last, strict=True)), (first, last)
