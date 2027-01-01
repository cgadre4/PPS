"""The camera by itself, and what depends on it alone: gliding, fitting, limits, the outline of the mesh."""
import math

import numpy as np
import pytest
import torch

from particle_mesh.physics.scene_table import SCENES, SceneChoice, load_scene
from particle_mesh.render.camera import CLOSEST_FIT, EASE_SECONDS, MARGIN, MAX_ZOOM, SimulationCamera
from particle_mesh.render.viewport import EDGE, draw_outline
from particle_mesh.view_state import ViewWindow
from support import add_all

W, H, WORLD = 1920, 1080, 8192.0


def camera():
    return SimulationCamera(W, H, WORLD, WORLD)


def place(cam):
    return cam.cam_x, cam.cam_y, cam.zoom


def test_a_glide_ends_exactly_on_its_goal():
    cam, there = camera(), camera()
    there.go_to(1234.5, 6543.2, 7.7, seconds=0.0)
    cam.go_to(1234.5, 6543.2, 7.7)
    assert cam.gliding and place(cam) != place(there)
    steps = 0
    while cam.gliding:
        cam.update(1 / 120)
        steps += 1
    assert place(cam) == place(there) and steps == math.ceil(EASE_SECONDS * 120)
    cam.update(1.0)
    assert place(cam) == place(there)


@pytest.mark.parametrize("factor", [1.2, 1 / 1.2, 300.0, 1 / 3])
def test_the_point_under_the_cursor_stays_on_the_way(factor):
    cam, before = camera(), camera()
    cam.zoom_around_mouse(300.0, 900.0, factor, seconds=0.1)
    zooms = [cam.zoom]
    while cam.gliding:
        cam.update(0.007)
        assert cam.screen_to_world(300.0, 900.0) == pytest.approx(before.screen_to_world(300.0, 900.0))
        zooms.append(cam.zoom)
    assert zooms == sorted(zooms, reverse=factor < 1) and cam.zoom == pytest.approx(factor)


def test_without_motion_it_is_there_at_once():
    cam = SimulationCamera(1000, 600, 8192.0, 8192.0)
    cam.glides = False
    cam.zoom_around_mouse(100.0, 100.0, 2.0, seconds=1.0)
    assert not cam.gliding and cam.zoom == 2.0
    cam.go_to(1000.0, 1000.0, 4.0)
    assert not cam.gliding and cam.zoom == 4.0


def test_wheel_notches_add_up_while_it_glides():
    cam = camera()
    for _ in range(5):
        cam.zoom_around_mouse(1500.0, 200.0, 1.2, seconds=EASE_SECONDS)
        cam.update(0.004)
    cam.update(1.0)
    assert cam.zoom == pytest.approx(1.2 ** 5)


def test_zooming_by_hand_acts_at_once_and_ends_a_glide():
    cam = camera()
    cam.zoom_around_mouse(0.0, 0.0, 100.0, seconds=0.1)
    cam.update(0.02)
    halfway = cam.zoom
    cam.zoom_around_mouse(0.0, 0.0, 1.5)
    now = place(cam)
    assert not cam.gliding and now[2] == halfway * 1.5
    cam.update(1.0)
    assert place(cam) == now


def test_a_pan_acts_at_once_and_moves_the_way_of_a_glide():
    """It ends where it would have, but for the pan at the zoom of its end."""
    cam, still = camera(), camera()
    for c in (cam, still):
        c.zoom_around_mouse(900.0, 500.0, 100.0, seconds=0.1)
        c.update(0.02)
    before = place(cam)
    cam.pan(10.0, -20.0)
    assert place(cam) == pytest.approx((before[0] - 10.0 / before[2], before[1] + 20.0 / before[2], before[2]))
    for c in (cam, still):
        c.update(0.03)
    assert place(cam) == pytest.approx((still.cam_x - 10.0 / still.zoom, still.cam_y + 20.0 / still.zoom, still.zoom))
    for c in (cam, still):
        c.update(1.0)
    assert not cam.gliding and cam.zoom == 100.0
    assert (cam.cam_x, cam.cam_y) == pytest.approx((still.cam_x - 0.1, still.cam_y + 0.2))


def test_the_middle_of_the_view_stays_on_the_world():
    cam = camera()
    for zoom in (1.0, cam.min_zoom, 50.0):
        for dx, dy in ((1e9, 1e9), (-1e9, -1e9)):
            cam.go_to(4000.0, 4000.0, zoom, 0.0)
            cam.pan(dx, dy)
            corner = 0.0 if dx > 0 else WORLD
            assert cam.screen_to_world(W / 2, H / 2) == pytest.approx((corner, corner), abs=1e-3)


def test_the_world_is_at_least_half_as_large_as_the_view():
    cam = camera()
    cam.go_to(0.0, 0.0, 1e-9, 0.0)
    assert WORLD * cam.zoom == pytest.approx(W / 2) and WORLD * cam.zoom < H
    cam.go_to(0.0, 0.0, 1e9, 0.0)
    assert cam.zoom == MAX_ZOOM
    wide = SimulationCamera(4000, 1000, WORLD, WORLD)
    assert WORLD * wide.min_zoom < 1000                 # all of it can be seen on a very wide screen, too


def test_fit_puts_the_scene_beside_the_panel():
    cam = camera()
    cam.free_area = (420.0, 0.0, W, H)
    cam.fit((1000.0, 2000.0, 1400.0, 3000.0), seconds=0.0)
    assert cam.zoom == pytest.approx(H / (1000.0 * (1 + 2 * MARGIN)))
    assert cam.screen_to_world((420 + W) / 2, H / 2) == pytest.approx((1200.0, 2500.0))
    cam.fit((50.0, 60.0, 50.0, 60.0), seconds=0.0)      # a single particle
    assert cam.zoom == pytest.approx(H / CLOSEST_FIT)
    cam.reset()
    assert cam.zoom == 1.0 and cam.screen_to_world(*cam.middle) == pytest.approx((WORLD / 2, WORLD / 2))


@pytest.mark.parametrize("scene", ["two_disks", "rectangle"])
@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (3840, 2160)])
def test_the_start_scene_lies_beside_the_panels(make_engine, scene, size):
    """The disks lay partly under the settings."""
    (width, height), area = size, (90.0, 80.0, size[0] - 390.0, size[1] - 70.0)
    engine = make_engine(5000, start_scene=scene, width=width, height=height, max_particles=5000)
    cam = SimulationCamera(width, height, 8192, 8192)
    cam.universe_w, cam.universe_h = engine.universe_w, engine.universe_h
    show = SCENES[scene].extent(width, height, math.sqrt(engine.universe_w * engine.universe_h))
    cam.reset(show=show)
    assert cam.zoom == 1.0                              # nothing lies over the window
    cam.free_area = area
    cam.reset(show=show)
    assert 0.6 < cam.zoom <= 1.0
    (x0, y0), (x1, y1) = cam.screen_to_world(*area[:2]), cam.screen_to_world(*area[2:])
    low, high = engine.pos[:5000].amin(dim=0).tolist(), engine.pos[:5000].amax(dim=0).tolist()
    assert x0 - 1.0 <= low[0] and y0 - 1.0 <= low[1] and high[0] <= x1 + 1.0 and high[1] <= y1 + 1.0
    # And no smaller than that needs
    tight = min((x1 - x0) / (high[0] - low[0]), (y1 - y0) / (high[1] - low[1]))
    assert cam.zoom == 1.0 or tight < 1.06


@pytest.mark.parametrize("scene", ["crystal", "melt", "rain"])
@pytest.mark.parametrize("size", [(1280, 720), (1920, 1080), (3840, 2160)])
def test_a_scene_as_large_in_every_window_is_shown_as_a_whole(make_engine, scene, size):
    """The crystal lay half under the cards of a small window."""
    engine = make_engine(0, width=size[0], height=size[1], max_particles=5000)
    load_scene(engine, SceneChoice(scene, 4000))
    cam = SimulationCamera(*size, engine.universe_w, engine.universe_h)
    cam.free_area = left, bottom, right, top = 90.0, 80.0, size[0] - 390.0, size[1] - 70.0
    cam.reset(show=SCENES[scene].extent(*size, math.sqrt(engine.universe_w * engine.universe_h)))
    (x0, y0), (x1, y1) = cam.screen_to_world(left, bottom), cam.screen_to_world(right, top)
    pos = engine.pos[:engine.num_active]
    low, high = pos.amin(dim=0).tolist(), pos.amax(dim=0).tolist()
    assert x0 <= low[0] and y0 <= low[1] and high[0] <= x1 and high[1] <= y1
    assert cam.zoom == 1.0 or min((x1 - x0) / (high[0] - low[0]), (y1 - y0) / (high[1] - low[1])) < 1.2


def test_the_extent_of_the_particles_leaves_out_the_outermost(make_engine, monkeypatch):
    eng = make_engine()
    rng = np.random.default_rng(1)
    inside = rng.uniform((300, 500), (700, 600), (20_000, 2))
    far = rng.uniform((1, 1), (2, 2), (60, 2))
    add_all(eng, np.concatenate((inside, far)))
    for sample in (200_000, 3000):
        monkeypatch.setattr("particle_mesh.physics.particles.EXTENT_SAMPLE", sample)
        assert eng.particles.extent().wait() == pytest.approx([304, 696, 501, 599], abs=4)
    eng.particles.park_disk(500.0, 550.0, 1000.0)       # parked ones are nowhere
    assert all(math.isinf(v) for v in eng.particles.extent().wait())


def test_the_outline_lies_around_the_mesh():
    image = torch.zeros((40, 30), dtype=torch.int32)
    draw_outline(image, ViewWindow(-10.0, -5.0, 1.0, 40, 30), (0.0, 0.0, 20.0, 100.0), width=2)       # its top is out of view
    expected = torch.zeros_like(image)
    expected[8:32, 3:30] = EDGE
    expected[10:30, 5:30] = 0
    assert torch.equal(image, expected)
    image.zero_()
    draw_outline(image, ViewWindow(5.0, 5.0, 1.0, 40, 30), (0.0, 0.0, 100.0, 100.0), width=2)
    assert not image.any()
    draw_outline(image, ViewWindow(0.0, 0.0, 1.0, 40, 30), (10.0, 5.0, 30.0, 25.0), width=1, color=7)        # a box in the middle
    expected = torch.zeros_like(image)
    expected[9:31, 4:26] = 7
    expected[10:30, 5:25] = 0
    assert torch.equal(image, expected)
