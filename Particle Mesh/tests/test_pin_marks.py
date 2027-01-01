"""The marks of the pinned masses (render/pins.py): where their lines are, and that none reaches under a card."""
import dataclasses

import numpy as np
import pytest
import torch

from particle_mesh.geometry import ViewSpec
from particle_mesh.physics.pins import Pin
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.pins import CORNERS, PinMarks, mark_radius
from particle_mesh.view_state import ViewState, ViewWindow
from support import DEVICE, TEST_SETTINGS, make_session

W, H = 1920, 1080
WINDOW = ViewWindow(1000.0, 500.0, 2.0, W, H)       # so that a world unit is two pixels
MIDDLE = Pin(1000.0 + W / 4, 500.0 + H / 4, 100.0)


def lines(pins, covered=(), view=None, window=WINDOW):
    """(lines, 2 ends, x and y) in screen pixels, y up."""
    found = PinMarks(view or ViewSpec(W, H)).vertices(pins, window, covered, DEVICE)
    if found is None:
        return np.zeros((0, 2, 2))
    assert not found[:, 2:].any()
    return (found[:, :2].cpu().numpy() * (W, H)).reshape(-1, 2, 2)


def test_a_mark_is_a_ring_with_a_cross_around_the_pin():
    found = lines([MIDDLE]) - (W / 2, H / 2)
    reach = np.linalg.norm(found, axis=2)
    assert len(found) == CORNERS + 2 and reach[:CORNERS] == pytest.approx(mark_radius(H), rel=1e-3)
    assert reach[CORNERS:].max() < 0.6 * mark_radius(H)
    assert len(lines([MIDDLE._replace(mass=-100.0)])) == CORNERS + 1
    # As large with larger render cells, whose window counts in them
    coarse = lines([MIDDLE], view=dataclasses.replace(ViewSpec(W, H), cell=2), window=WINDOW._replace(scale=1.0))
    assert coarse == pytest.approx(lines([MIDDLE]), abs=1e-3)


def test_none_reaches_under_a_card_or_is_made_for_nothing():
    # A card (y down) over the right half of the mark
    card = W / 2 + 2.0, H / 2 - 100.0, 300.0, 200.0
    found = lines([MIDDLE], [card])
    assert 0 < len(found) < CORNERS and found[..., 0].max() < W / 2 + 2.0
    assert len(lines([MIDDLE], [(0.0, 0.0, W, H)])) == 0
    assert len(lines([Pin(0.0, 0.0, 1.0)])) == 0 and len(lines([])) == 0


def test_they_are_made_anew_only_if_something_moved():
    marks = PinMarks(ViewSpec(W, H))
    first = marks.vertices((MIDDLE,), WINDOW, [[0, 0, 10, 10]], DEVICE)
    assert marks.vertices((MIDDLE,), WINDOW, [(0, 0, 10, 10)], DEVICE) is first
    assert marks.vertices((MIDDLE,), WINDOW._replace(cam_x=0.0), [(0, 0, 10, 10)], DEVICE) is not first


def test_a_picture_without_the_panels_has_those_that_are_under_them(make_engine):
    engine = make_engine(2000)
    camera, view = make_session(engine).camera, ViewState.from_settings(TEST_SETTINGS)
    renderer, shots, shown = MeshRenderer(engine.kernels, TEST_SETTINGS), [], []
    renderer._submit = lambda image, lines, *_: shown.append(lines)
    renderer._presenter.present = lambda *_: None
    engine.pins.items = (Pin(engine.universe_w / 2, engine.universe_h / 2, 100.0),)
    renderer.set_covered([(0, 0, TEST_SETTINGS.width, TEST_SETTINGS.height)])
    for panels in False, True:
        renderer.take_shot(panels, shots.append)
    for _ in range(2):
        renderer.render_particles(None, engine, camera, torch.zeros((256, 3), device=DEVICE), view)
    (alone, with_panels), size = shots, (TEST_SETTINGS.width, TEST_SETTINGS.height)
    assert shown == [None, None] and with_panels.lines is None and len(alone.lines) == 2 * (CORNERS + 2)
    assert alone.picture.shape == size == with_panels.picture.shape and alone.strokes


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_the_picture_has_them_with_and_without_arrows_and_particles(make_engine, solver):
    engine = make_engine(2000, solver)
    camera, view = make_session(engine).camera, ViewState.from_settings(TEST_SETTINGS)
    renderer = MeshRenderer(engine.kernels, TEST_SETTINGS)
    handed = []
    renderer._show = lambda canvas, image, lines, *rest: handed.append(lines())

    def draw():
        if engine.num_active:
            renderer.render_particles(None, engine, camera, torch.zeros((256, 3), device=DEVICE), view)
        else:
            renderer.render_empty(None, engine, camera)
        return 0 if handed[-1] is None else len(handed[-1])
    engine.step(1e-3)
    assert draw() == 0
    engine.pins.items = (Pin(engine.universe_w / 2, engine.universe_h / 2, 100.0),)
    marks = draw()
    assert marks == 2 * (CORNERS + 2)
    if solver == "pm":
        view.show_field = True
        arrows = draw() - marks
        assert arrows > 0
        engine.pins.clear()
        assert draw() == arrows
        engine.pins.items = (Pin(engine.universe_w / 2, engine.universe_h / 2, 100.0),)
    items = engine.pins.items
    engine.clear()
    engine.pins.items = items
    assert engine.num_active == 0 and draw() == marks
