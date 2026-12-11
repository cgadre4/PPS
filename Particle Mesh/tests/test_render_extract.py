"""Render pieces extracted from main.py / MeshRenderer: N-body colouring, viewport re-exports, presenter, overlays."""
import pytest
import torch

from particle_mesh.render import mesh_renderer as MR
from particle_mesh.render import viewport as VP
from particle_mesh.render.circle_renderer import CircleRenderer
from particle_mesh.render.ggui_present import HostFramePresenter
from particle_mesh.render.overlays import BrushOverlay
from particle_mesh.render.themes import THEMES
from test_safety_net import reference_nbody_colors


@pytest.fixture(scope="module")
def circles():
    return CircleRenderer()


@pytest.mark.parametrize("potential", ["gravity", "coulomb"])
def test_nbody_colors_match_reference(make_engine, circles, potential):
    eng = make_engine(3000, solver="nbody")
    eng.vel[:3000] = torch.randn(3000, 2, device=eng.device) * 40.0
    if potential == "coulomb":
        eng.set_potential("coulomb")
    cmap = torch.tensor(THEMES["Standard Theme"], dtype=torch.float32, device=eng.device)
    got = circles._nbody_colors(eng, cmap)
    assert torch.allclose(got, reference_nbody_colors(eng, cmap))


def test_render_nbody_passes_main_arguments(make_engine, circles, monkeypatch):
    eng = make_engine(100, solver="nbody")
    calls = []
    monkeypatch.setattr(circles, "render", lambda *a: calls.append(a))

    class Cam:
        cam_x, cam_y, width, height, zoom = 10.0, 20.0, 800.0, 600.0, 2.0

    cmap = torch.tensor(THEMES["Standard Theme"], dtype=torch.float32, device=eng.device)
    circles.render_nbody("canvas", eng, Cam, cmap)
    (canvas, pos, colors, n, cx, cy, sw, sh, radius), = calls
    assert canvas == "canvas" and n == 100 and pos.shape == (100, 2) and colors.shape == (100, 3)
    assert (cx, cy, sw, sh, radius) == (10.0, 20.0, 400.0, 300.0, 0.001)     # dots grow with zoom (2x)
    eng.num_active = 0
    circles.render_nbody("canvas", eng, Cam, cmap)
    assert len(calls) == 1


def test_viewport_reexported():
    assert MR.build_view_grid is VP.build_view_grid and MR._sample is VP._sample


def test_presenter_owns_the_host_buffer(make_engine):
    eng = make_engine(0)
    renderer = MR.MeshRenderer(eng.kernels)
    assert isinstance(renderer._presenter, HostFramePresenter)
    assert renderer._host is renderer._presenter.host and renderer._host.shape == (MR.VIEW_W, MR.VIEW_H)


def test_brush_overlay_host_buffers_skip_taichi_kernels():
    brush = BrushOverlay()
    calls = []

    class PyCanvas:
        def circles(self, info, per_vertex_color, per_vertex_radius, color, radius):
            calls.append(("circles", color, radius))

        def lines(self, info, indices_info, per_vertex_color, color, width):
            calls.append(("lines", color, width, indices_info.valid))

        def triangles(self, info, indices_info, per_vertex_color, color):
            calls.append(("triangles", color, indices_info.valid))

    class Canvas:
        canvas = PyCanvas()

        def circles(self, *a, **k):
            raise AssertionError("public Canvas.circles/lines/triangles launch a Taichi copy kernel")

        lines = triangles = circles

    brush.draw_ring(Canvas(), (0.5, 0.5), 100.0, 1000, 500, erasing=False)
    brush.draw_ring(Canvas(), (0.5, 0.5), 100.0, 1000, 500, erasing=True)
    brush.draw_arrow(Canvas())
    w = BrushOverlay.RING_WIDTH
    assert calls == [("lines", (0.2, 0.8, 0.6), w, False), ("lines", (1.0, 0.2, 0.2), w, False),
                     ("triangles", (0.8, 0.8, 0.8), False)]
    ring = brush.ring_vbo
    n = BrushOverlay.RING_SEGMENTS
    assert ring.shape[0] == 2 * n                                             # one vertex pair per segment
    assert abs(ring[0, 0] - 0.6) < 1e-6 and abs(ring[0, 1] - 0.5) < 1e-6      # radius 100/1000 in x at angle 0
    q = 2 * (n // 4)                                                          # first vertex of segment n/4: 90 deg
    assert abs(ring[q, 0] - 0.5) < 1e-6 and abs(ring[q, 1] - 0.7) < 1e-6      # radius 100/500 in y at 90 degrees
    # Segments join up into a closed loop: each segment ends where the next one starts, the last ends at the first
    assert abs(ring[1:-1:2, :2] - ring[2::2, :2]).max() < 1e-6
    assert abs(ring[-1, :2] - ring[0, :2]).max() < 1e-5
    assert abs(brush.arrow_vbo[0, 0] - 0.016) < 1e-6 and abs(brush.arrow_vbo[5, 1] - 0.975) < 1e-6


def test_brush_overlay_public_api_fallback():
    brush = BrushOverlay()
    calls = []

    class Canvas:  # no PyCanvas attribute
        def lines(self, field, width, color):
            calls.append(("lines", color, field.to_numpy()))

        def triangles(self, field, color):
            calls.append(("triangles", color, field.to_numpy()))

    brush.draw_ring(Canvas(), (0.5, 0.5), 100.0, 1000, 500, erasing=True)
    brush.draw_arrow(Canvas())
    (_, ring_color, ring), (_, arrow_color, arrow) = calls
    assert ring_color == (1.0, 0.2, 0.2) and arrow_color == (0.8, 0.8, 0.8)
    assert abs(ring[0][0] - 0.6) < 1e-6 and abs(ring[0][1] - 0.5) < 1e-6
    assert abs(arrow[0][0] - 0.016) < 1e-6 and abs(arrow[5][1] - 0.975) < 1e-6


@pytest.mark.parametrize("erasing", [False, True])
def test_brush_ring_reaches_the_frame(headless_canvas, erasing):
    window, canvas = headless_canvas
    w, h = MR.VIEW_W, MR.VIEW_H
    canvas.set_background_color((0.0, 0.0, 0.0))
    BrushOverlay().draw_ring(canvas, (0.5, 0.5), 100.0, w, h, erasing=erasing)
    img = window.get_image_buffer_as_numpy()                     # [x, y, rgba], y = 0 at the bottom
    for x, y in ((w // 2 + 100, h // 2), (w // 2, h // 2 + 100), (w // 2 - 71, h // 2 + 71)):   # 0, 90, 135 deg
        dot = img[x - 3:x + 4, y - 3:y + 4, :3].reshape(-1, 3)
        r, g, _ = dot[dot.sum(axis=1).argmax()]
        assert (r > 0.8 and g < 0.4) if erasing else (g > 0.6 and r < 0.4)
