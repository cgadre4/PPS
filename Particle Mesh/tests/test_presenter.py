"""Presentation: which frame FramePresenter shows, the force arrows' vertices, and App.frame's use of the step's splat."""
import math
import weakref
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from particle_mesh import app as A
from particle_mesh.geometry import ViewSpec
from particle_mesh.render import frame_presenter
from particle_mesh.render import mesh_renderer as MR
from particle_mesh.render.arrows import DARK, LENGTHS, LIGHT, VERTICES_PER_ARROW, ForceArrows, strokes
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.frame_presenter import FramePresenter, Stroke
from particle_mesh.render.palettes import Palettes, luminance
from particle_mesh.runtime.device import copy_stream
from particle_mesh.ui.kit.events import PointerState
from particle_mesh.ui.router import Input
from particle_mesh.view_state import ViewState, ViewWindow
from support import DEVICE, TEST_SETTINGS, make_session, without_legend

W, H = 6, 4
STROKES = Stroke(0.5, (0.1, 0.1, 0.1)), Stroke(0.25, (0.9, 0.9, 0.9))


class RecordingCanvas:
    """The PyCanvas level of a canvas; notes the first pixel of every image and the first vertex of every line set."""

    def __init__(self, monkeypatch):
        from particle_mesh.render import ggui_present
        self.images, self.lines = [], []
        monkeypatch.setattr(ggui_present, "draw_host_image", lambda canvas, image: self.images.append(image.copy()))
        monkeypatch.setattr(ggui_present, "draw_host_lines", self._draw_lines)

    def _draw_lines(self, canvas, vbo, width, color, per_vertex_color=False):
        assert not per_vertex_color
        self.lines.append((vbo.copy(), width, color))
        return True


class PublicCanvas:
    """A canvas without the private PyCanvas attribute."""

    def __init__(self):
        self.images, self.lines_drawn = [], []

    def set_background_color(self, color):
        pass

    def set_image(self, image):
        self.images.append(np.array(image))

    def lines(self, vertices, width, color):
        self.lines_drawn.append((vertices.to_numpy(), color, width))


def frame(k, device):
    return torch.full((W, H), k, dtype=torch.int32, device=device)


def shown(presenter, canvas, device, k, **kwargs):
    """Submit frame k, present, and return the number of the frame that was drawn."""
    presenter.submit(frame(k, device), **kwargs)
    presenter.present(canvas)
    assert (canvas.images[-1] == canvas.images[-1][0, 0]).all()
    return int(canvas.images[-1][0, 0])


def test_serial_shows_every_frame_at_once(make_engine, monkeypatch):
    canvas, device = RecordingCanvas(monkeypatch), make_engine().device
    p = FramePresenter(W, H, overlap=False)
    assert [shown(p, canvas, device, k) for k in range(5)] == [0, 1, 2, 3, 4]
    assert len(p._slots) == 1


def test_overlap_shows_the_previous_frame(make_engine, monkeypatch):
    canvas, device = RecordingCanvas(monkeypatch), make_engine().device
    p = FramePresenter(W, H, overlap=True)
    assert [shown(p, canvas, device, k) for k in range(5)] == [0, 0, 1, 2, 3]
    # After a reset, no frame from before it is ever shown, whichever slot is next
    for start in (10, 20, 31):
        p.reset()
        assert [shown(p, canvas, device, k) for k in range(start, start + 3)] == [start, start, start + 1]


@pytest.mark.parametrize("overlap", [False, True])
def test_frames_survive_reuse_of_the_device_image(make_engine, monkeypatch, overlap):
    """The caller drops the image after submit(): the next image, which may get the same memory, must not reach the copy,
    however large they are and however busy the GPU. Also covers images in transposed memory order (the potential
    view's)."""
    canvas, device = RecordingCanvas(monkeypatch), make_engine().device
    p = FramePresenter(1500, 1000, overlap=overlap)
    for k in range(6):
        busy = torch.rand((1500, 1500), device=device)
        for _ in range(4):
            busy = busy @ busy
        image = torch.full((1000, 1500), k, dtype=torch.int32, device=device).t()
        p.submit(image)
        del image
        following = torch.full((1000, 1500), -1, dtype=torch.int32, device=device)
        p.present(canvas)
        assert (canvas.images[-1] == (max(k - 1, 0) if overlap else k)).all()
        del following


needs_copy_stream = pytest.mark.skipif(copy_stream(DEVICE) is None, reason="frames are copied on the kernels' stream here")


@needs_copy_stream
def test_a_frame_is_kept_until_its_copy_is_done(make_engine, monkeypatch):
    canvas, device = RecordingCanvas(monkeypatch), make_engine().device
    p = FramePresenter(W, H, overlap=True)
    image, lines = frame(1, device), torch.ones((4, 12), device=device)
    kept = weakref.ref(image), weakref.ref(lines)
    p.submit(image, lines)
    del image, lines
    assert None not in (kept[0](), kept[1]())
    p.present(canvas)                               # waits for the copy
    assert kept[0]() is None and kept[1]() is None
    # A slot that is filled again without having been presented must not drop its frame early either
    waited = []
    event = SimpleNamespace(synchronize=lambda: waited.append(p._slots[1]._sources))
    p.submit(frame(2, device))
    p.reset()
    p.submit(frame(3, device))                      # slot 0
    p._slots[1].event = event
    p.submit(frame(4, device))
    assert len(waited) == 1 and int(waited[0][0][0, 0]) == 2


@needs_copy_stream
def test_the_copy_stream_changes_nothing_in_the_picture(make_engine, monkeypatch):
    canvas = RecordingCanvas(monkeypatch)
    eng = make_engine(20000)
    eng.step(1e-3)
    settings = eng.settings
    camera = SimulationCamera(settings.width, settings.height, eng.universe_w, eng.universe_h)
    colors = Palettes(eng.device).get(0)
    view = ViewState(show_field=True)
    for stream in (copy_stream(eng.device), None):
        monkeypatch.setattr(frame_presenter, "copy_stream", lambda device, stream=stream: stream)
        renderer = MR.MeshRenderer(eng.kernels, settings, overlap=True)
        for _ in range(2):
            renderer.render_particles(canvas, eng, camera, colors, view)
    assert 2 * len(canvas.images) == len(canvas.lines) == 8 and canvas.images[0].any()
    assert all(np.array_equal(image, canvas.images[0]) for image in canvas.images[1:])
    assert all(np.array_equal(vertices, canvas.lines[0][0]) for vertices, _, _ in canvas.lines[1:])


@pytest.mark.parametrize("overlap", [False, True])
def test_lines_belong_to_their_frame(make_engine, monkeypatch, overlap):
    canvas, device = RecordingCanvas(monkeypatch), make_engine().device
    p = FramePresenter(W, H, overlap=overlap, strokes=STROKES)
    for k in range(6):                              # frames 1, 3 and 5 have lines
        shown(p, canvas, device, k, lines=torch.full((4, 12), float(k), device=device) if k % 2 else None)
    assert [vbo[0, 0] for vbo, _, _ in canvas.lines] == ([1.0, 1.0, 3.0, 3.0] if overlap else [1.0, 1.0, 3.0, 3.0, 5.0, 5.0])
    assert all(vbo.shape == (4, 12) for vbo, _, _ in canvas.lines)
    assert [line[1:] for line in canvas.lines] == [*STROKES] * (len(canvas.lines) // 2)         # both, in their order


def test_public_canvas_fallback(make_engine):
    device = make_engine().device
    generator = torch.Generator().manual_seed(2)
    image = torch.randint(-2**31, 2**31 - 1, (W, H), dtype=torch.int32, generator=generator)
    vertices = torch.rand((8, 12), generator=generator)
    canvas = PublicCanvas()
    p = FramePresenter(W, H, strokes=STROKES)
    p.submit(image.to(device), vertices.to(device))
    p.present(canvas)
    assert np.array_equal(canvas.images[0], image.numpy().view(np.uint8).reshape(W, H, 4)[..., :3])
    assert [(width, color) for _, color, width in canvas.lines_drawn] == [*STROKES]
    assert all(np.array_equal(positions, vertices[:, :2].numpy()) for positions, _, _ in canvas.lines_drawn)


# ---------------------------------------------------------------------- arrows

def arrow_engine(make_engine, force):
    """An engine whose field pulls with the same force = (fx, fy) everywhere."""
    eng = make_engine()
    s = eng.pm_solver
    jj, ii = torch.meshgrid(torch.arange(s.grid.height, device=eng.device, dtype=torch.float32),
                            torch.arange(s.grid.width, device=eng.device, dtype=torch.float32), indexing="ij")
    s.strength = 2.0
    s.phi_scaled = -(force[0] * ii + force[1] * jj) / 2.0 / s.strength      # -grad / (2 dx) of the prescaled potential
    return eng


def shafts(vertices, view):
    """(shaft, wing, wing) of every arrow in screen pixels, (n, 3, 2), and their feet, (n, 2)."""
    v = vertices.view(-1, VERTICES_PER_ARROW, 12).cpu()[..., :2] * torch.tensor([view.screen_w, view.screen_h])
    return v[:, 1::2] - v[:, ::2], v[:, 0]


def test_arrow_vertices(make_engine):
    eng, view = arrow_engine(make_engine, (30.0, 40.0)), ViewSpec(320, 160)
    arrows = ForceArrows(view, TEST_SETTINGS)
    step = arrows.spacing
    # Render cells of 2 world units; the view starts 4 arrows left of the mesh, so those have no force
    window = ViewWindow(-4 * step * 2.0, 100.0, 0.5, 320, 160)
    out = arrows.vertices(eng, window)
    nx, ny = 320 // step, 160 // step
    assert step == 40 and out.shape == (nx * ny * VERTICES_PER_ARROW, 12) and out.is_contiguous()
    assert not out[:, 2:].any()

    lines, feet = shafts(out, view)
    foot = torch.stack(torch.meshgrid(*(torch.arange(n) * step + step // 2 for n in (nx, ny)), indexing="ij"), dim=-1)
    assert torch.allclose(feet, foot.view(-1, 2).float(), atol=1e-3)
    assert not lines[:4 * ny].any()                 # no force: a point, which GGUI does not draw
    shaft, *wings = lines[4 * ny:].unbind(1)
    # All forces are the same, so they are in the middle of the range. Along (0.6, 0.8)
    length = sum(LENGTHS) / 2.0 * step
    assert torch.allclose(shaft, torch.tensor([0.6, 0.8]) * length, atol=2e-2)
    for wing in wings:                              # head_size long, head_angle off the shaft
        assert torch.allclose(wing.norm(dim=-1), torch.tensor(length * TEST_SETTINGS.arrow_head_size), atol=2e-2)
        cos = -(wing * shaft).sum(-1) / wing.norm(dim=-1) / shaft.norm(dim=-1)
        assert torch.allclose(cos, torch.tensor(math.cos(TEST_SETTINGS.arrow_head_angle)), atol=1e-2)
    assert not torch.allclose(wings[0], wings[1], atol=0.1)         # one on each side


def test_the_longest_arrows_are_the_strongest_forces(make_engine):
    """By the logarithm of the force, from the 5 % quantile to that of 95 %."""
    eng, view = arrow_engine(make_engine, (0.0, 0.0)), ViewSpec(320, 160)
    grid = eng.pm_solver.grid
    x = torch.arange(grid.width, device=eng.device, dtype=torch.float32) / grid.width
    eng.pm_solver.phi_scaled = -torch.exp(8.0 * x).expand(grid.height, -1).clone()          # the force grows by e^8
    arrows = ForceArrows(view, TEST_SETTINGS)
    out = arrows.vertices(eng, ViewWindow(100.0, 100.0, 320 / (eng.universe_w - 200.0), 320, 160))
    length = shafts(out, view)[0][:, 0].norm(dim=-1).view(8, 4)[:, 0] / arrows.spacing
    assert float(length.min()) == pytest.approx(LENGTHS[0], abs=0.01)
    assert float(length.max()) == pytest.approx(LENGTHS[1], abs=0.01)
    assert length.diff()[1:-1] == pytest.approx((LENGTHS[1] - LENGTHS[0]) / 7, abs=0.02)


def test_the_uniform_field_is_shown_too(make_engine):
    eng, view = arrow_engine(make_engine, (0.0, 0.0)), ViewSpec(320, 160)
    window = ViewWindow(100.0, 100.0, 1.0, 320, 160)
    assert ForceArrows(view, TEST_SETTINGS).vertices(eng, window) is None                   # no force at all
    eng.uniform_gravity_mag, eng.uniform_gravity_angle = 50.0, 270.0
    shaft = shafts(ForceArrows(view, TEST_SETTINGS).vertices(eng, window), view)[0][:, 0]
    assert torch.allclose(shaft, torch.tensor([0.0, -sum(LENGTHS) / 2.0 * 40.0]), atol=1e-2)


def test_arrows_follow_the_camera(make_engine):
    """The cached arrow positions are recomputed when the camera moves."""
    eng = make_engine()
    s = eng.pm_solver
    s.phi_scaled = torch.zeros_like(s.phi_scaled)
    s.phi_scaled[:, s.grid.width // 2:] = -1.0          # a pull to the right at the middle column only
    arrows = ForceArrows(ViewSpec(320, 160), TEST_SETTINGS)
    middle = eng.universe_w / 2.0
    # The first arrow column sits half a spacing right of the view's left edge
    at_middle = ViewWindow(middle - (arrows.spacing // 2 + 0.5) / 1e3, 1000.0, 1e3, 320, 160)
    away = at_middle._replace(cam_x=middle - 1000.0)

    def longest(window):
        return float(shafts(arrows.vertices(eng, window), arrows.view)[0][:, 0].abs().max())
    assert longest(at_middle) > 0.0
    assert longest(away) == 0.0
    assert longest(at_middle) > 0.0


def test_the_size_of_the_arrows_goes_with_the_screen(make_engine):
    """And both of their colours are there to be seen, on black and on white (WCAG: at least 3 : 1)."""
    assert [ForceArrows(ViewSpec(w, h, cell), TEST_SETTINGS).spacing * cell
            for w, h, cell in ((3840, 2160, 1), (2880, 1800, 1), (1920, 1080, 1), (3840, 2160, 4))] == [72, 60, 40, 72]
    assert ForceArrows(ViewSpec(100, 100, 64), TEST_SETTINGS).spacing == 1
    for height, light, dark in ((2160, 2.4, 5.4), (1800, 2.0, 4.5), (1080, 1.75, 3.75)):
        assert [stroke.width * height for stroke in strokes(height)] == pytest.approx([dark, light], abs=0.01)
    assert [stroke.color for stroke in strokes(1080)] == [DARK, LIGHT]
    y = [float(luminance(np.array([color]) * 255.0)[0]) for color in (LIGHT, DARK)]
    assert (y[0] + 0.05) / 0.05 > 3.0 and 1.05 / (y[1] + 0.05) > 3.0 and (y[0] + 0.05) / (y[1] + 0.05) > 3.0


def test_no_arrows_in_a_tiny_view(make_engine):
    tiny = ForceArrows(ViewSpec(39, 400), TEST_SETTINGS)
    assert tiny.vertices(make_engine(), ViewWindow(0.0, 0.0, 1.0, 39, 400)) is None


# ---------------------------------------------------------------------- the app's frame

class StubWindow:
    def __init__(self, canvas):
        self.canvas = canvas

    def get_canvas(self):
        return self.canvas

    def get_gui(self):
        return None

    def show(self):
        pass


def make_app(eng, canvas, overlap):
    """The real App, engine and renderer with stubbed input, panel and overlays."""
    frame = Input(PointerState(eng.settings.width / 2, eng.settings.height / 2), seconds=0.01)
    stub = SimpleNamespace(read=lambda: frame, draw_ring=lambda *a, **k: None, render=lambda *a: None)
    session = make_session(eng, eng.settings, palettes=Palettes(eng.device),
                           renderer=MR.MeshRenderer(eng.kernels, eng.settings, overlap=overlap))
    return A.App(StubWindow(canvas), session, stub, stub, stub)


@pytest.mark.parametrize("overlap", [False, True])
def test_app_draws_the_particles_of_its_step(make_engine, monkeypatch, overlap):
    check_frames(make_engine(20000), monkeypatch, overlap)


@pytest.mark.machine
def test_overlapped_frames_at_this_machines_window_size(make_machine_engine, monkeypatch):
    check_frames(make_machine_engine(20000), monkeypatch, overlap=True)


def check_frames(eng, monkeypatch, overlap):
    """With fused kernels the frame's image comes out of the step's particle pass, without a splat pass of its own, and
    equals a separate splat of the moved particles. Overlapped, it appears one frame later."""
    canvas = PublicCanvas()
    app = make_app(eng, canvas, overlap)
    app.view.auto_exposure = False          # the reference is one more picture for it to follow
    app.mesh_renderer._paint_ring = lambda *_: None         # the reference has no ring
    reference, separate_splats = [], []
    splat = eng.kernels.splat_view
    if eng.kernels.fused:
        monkeypatch.setattr(eng.kernels, "splat_view", lambda *a: separate_splats.append(a))
    for _ in range(4):
        app.frame()
        r = app.mesh_renderer
        counts = splat(eng.pos, eng.num_active, r.window(app.camera))
        image = r._image(eng, app.camera, app.palettes.get(app.view.palette), app.view, counts).cpu().numpy()
        size = r.picture.width, r.picture.height
        reference.append(np.ascontiguousarray(image).view(np.uint8).reshape(*size, 4)[..., :3])
    assert not separate_splats
    assert not np.array_equal(reference[0], reference[-1])
    order = [0, 0, 1, 2] if overlap else [0, 1, 2, 3]
    for image, k in zip(canvas.images, order, strict=True):
        assert np.array_equal(image, reference[k])


def test_app_forgets_queued_frames_when_the_universe_empties(make_engine):
    eng = make_engine(5000)
    canvas = PublicCanvas()
    app = make_app(eng, canvas, overlap=True)
    app.frame()
    app.frame()
    eng.num_active = 0
    app.frame()                                     # nothing to draw
    assert len(canvas.images) == 2
    wx, wy = app.camera.screen_to_world(100.0, 100.0)
    eng.pos[:10] = torch.tensor([wx, wy])
    eng.vel[:10] = 0.0
    eng.num_active = 10
    app.mesh_renderer._paint_ring = lambda *_: None
    app.frame()
    lit = (without_legend(canvas.images[-1]) > 0).any(axis=-1)
    assert 0 < lit.sum() < 20 ** 2                  # the dot of the new particles, not the 5000 of the queued frame


def test_overlap_setting(make_engine):
    eng = make_engine()
    assert A.overlaps_frames(True, eng) is True and A.overlaps_frames(False, eng) is False
    assert A.overlaps_frames("auto", eng) == (eng.kernels.fused and eng.device.type == "cuda")
    with pytest.raises(ValueError):
        A.overlaps_frames("sometimes", eng)
