"""Rendering checks: splat + colour map land in the presented frame, and the advanced views
(grid_sample of solver grids) line up with the particle density view when RENDER_CELL_SIZE != 1."""
import pytest
import torch

from particle_mesh.render import mesh_renderer as MR
from particle_mesh.render.viewport import build_view_grid
from particle_mesh.render.camera import SimulationCamera
from support import TEST_SETTINGS, VIEW


def test_splat_and_colormap_reach_the_frame(make_engine, headless_canvas):
    window, canvas = headless_canvas
    eng = make_engine()
    renderer = MR.MeshRenderer(eng.kernels, TEST_SETTINGS)
    red = torch.tensor([[255, 0, 0]] * 9, dtype=torch.float32, device=eng.device)
    cam_x, cam_y = (eng.universe_w - VIEW.screen_w) / 2.0, (eng.universe_h - VIEW.screen_h) / 2.0
    gx, gy = 1000, 600
    wx = cam_x + (gx + 0.5) * VIEW.cell
    wy = cam_y + (gy + 0.5) * VIEW.cell
    eng.pos[:500] = torch.tensor([wx, wy])
    eng.num_active = 500
    cam = SimulationCamera(VIEW.screen_w, VIEW.screen_h, eng.universe_w, eng.universe_h)
    cam.cam_x, cam.cam_y, cam.zoom = cam_x, cam_y, 1.0
    renderer.render_pm(canvas, eng, cam, red)
    img = window.get_image_buffer_as_numpy()                     # [x, y, rgba], y = 0 at the bottom
    assert img[gx, gy, 0] > 0.9 and img[gx, gy, 1] < 0.1        # clump drawn at its render cell
    assert float(img[1300, 100, :3].max()) == 0.0               # empty cells stay black
    assert float(img[:60, :50, :3].max()) == 0.0                 # no minimap pasted into the corner any more


@pytest.mark.parametrize("zoom,frac", [(1.0, (0.70, 0.40)), (3.0, (0.30, 0.65)), (0.5, (0.55, 0.30))])
def test_view_grid_aligns_with_particle_view(make_engine, zoom, frac):
    """AUDIT 2.10: a marker on the physics grid and particles at the same world point land in the same cell."""
    eng = make_engine()
    rcs = VIEW.cell
    cs = eng.grid.cell_size
    gh, gw = eng.pm_solver.density_grid.shape
    cam = SimulationCamera(VIEW.screen_w, VIEW.screen_h, eng.universe_w, eng.universe_h)
    if zoom != 1.0:
        cam.zoom_around_mouse(VIEW.screen_w * 0.5, VIEW.screen_h * 0.5, zoom)
    wx, wy = cam.screen_to_world(frac[0] * VIEW.screen_w, frac[1] * VIEW.screen_h)
    i, j = int(wx // cs), int(wy // cs)
    mx, my = (i + 0.5) * cs, (j + 0.5) * cs

    pos = torch.tensor([[mx, my]], device=eng.device).repeat(500, 1)
    counts = eng.kernels.splat_view(pos, 500, cam.window(VIEW.width, VIEW.height, rcs))
    pidx = int(torch.argmax(counts))                           # counts are (VIEW_W, VIEW_H), x-major
    particle_cell = (pidx // VIEW.height, pidx % VIEW.height)
    expected = (int(((mx - cam.cam_x) * cam.zoom) // rcs), int(((my - cam.cam_y) * cam.zoom) // rcs))
    assert particle_cell == expected

    jj, ii = torch.meshgrid(torch.arange(gh, device=eng.device, dtype=torch.float32),
                            torch.arange(gw, device=eng.device, dtype=torch.float32), indexing='ij')
    blob = torch.exp(-((ii - i) ** 2 + (jj - j) ** 2) / (2 * 3.0 ** 2))
    grid = build_view_grid(VIEW, cam, eng.universe_w, eng.universe_h, eng.device)
    sampled = torch.nn.functional.grid_sample(blob[None, None], grid, align_corners=False)[0, 0]
    sidx = int(torch.argmax(sampled))
    view_cell = (sidx % sampled.shape[1], sidx // sampled.shape[1])
    assert abs(view_cell[0] - particle_cell[0]) <= 1 and abs(view_cell[1] - particle_cell[1]) <= 1


def test_render_pm_has_no_fft_views(make_engine, headless_canvas):
    """The FFT minimap and the band-pass view are gone: render_pm takes no panel width, the renderer has no
    spectrum helpers, and the engine's view state has no FFT or band-pass fields."""
    import inspect
    window, canvas = headless_canvas
    eng = make_engine(1000)
    eng.precompute_kernel()
    eng.step(1e-3)
    renderer = MR.MeshRenderer(eng.kernels, TEST_SETTINGS)
    cam = SimulationCamera(VIEW.screen_w, VIEW.screen_h, eng.universe_w, eng.universe_h)
    cmap = torch.tensor([[255, 255, 255]] * 9, dtype=torch.float32, device=eng.device)
    assert list(inspect.signature(renderer.render_pm).parameters) == ["canvas", "engine", "camera", "color_map",
                                                                       "view", "counts"]
    renderer.render_pm(canvas, eng, cam, cmap)
    for name in ("fft_thumbnail", "bandpass_mask", "padded_bandpass_mask", "_minimap"):
        assert not hasattr(renderer, name)
    for name in ("rho_k", "filtered_density", "k_sq"):
        assert not hasattr(eng.pm_solver, name)
    for name in ("show_fft", "use_bandpass_render", "bp_inner", "bp_outer", "bp_transition"):
        assert not hasattr(eng.view, name)
