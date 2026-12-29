"""Pictures of numbers: they are the same as those in colour. test_compositor.py has what the window makes of them."""
import dataclasses
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from particle_mesh.app import hands_over_numbers, uses_shader
from particle_mesh.render import ggui_window
from particle_mesh.render import mesh_renderer as MR
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.color_modes import MODES, shades
from particle_mesh.render.colormap import MAX_COLORS, Indexed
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


def test_another_shader_of_taichi_is_left_alone(monkeypatch):
    monkeypatch.setattr(ggui_window, "KNOWN", hashlib.sha256(b"another").hexdigest())
    assert ggui_window._package.__wrapped__() is None


def test_what_the_settings_do():
    for choice, on_cuda, elsewhere in (("auto", True, False), (True, True, True), (False, False, False)):
        assert [hands_over_numbers(choice, torch.device(kind)) for kind in ("cuda", "xpu")] == [on_cuda, elsewhere]
    ours, another = SimpleNamespace(has_shader=True), object()
    for choice, expected in (("auto", True), ("shader", True), ("torch", False)):
        assert uses_shader(choice, ours) is expected and uses_shader(choice, another) is False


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
        renderer = MR.MeshRenderer(eng.kernels, dataclasses.replace(TEST_SETTINGS, **settings), shader=True, indexed=True)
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
        assert isinstance(index, Indexed) and not isinstance(plain, Indexed)
        assert np.array_equal(colors_of(index), colors_of(plain))


def test_coarse_cells_are_never_numbers(pictures):
    assert not any(isinstance(picture, Indexed) for picture in pictures(ViewState(), multiplier=2))


def test_all_shades_fit():
    """The directions once had 524,288 colours. So their 4K pictures were handed over as colours, 34 MiB in all, and the first
    ones held up the app for half a second."""
    for mode in MODES.values():
        if mode.hues is not None:
            assert len(shades(mode, RAMPS.get(0))) == MAX_COLORS
