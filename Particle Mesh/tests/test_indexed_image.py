"""Pictures of numbers: they are the same as those in colour. test_compositor.py has what the window makes of them."""
import collections
import dataclasses
import hashlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from particle_mesh.app import hands_over_numbers, uses_shader
from particle_mesh.render import ggui_window, tone, ui_tiles
from particle_mesh.render import mesh_renderer as MR
from particle_mesh.render import window_shader as W
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.color_modes import MODES, shades
from particle_mesh.render.colormap import MAX_COLORS, MOST, SHORT_COLORS, SHORT_MARK, Indexed, compact
from particle_mesh.render.palettes import PALETTES, Palettes
from particle_mesh.view_state import ViewState
from support import DEVICE, TEST_SETTINGS, VIEW, WORLD_H, WORLD_W

RAMPS = Palettes(DEVICE)


def colors_of(picture):
    """The packed colours of a picture that is numbers or not, on the host."""
    if not isinstance(picture, Indexed):
        return picture.cpu().numpy()
    index = picture.index.cpu().numpy()
    if picture.compact is None:
        colors, mark = np.zeros(1 << 16, dtype=np.int32), MAX_COLORS
        colors[:len(picture.colors)] = picture.colors.cpu().numpy()
    else:
        rank, colors = (part.cpu().numpy().copy() for part in picture.compact)
        index, mark = rank[index], SHORT_MARK
    if picture.marks is not None:
        colors[mark] = int(picture.marks[0])
    return colors[index]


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
    def make(view, zoom=1.0, multiplier=1, potential="gravity", solver="pm", **settings):
        eng = make_engine(20000, solver)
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
    potential = {"charge": "coulomb", "body": "springs"}.get(key, "gravity")
    view = ViewState(show_potential=True) if key == "potential" else ViewState(color_by=key)
    for dot_size in (0, 6):
        index, plain = pictures(dataclasses.replace(view, dot_size=dot_size), zoom, potential=potential)
        assert isinstance(index, Indexed) and not isinstance(plain, Indexed)
        assert index.per_texel == (3 if key == "density" else 2)
        assert np.array_equal(colors_of(index), colors_of(plain))


@pytest.mark.parametrize("key", ["auto", "speed", "spread", "direction"])
def test_few_bodies_share_a_texel_by_threes(pictures, key):
    """With them a frame waits for the picture to be handed over, so it is worth having fewer colours. Not for the directions,
    whose hues are not in one line."""
    index, plain = pictures(ViewState(color_by=key), solver="nbody")
    assert index.per_texel == (2 if key == "direction" else 3)
    exact, few = (torch.from_numpy(colors_of(picture)).to(DEVICE) for picture in (plain, index))
    exact, few = (torch.stack([(picture >> shift & 255).float() for shift in (0, 8, 16)]) for picture in (exact, few))
    assert (exact.amax(0) > 150).sum() > 1000 and not few[:, exact.amax(0) == 0].any()
    exact, few = (torch.nn.functional.avg_pool2d(picture, 4) for picture in (exact, few))
    assert (exact - few).abs().mean() < 0.5 and (exact - few).abs().max() < 12.0


def test_coarse_cells_are_never_numbers(pictures):
    assert not any(isinstance(picture, Indexed) for picture in pictures(ViewState(), multiplier=2))


def test_all_shades_fit():
    """The directions once had 524,288 colours. So their 4K pictures were handed over as colours, 34 MiB in all, and the first
    ones held up the app for half a second."""
    for mode in MODES.values():
        if mode.hues is not None:
            assert len(shades(mode, RAMPS.get(0))) == MAX_COLORS


def test_a_compact_table_loses_no_color():
    """At any exposure and contrast that a slider allows, in each palette, zoomed in and out."""
    different = collections.Counter()
    for number, palette in enumerate(PALETTES):
        for top in (1.0, 30.0, 1000.0, 1e5):
            for exposure in (-4.0, 0.0, 4.0):
                for contrast in (0.4, 1.0, 2.5):
                    curve = tone.tone(top, exposure, contrast)
                    tables = [tone.density_table(RAMPS.get(number), curve)]
                    for share in 1.0, 0.09:
                        tables.append(tone.count_table(RAMPS.get(number), tone.within_table(curve, share), share))
                    for table in tables:
                        rank, few = compact(table)
                        assert torch.equal(few[rank[:-1]], table) and len(rank) == len(table) + 1 and rank[-1] == SHORT_MARK
                        different[palette.name] = max(different[palette.name], int(rank[-2]) + 1)
    assert max(different.values()) < MOST, different


def test_a_table_of_too_many_colors():
    """No palette has one. It would be shown a little coarser."""
    table = torch.arange(5000, dtype=torch.int32, device=DEVICE)
    rank, few = compact(table)
    assert len(few) == SHORT_COLORS and rank[:-1].max() == MOST - 1 and (few[rank[:-1]] - table).abs().max() <= 5


@pytest.mark.parametrize("size", [(3840, 2160), (5120, 2880)])
def test_a_picture_with_all_cards_stays_below_the_limit(size):
    """Above 32 MiB the staging buffer of GGUI is made anew for each picture."""
    w, h = size
    joined = ggui_window.join(Indexed(torch.zeros(size, dtype=torch.int32, device=DEVICE), RAMPS.get(0)[:1, 0].int(),
                                      compact=compact(RAMPS.get(0)[:1, 0].int())),
                              torch.zeros(W.glass_size(w, h), dtype=torch.int32, device=DEVICE))
    scale = h / 1234                                # that of the interface: AGENTS.md
    tiles = w * h // 64 + (ui_tiles.LAYER_ROOM * scale ** 2) + 64 * (6000 + ui_tiles.RESERVE) * scale
    assert 4 * (joined.texels.numel() + tiles) < 0.9 * (32 << 20)
