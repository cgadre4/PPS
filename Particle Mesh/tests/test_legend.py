"""The legend: its numbers are those that the colours were made with, and its colours are those of the picture."""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from fakes import FakeEngine, FakeImGui
from particle_mesh.kernels.interface import SUMS
from particle_mesh.kernels.torch_impl import splat_view
from particle_mesh.render import color_modes
from particle_mesh.render.density import DensityPicture, Picture
from particle_mesh.render.legend import EVERY, ColorScale, Legend, LegendRamp
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.render.potential import PotentialPicture
from particle_mesh.render.tone import MAX_ENTRIES
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.ui.cards import CardsLayer, legend_ticks
from particle_mesh.view_state import ViewState
from support import DEVICE, TEST_SETTINGS, make_session

COLORS = Palettes(DEVICE).get(0)


def test_numbers_are_short():
    assert Legend("Density", "particles per pixel", 1.0, 293.4, "log").text == "Density: 1 to 293 particles per pixel"
    assert Legend("Speed", "units/s", -0.012345, 12345.0).text == "Speed: -0.0123 to 12.3 k units/s"


def scale_of(value, key="key", color_map=None):
    """A scale of COLORS equal colours."""
    color_map = COLORS if color_map is None else color_map
    return ColorScale(Legend("Density", "", 0.0, 1.0), lambda n: torch.full((n,), value, dtype=torch.int32, device=DEVICE), key,
                      color_map)


def arrived(ramp, scale):
    """What a ramp says once the device is done."""
    ramp.poll(scale)
    if DEVICE.type == "cuda":
        torch.cuda.synchronize()
    return ramp.poll(scale)


def test_the_ramp_has_the_colours_of_the_scale():
    picture = DensityPicture()
    picture.draw(Picture(torch.ones((8, 8), dtype=torch.int32, device=DEVICE), 1.0), COLORS, ViewState())
    colors = arrived(LegendRamp(), picture.scale)
    assert colors.shape == (256, 3) and colors.dtype == np.uint8
    packed = picture.scale.colors(256).cpu().numpy().view(np.uint8).reshape(256, 4)
    assert np.array_equal(colors, packed[:, :3])


def test_the_ramp_is_read_again_when_it_is_another():
    ramp = LegendRamp()
    first = arrived(ramp, scale_of(0x112233))
    assert first[0].tolist() == [0x33, 0x22, 0x11]
    assert arrived(ramp, scale_of(0x445566)) is first               # the same key: the same colours
    # While the exposure moves, now and then; the ones before stay until then
    moving = [arrived(ramp, scale_of(0x445566, key=k))[0, 0] for k in range(EVERY)]
    assert moving[0] == 0x33 and moving[-1] == 0x66
    assert arrived(ramp, scale_of(0x778899, key=EVERY - 1, color_map=COLORS.clone()))[0, 0] == 0x99     # a palette: at once
    assert ramp.poll(None) is None
    assert arrived(ramp, scale_of(1))[0, 0] == 1


def test_the_numbers_under_the_colours():
    assert legend_ticks(Legend("Density", "", 1.0, 100.0, "log")) == [(0.0, "1"), (0.5, "10"), (1.0, "100")]
    assert legend_ticks(Legend("Charge", "", -3.0, 3.0)) == [(0.0, "-3"), (0.5, "0"), (1.0, "3")]


def test_the_card_of_the_legend():
    scale = scale_of(0x112233)
    renderer = SimpleNamespace(picture=TEST_SETTINGS.view, render_multiplier=1, frosted=False, scale=None, legend=None)
    session = make_session(FakeEngine(), renderer=renderer)
    cards, plane = CardsLayer(session), UiTiles(session.camera.width, session.camera.height, 1.0)

    def shown(time):
        for _ in range(2):
            cards.draw(plane, time)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
        return cards.legend.visible and cards.legend.widgets[0].ticks()[-1][1]
    assert shown(0.0) is False                                      # nothing is known yet
    renderer.scale, renderer.legend = scale, scale.legend
    assert shown(1.0) == "1"
    rect = cards.ui.covered()[-1]
    assert cards.hit(rect.x + rect.w / 2, rect.y + rect.h / 2) and rect.x > session.camera.width / 2
    renderer.legend = scale.legend._replace(high=2.0)
    assert shown(1.1) == "1" and shown(1.3) == "2"                  # not in every frame, one could not read it
    renderer.legend = Legend("Speed", "units/s", 0.0, 9.0)
    assert shown(1.31) == "9"                                       # something else: at once
    renderer.scale = renderer.legend = None
    assert shown(2.0) is False and not cards.hit(rect.x + rect.w / 2, rect.y + rect.h / 2)


def test_the_bar_ends_where_a_table_that_would_be_too_long_does():
    """Zoomed far out, with large cells and a dense scene."""
    scale = 0.234 / 4.0
    counts = torch.full((64, 64), int(5000.0 / scale ** 2), dtype=torch.int32, device=DEVICE)
    counts[:, 32:] //= 4
    picture = DensityPicture()
    image = picture.draw(Picture(counts.clone(), scale), COLORS, ViewState(exposure=-2.0)).image()
    top = picture.scale.legend.high
    assert top == pytest.approx(0.9 * MAX_ENTRIES * scale ** 2)
    colors = picture.scale.colors(501)
    for shown, density in ((image[0, 0], 5000.0), (image[0, 40], 1250.0)):
        bar = colors[min(500, round(500 * math.log(density) / math.log(top)))]
        assert all(abs(((int(shown) >> shift) & 0xFF) - ((int(bar) >> shift) & 0xFF)) <= 3 for shift in (0, 8, 16))


def test_the_density_bar_has_the_colours_of_the_picture():
    counts = torch.tensor([1, 1, 1, 10, 100, 100], dtype=torch.int32, device=DEVICE).repeat(64, 16)
    picture = DensityPicture()
    image = picture.draw(Picture(counts.clone(), 1.0), COLORS, ViewState(auto_exposure=True)).image()
    legend, colors = picture.scale.legend, picture.scale.colors(201)
    assert (legend.low, legend.high, legend.scale) == (1.0, pytest.approx(100.0, rel=0.05), "log")

    def bytes_of(packed):
        return packed.cpu().view(-1, 1).view(torch.uint8).int()
    for count in (1, 10, 100):
        at = min(200, round(200 * math.log(count) / math.log(legend.high)))
        shown = image[counts == count][:1]
        assert (bytes_of(colors[at:at + 1]) - bytes_of(shown)).abs().max() <= 2


@pytest.mark.parametrize("key", [key for key, mode in color_modes.MODES.items() if mode.sums])
def test_every_mode_has_a_bar(key):
    mode = color_modes.MODES[key]
    picture = DensityPicture()
    counts = torch.full((64, 64), 4, dtype=torch.int32, device=DEVICE)
    sums = torch.full((SUMS[mode.sums], 64, 64), 12.0, device=DEVICE)
    sums[-1] = 4.0                                      # a mean of 3
    if key == "spread":
        sums[-2] = 4.0 * (9.0 + 9.0 + 25.0)
    picture.draw(Picture(counts, 1.0, mode=mode, sums=sums), COLORS, ViewState())
    legend, colors = picture.scale.legend, picture.scale.colors(64)
    assert legend.quantity == mode.label and legend.unit and colors.shape == (64,) and len(colors.unique()) > 30
    assert (legend.low, legend.high) == pytest.approx({"speed": (0.0, 3.0), "spread": (0.0, 5.0), "direction": (0.0, 360.0),
                                                       "charge": (-3.0, 3.0)}[key])


@pytest.mark.parametrize("low,high,signed,ends", [(-10.0, -2.0, False, (-10.0, -2.0)), (-4.0, 8.0, True, (-8.0, 8.0)),
                                                  (2.0, 8.0, True, (2.0, 8.0)), (-8.0, -2.0, True, (-8.0, -2.0))])
def test_the_bar_of_the_potential(low, high, signed, ends):
    phi = torch.linspace(low, high, 400, device=DEVICE)[:, None].repeat(1, 100)
    picture = PotentialPicture()
    image = picture.draw(phi, COLORS, signed).image()
    legend, colors = picture.scale.legend, picture.scale.colors(101)
    assert (legend.low, legend.high) == pytest.approx(ends, abs=0.02 * (high - low))
    place = min(range(400), key=lambda k: abs(low + (high - low) * k / 399 - (ends[0] + 0.3 * (ends[1] - ends[0]))))
    near = image[max(place - 6, 0):place + 7].cpu().unique()        # some of them lie under a contour line
    bar = {c & 0xFF for c in colors[28:33].tolist()}
    assert any(abs((c & 0xFF) - b) <= 6 for c in near.tolist() for b in bar)


@pytest.mark.parametrize("multiplier", [1, 4])
def test_no_arrow_starts_under_a_card(make_engine, multiplier):
    engine = make_engine(5000)
    engine.precompute_kernel()
    engine.step(1e-3)
    renderer, camera = MeshRenderer(engine.kernels, TEST_SETTINGS), make_session(engine).camera
    renderer.set_covered([(700.0, 0.0, 200.0, 150.0)])
    if multiplier != 1:
        renderer.set_render_multiplier(multiplier)             # it still knows
    screen_w, screen_h = renderer.picture.screen_w, renderer.picture.screen_h

    def arrows():
        """Where they start, in screen pixels, y down; and whether there is one."""
        lines = renderer._arrows.vertices(engine, renderer.window(camera)).view(-1, 6, 12)[..., :2].cpu()
        feet = lines[:, 0] * torch.tensor([screen_w, -screen_h]) + torch.tensor([0, screen_h])
        return feet[:, 0], feet[:, 1], (lines[:, 1] != lines[:, 0]).any(dim=1)
    x, y, there = arrows()
    half = renderer._arrows.spacing * renderer.picture.cell / 2
    under = (x > 700.0) & (x < 900.0) & (y < 150.0)
    near = (x > 700.0 - half) & (x < 900.0 + half) & (y < 150.0 + half)
    assert under.any() and not there[under].any() and there[~near].all()
    free = renderer._arrows._free
    renderer.set_covered([(700, 0, 200, 150)])
    arrows()
    assert renderer._arrows._free is free               # the same cards: nothing is worked out again
    renderer.set_covered([])
    assert arrows()[2].all()


def test_a_flat_potential_has_no_legend():
    picture = PotentialPicture()
    picture.draw(torch.zeros((100, 100), device=DEVICE), COLORS)
    assert picture.scale is None


def test_the_panel_says_what_the_colours_stand_for(make_engine):
    from particle_mesh.ui.panel import Panel
    engine = make_engine(5000)
    renderer = MeshRenderer(engine.kernels, TEST_SETTINGS)
    session = make_session(engine, renderer=renderer)
    engine.precompute_kernel()

    def texts():
        gui = FakeImGui({})
        Panel().render(gui, session)
        return gui.texts
    assert not any(" to " in line and "zoom 1" in line for line in texts())
    renderer._image(engine, session.camera, COLORS, session.view)
    assert session.legend.text in texts() and session.legend.text.endswith("particles per pixel at zoom 1")
    session.view.show_potential = True
    engine.refresh(1e-3, need_field=True)
    renderer._image(engine, session.camera, COLORS, session.view)
    assert session.legend.quantity == "Potential"
    renderer.render_empty(SimpleNamespace(set_image=lambda image: None), engine.device)
    assert session.legend is None


@pytest.mark.parametrize("zoom", [1.0, 0.3, 3.0])
def test_the_numbers_are_densities_also_with_dots(zoom):
    """Dots are brighter than the density of a single particle, so that one can see them. The legend knows: it says what it
    says without them, with cells of any size."""
    torch.manual_seed(1)
    size = int(1024 / zoom)
    pos = torch.rand((int(3.0 * size * size), 2), device=DEVICE) * size         # 3 particles per world unit squared
    for multiplier in (1, 4):
        scale, cells = zoom / multiplier, 1024 // multiplier
        counts = splat_view(pos, len(pos), 0.0, 0.0, scale, cells, cells)
        picture = DensityPicture()
        picture.draw(Picture(counts, scale, multiplier, 2.0), COLORS, ViewState())
        # The brightest dots stand for some more than the mean. They used to stand for 28 times as many and more
        assert 3.0 < picture.scale.legend.high < 6.0
        assert picture.scale.legend.low < 1.0
