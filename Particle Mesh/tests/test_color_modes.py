"""What the colours of the particles stand for: the sums over the cells, the hues, and which mode is shown when."""
import math

import numpy as np
import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.kernels.interface import BODIES, GOLDEN, PARKED, SUMS
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.render import color_modes
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.color_modes import MODES
from particle_mesh.render.colormap import MOST, to_linear
from particle_mesh.render.density import DensityPicture, Picture, _enlarged, _means
from particle_mesh.render.follow import TIME_CONSTANT
from particle_mesh.render.footprint import point_size
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import PALETTES, Palettes
from particle_mesh.ui import commands
from particle_mesh.view_state import ViewState, ViewWindow
from support import DEVICE, TEST_SETTINGS, add_disk, choose_force, let_it_arrive, make_session
from test_tone import unpack

WINDOW = ViewWindow(100.0, 50.0, 0.5, 160, 90)          # 320 x 180 world units
KERNELS = K.make_backend(DEVICE)
COLORS = Palettes(DEVICE)
LUMINANCE = torch.tensor(color_modes.LUMINANCE, device=DEVICE)
HUES = [mode for mode in MODES.values() if mode.sums]


def particles(pos, vel, charge=1.0, body=0):
    """body: the number of the one that each of them belongs to. 0: to none."""
    store = ParticleStore(len(pos) + 8, TEST_SETTINGS.grid, DEVICE, KERNELS)
    store.pos[:len(pos)], store.vel[:len(pos)], store.masses[:len(pos)] = pos, vel, charge
    store.num_active = len(pos)
    store.tie(True)
    store.ties[:len(pos), 0] = 2 * body + 1
    return store


def crowd(n=20_000, seed=1):
    """Particles in and around the window, some of them parked."""
    torch.manual_seed(seed)
    pos = torch.rand((n, 2), device=DEVICE) * torch.tensor([420.0, 280.0], device=DEVICE)
    pos[::97] = PARKED
    charge = torch.where(torch.rand(n, device=DEVICE) < 0.7, 1.0, -1.0)
    body = torch.where(charge > 0.0, 1, 3)
    body[::7] = 0
    return particles(pos, torch.randn((n, 2), device=DEVICE) * 50.0 + 20.0, charge, body)


def draw(mode, store, window=WINDOW, palette=0):
    """The picture of these particles, as (width, height, 3) sRGB in 0..1."""
    picture, sums, cell = DensityPicture(), None, 0
    counts = KERNELS.splat_view(store.pos, store.num_active, window).clone()
    if mode.sums:
        # The small window stands for a part of a large one: where a mode is different for few, this is a crowd
        count = 10 ** 6 if mode.near else store.num_active
        cell = color_modes.crowd_cell(mode, window, count, 320.0 * 180.0)
        sums = KERNELS.splat_sums(store, color_modes.crowd_window(window, cell) if cell else window, mode.sums)
    image = picture.draw(Picture(counts, window.scale, mode=mode, sums=sums, crowd_cell=cell), COLORS.get(palette),
                         ViewState()).image()
    return unpack(image)


def test_a_scale_that_may_not_end_too_early():
    """What hardly moves is shown as slow, if the picture says what slow is (Picture.least)."""
    store = crowd()
    for least, end in (0.0, None), (1e4, 1e4):
        picture, mode = DensityPicture(), MODES["speed"]
        counts, sums = KERNELS.splat_view(store.pos, store.num_active, WINDOW), KERNELS.splat_sums(store, WINDOW, mode.sums)
        picture.draw(Picture(counts.clone(), WINDOW.scale, mode=mode, sums=sums, least=least), COLORS.get(0), ViewState())
        high = picture.scale.legend.high
        assert high == end if end else 10.0 < high < 1e3


class Clock:
    time = 0.0

    def __call__(self):
        return self.time


def faster_than_the_scale(speeds, density, clock, seconds, fps=60):
    """The share of particles in the window with these speeds that are beyond the end of the scale, after every frame."""
    store, mode, shares = crowd(), MODES["speed"], []
    store.vel[:store.num_active] = 0.0
    store.vel[:store.num_active, 0] = speeds
    counts, sums = KERNELS.splat_view(store.pos, store.num_active, WINDOW).clone(), KERNELS.splat_sums(store, WINDOW, mode.sums)
    sums = sums.clone()
    for _ in range(round(seconds * fps)):
        clock.time += 1.0 / fps
        density.draw(Picture(counts.clone(), WINDOW.scale, mode=mode, sums=sums.clone()), COLORS.get(0), ViewState())
        let_it_arrive()
        shares.append(float((speeds > 1.05 * density.scale.legend.high).float().mean()))
    return shares


def test_the_scale_of_a_speed_keeps_up_with_a_collision():
    """It took 1.2 s, and the whole collision had one colour. Afterwards it comes down as slowly as ever."""
    clock = Clock()
    density, spread = DensityPicture(clock), 0.5 + torch.rand(20_000, device=DEVICE)
    faster_than_the_scale(64.0 * spread, density, clock, 0.5)
    before = density.scale.legend.high
    assert 64.0 < before < 110.0
    shares = faster_than_the_scale(850.0 * spread, density, clock, 1.0)
    assert shares[0] > 0.9 and max(shares[12:]) <= 0.1
    top = density.scale.legend.high
    faster_than_the_scale(64.0 * spread, density, clock, 0.3)
    assert density.scale.legend.high > 0.25 * top


@pytest.mark.parametrize("key, quick", [("speed", True), ("spread", True), ("charge", False), ("direction", False)])
def test_which_scales_go_up_quickly(key, quick):
    density = DensityPicture()
    density._hue_scale(MODES[key], COLORS.get(0))
    follower = density._hue.end
    assert (follower._rise < 0.1) == quick and follower._time_constant == TIME_CONSTANT
    assert density.exposure._level._rise == TIME_CONSTANT


def test_atoms_at_rest_do_not_show_their_noise(make_engine):
    """The scale goes up quickly and comes down slowly: it must not swing with the last trembling of a crystal. One
    that has just been laid is not at rest: it shakes for a while."""
    engine, clock = make_engine(0, "nbody"), Clock()
    engine.set_potential("lennard_jones")
    add_disk(engine, engine.universe_w / 2, engine.universe_h / 2, 400.0)
    engine.friction = 3.0
    for _ in range(600):
        engine.step(1.0 / 120.0)
    engine.friction = 0.0
    session, view = make_session(engine), ViewState(color_by="speed")
    renderer, ends = MeshRenderer(engine.kernels, TEST_SETTINGS), []
    renderer._density = DensityPicture(clock)
    for _ in range(240):
        engine.step(1.0 / 120.0)
        clock.time += 1.0 / 60.0
        renderer._image(engine, session.camera, COLORS.get(0), view)
        let_it_arrive()
        ends.append(renderer.legend.high)
    ends = ends[60:]
    assert max(ends) < 1.15 * min(ends), (min(ends), max(ends))


# ---- the sums

@pytest.mark.parametrize("what", SUMS)
@pytest.mark.parametrize("stride", [1, 3])
def test_the_sums_agree_with_torch(what, stride):
    store = crowd()
    torch_store = K.TorchBackend().splat_sums(store, WINDOW, what, stride)
    sums = KERNELS.splat_sums(store, WINDOW, what, stride)
    assert sums.shape == (SUMS[what], WINDOW.width, WINDOW.height)
    torch.testing.assert_close(sums, torch_store, rtol=1e-4, atol=1e-2)
    if stride == 1:
        assert torch.equal(sums[-1].int(), KERNELS.splat_view(store.pos, store.num_active, WINDOW).int())


@pytest.mark.parametrize("what", SUMS)
def test_every_fourth_particle_gives_the_same_mean(what):
    store = crowd(200_000)
    whole, part = (KERNELS.splat_sums(store, WINDOW, what, stride).sum(dim=(1, 2)) for stride in (1, 4))
    torch.testing.assert_close(part[:-1] / part[-1], whole[:-1] / whole[-1], rtol=0.05, atol=0.0)


@pytest.mark.parametrize("backend", ["auto", "torch"])
def test_without_ties_nobody_is_in_a_body(backend):
    store, backend = crowd(), K.make_backend(DEVICE, backend)
    store.tie(False)
    sums = backend.splat_sums(store, WINDOW, "body")
    assert not sums[:2].any() and torch.equal(sums[2].int(), backend.splat_view(store.pos, store.num_active, WINDOW).int())


def test_large_scenes_are_sampled():
    assert [color_modes.stride(n) for n in (0, 1, 25_000_000, 25_000_001, 100_000_000)] == [1, 1, 1, 2, 4]


# ---- the hues

def blobs(first, second, charges=(1.0, -1.0)):
    """Two clouds beside each other with these velocities, and their mean colours in a mode."""
    torch.manual_seed(2)
    at = torch.rand((4000, 2), device=DEVICE) * 60.0
    left, right = at + torch.tensor([130.0, 100.0], device=DEVICE), at + torch.tensor([310.0, 100.0], device=DEVICE)
    velocity = torch.cat([torch.tensor(v, device=DEVICE).expand(4000, 2) for v in (first, second)])
    store = particles(torch.cat([left, right]), velocity, torch.tensor(charges, device=DEVICE).repeat_interleave(4000))

    def colors(key, window=WINDOW):
        image = to_linear(draw(MODES[key], store, window))
        return image[:window.width // 2].mean(dim=(0, 1)), image[window.width // 2:].mean(dim=(0, 1))
    return colors


@pytest.mark.parametrize("window", [WINDOW, ViewWindow(100.0, 50.0, 2.0, 640, 360)], ids=["out", "in"])
def test_opposite_directions_have_opposite_hues(window):
    right, left = blobs((100.0, 0.0), (-100.0, 0.0))("direction", window)
    assert right[0] > 1.5 * right[1] and left[1] > 1.5 * left[0]            # red to the right, green or cyan to the left


def test_the_directions_are_exact_on_average():
    """There are only 36 hues and 7 steps of freshness, but the mean over 4 x 4 cells knows finer ones."""
    for degrees, share in ((3.0, 0.31), (47.0, 0.55), (181.0, 0.9), (356.0, 0.12)):
        angle = torch.full((64, 32), math.radians(degrees), device=DEVICE)
        means = torch.stack((angle.cos(), angle.sin())) * share * color_modes.FULL_FLOW
        rows = MODES["direction"].row(means, 1.0)
        assert torch.equal(rows, rows.round()) and 0 <= float(rows.min()) and float(rows.max()) < 252
        fresh, hue = rows % color_modes.FRESHNESS, (rows // color_modes.FRESHNESS) * 360.0 / color_modes.ANGLES
        around = (hue - degrees + 180.0) % 360.0 - 180.0                    # 356 is next to 0
        assert abs(float(around.mean())) < 0.5
        assert float(fresh.mean()) / (color_modes.FRESHNESS - 1) == pytest.approx(share, abs=0.01)


@pytest.mark.parametrize("mode", [mode for mode in HUES if mode.even], ids=lambda mode: mode.key)
def test_few_shades_are_exact_on_average(mode):
    """A window takes 1,000 of the 64,512 shades in less memory. The mean over 4 x 4 cells knows all of them."""
    table = color_modes.shades(mode, COLORS.get(0))
    few = color_modes.few_shades(table)
    assert len(few) <= MOST and few[0] == table[0] and few[-1] == table[-1]
    for row, level in ((0.0, 0), (30.0, 9), (126.0, 77), (200.5, 180), (251.0, 255)):
        rows = torch.full((64, 32), row, device=DEVICE)
        number = color_modes.few_numbers(rows, torch.full((64, 32), level, dtype=torch.int32, device=DEVICE))
        assert 0 <= int(number.min()) and int(number.max()) < len(few)
        mean = (number // color_modes.FEW_LEVELS).float().mean() * (color_modes.HUES - 1) / (color_modes.FEW_HUES - 1)
        light = (number % color_modes.FEW_LEVELS).float().mean() * (color_modes.LEVELS - 1) / (color_modes.FEW_LEVELS - 1)
        assert abs(float(mean) - row) < 0.7 and abs(float(light) - level) < 0.5
        assert level or not unpack(few[number]).any()           # black stays black


@pytest.mark.parametrize("window", [WINDOW, ViewWindow(100.0, 50.0, 2.0, 640, 360)], ids=["out", "in"])
def test_opposite_charges_are_on_opposite_sides(window):
    plus, minus = blobs((0.0, 0.0), (0.0, 0.0))("charge", window)
    assert plus[0] > 2.0 * plus[2] and minus[2] > 2.0 * minus[0]            # orange and blue


def hue_of(body):
    """As a part of a turn."""
    return (body & BODIES) * GOLDEN % 65536 / 65536


def test_bodies_that_follow_each_other_are_far_apart():
    for body in (1, 2, 1000, BODIES, 1 << 29):
        for other in (body + 1, body + 2, body + 3):
            apart = abs(hue_of(body) - hue_of(other)) % 1.0
            assert min(apart, 1.0 - apart) > 0.1, (body, other)
    assert all(0 <= (body & BODIES) * GOLDEN < 2 ** 31 for body in (BODIES, (1 << 30) - 1))


@pytest.mark.parametrize("body", [1, 2, 7, 40_000, (1 << 30) - 1])
def test_a_body_has_the_colour_that_the_legend_has_for_it(body):
    """The mean over its pieces, however fast they fly apart. In linear light, and whatever the brightness is."""
    torch.manual_seed(9)
    size, corner = torch.tensor([[320.0, 180.0], [100.0, 50.0]], device=DEVICE)
    pos = torch.rand((100_000, 2), device=DEVICE) * size + corner
    store, picture = particles(pos, 90.0 * torch.randn_like(pos), body=body), DensityPicture()
    counts, sums = (KERNELS.splat_view(store.pos, store.num_active, WINDOW), KERNELS.splat_sums(store, WINDOW, "body"))
    image = picture.draw(Picture(counts, 1.0, mode=MODES["body"], sums=sums), COLORS.get(0), ViewState()).image()
    shown, bar = to_linear(unpack(image)).mean(dim=(0, 1)), to_linear(unpack(picture.scale.colors(3601)))
    wanted = bar[round(3600 * hue_of(body))]
    assert picture.scale.legend.scale == "bodies"
    assert (shown / shown.sum() - wanted / wanted.sum()).abs().max() < 0.06


def test_where_many_bodies_are_mixed_it_is_grey():
    """And so is who belongs to none."""
    torch.manual_seed(9)
    pos = torch.rand((1_500_000, 2), device=DEVICE) * torch.tensor([320.0, 180.0], device=DEVICE) + 75.0
    for body, grey in ((torch.randint(1, 500, (len(pos),), device=DEVICE), True), (0, True), (5, False)):
        image = to_linear(draw(MODES["body"], particles(pos, torch.zeros_like(pos), body=body)))[30:-30, 30:-30].mean(dim=(0, 1))
        assert (1.0 - float(image.min() / image.max()) < 0.25) == grey, (body, image)


def test_fast_and_slow_particles_differ_and_so_do_calm_and_agitated_ones():
    fast, slow = blobs((300.0, 0.0), (30.0, 0.0))("speed")
    assert float((fast / fast.sum() - slow / slow.sum()).abs().max()) > 0.2 and fast @ LUMINANCE > 1.5 * (slow @ LUMINANCE)
    torch.manual_seed(3)
    size, corner = torch.tensor([[320.0, 180.0], [100.0, 50.0]], device=DEVICE)
    pos = torch.rand((20_000, 2), device=DEVICE) * size + corner
    vel = torch.randn((20_000, 2), device=DEVICE) * torch.where(pos[:, :1] < 260.0, 100.0, 10.0) + 500.0
    image = to_linear(draw(MODES["spread"], particles(pos, vel)))
    hot, cold = image[:70].mean(dim=(0, 1)), image[90:].mean(dim=(0, 1))
    assert float((hot / hot.sum() - cold / cold.sum()).abs().max()) > 0.2 and hot @ LUMINANCE > 1.2 * (cold @ LUMINANCE)


@pytest.mark.parametrize("zoom", [1.0, 2.6, 7.3, 1e4])
def test_calm_and_agitated_places_stay_where_they_are_at_any_zoom(zoom):
    """The means of the spread are over larger cells. 2.6: as many fit across the window as if they were a little smaller,
    which once moved the hues and left the top of the picture without any."""
    window = ViewWindow(0.0, 0.0, zoom, 384, 216)
    cell = color_modes.crowd_cell(MODES["spread"], window, 1200, 384.0 * 216.0)
    cells = color_modes.crowd_window(window, cell)
    assert cells.width * cell >= 384 and cells.height * cell >= 216 and cell <= 384
    rows = torch.arange(cells.width, device=DEVICE, dtype=torch.float32)[:, None].expand(-1, cells.height)
    picture = _enlarged(rows, cell, 384, 216)
    assert picture.shape == (384, 216)
    at = torch.arange(384, device=DEVICE)
    wanted = ((at + 0.5) / cell - 0.5).clamp(0.0, cells.width - 1.0)
    torch.testing.assert_close(picture[:, 200], wanted, atol=1e-3, rtol=1e-4)


@pytest.mark.parametrize("mode", HUES, ids=lambda mode: mode.key)
@pytest.mark.parametrize("palette", range(len(PALETTES)), ids=[palette.name for palette in PALETTES])
def test_the_brightness_is_that_of_the_density(mode, palette):
    """Every hue while it is dark, times the emphasis of the mode; and black stays black. More is always brighter, up to what the
    hue can have with WHITEST of white in it. Grey does not get as much as it could: it would outshine the others."""
    y = to_linear(unpack(color_modes.shades(mode, COLORS.get(palette)).view(-1, color_modes.LEVELS))) @ LUMINANCE
    gain = torch.linspace(1.0, 1.0 + mode.emphasis, len(y), device=DEVICE)[:, None]
    wanted = 1.0 - (1.0 - to_linear(torch.arange(256, device=DEVICE) / 255.0)) ** gain
    hue = color_modes.pure_hues(mode, COLORS.get(palette))
    own = (hue @ LUMINANCE)[:, None]
    assert float(torch.where(wanted <= 0.02, (y - wanted).abs(), 0.0).max()) < 0.005 and float(y[:, 0].max()) == 0.0
    assert float(y.diff(dim=1).min()) > -0.006                          # as far as 8 bits can tell
    most, pure = own + color_modes.WHITEST * (1.0 - own), hue.amin(dim=1) < 0.005
    assert int(pure.sum()) > 20
    torch.testing.assert_close(y[pure, -1:], most[pure], atol=0.02, rtol=0.0)
    grey = hue.amin(dim=1) > 0.5
    assert not grey.any() or float(y[grey].max()) < float(y[pure].max())


@pytest.mark.parametrize("palette", range(len(PALETTES)), ids=[palette.name for palette in PALETTES])
@pytest.mark.parametrize("mode", [mode for mode in HUES if not mode.fixed], ids=lambda mode: mode.key)
def test_the_samples_of_the_palettes_are_what_the_mode_shows(mode, palette):
    sample, legend = color_modes.samples(mode)[palette], color_modes.shades(mode, COLORS.get(palette))
    rows = mode.bar(torch.linspace(0.0, 1.0, 256, device=DEVICE)).round().long()
    assert sample.shape == (256, 3) and sample.dtype == np.uint8 and color_modes.samples(mode)[palette] is sample
    shown = unpack(legend[rows * color_modes.LEVELS + color_modes.BAR_LEVEL]) * 255.0
    assert abs(torch.tensor(sample, device=DEVICE) - shown).max() <= 1.5                # one is made by the CPU
    assert all(a is b.ramp for a, b in zip(color_modes.samples(MODES["density"]), PALETTES, strict=True))


@pytest.mark.parametrize("key", ["speed", "direction", "spread", "charge"])
def test_the_densest_places_keep_their_colour(key):
    """The brightest hundredth of a disk whose core holds thousands per pixel. It turns about
    a point beside the core, where the directions would not agree. It was pale pink, whatever the hue."""
    torch.manual_seed(4)
    n, middle = 2_000_000, torch.tensor([260.0, 140.0], device=DEVICE)
    offset = torch.randn((n, 2), device=DEVICE) * (torch.rand((n, 1), device=DEVICE) * 60.0)
    velocity = torch.stack((-offset[:, 1], offset[:, 0] + 40.0), dim=1) + torch.randn((n, 2), device=DEVICE)
    charge = torch.where(offset[:, 0] > 0.0, 1.0, -1.0)
    image = draw(MODES[key], particles(offset + middle, velocity, charge), ViewWindow(100.0, 50.0, 2.0, 640, 360)).view(-1, 3)
    light = to_linear(image) @ LUMINANCE
    bright = image[light >= light[light > 0.0].quantile(0.99)]
    assert float((1.0 - bright.amin(dim=1) / bright.amax(dim=1)).mean()) >= 0.7


def test_the_charge_of_a_mixture_is_a_mean_over_more():
    """There is only chance to be seen in it. Where one sign is alone, nothing is blurred."""
    torch.manual_seed(6)
    size, corner = torch.tensor([[320.0, 180.0], [100.0, 50.0]], device=DEVICE)
    pos = torch.rand((300_000, 2), device=DEVICE) * size + corner
    mixed = torch.where(torch.rand(len(pos), device=DEVICE) < 0.5, 1.0, -1.0)
    charge = torch.where(pos[:, 0] < 260.0, mixed, 1.0)
    window = ViewWindow(100.0, 50.0, 2.0, 640, 360)
    sums = KERNELS.splat_sums(particles(pos, torch.zeros_like(pos), charge), color_modes.crowd_window(window, 6), "charge")
    near, wide = _means(sums, 1)[0], _means(sums, 1 + MODES["charge"].wider)[0]
    assert float(wide[5:45, 5:-5].std()) < 0.5 * float(near[5:45, 5:-5].std())
    shown = torch.lerp(wide, near, near.abs())
    assert torch.equal(shown[60:-1, 1:-1], near[60:-1, 1:-1]) and float(shown[60:-1, 1:-1].min()) == 1.0


def saturation(image, block=16):
    """Of the mean colours of the lit blocks of an sRGB picture, in linear light."""
    means = torch.nn.functional.avg_pool2d(to_linear(image).permute(2, 0, 1)[None], block)[0]
    means = means[:, means.amax(dim=0) > 0.01]
    return 1.0 - means.amin(dim=0) / means.amax(dim=0)


@pytest.mark.parametrize("key", ["speed", "direction", "charge"])
@pytest.mark.parametrize("scale, core", [(0.5, 0.0), (0.5, 0.7), (2.0, 0.0)], ids=["even", "with a core", "from near by"])
def test_a_million_particles_have_a_hue(key, scale, core):
    """Also in a dense core, which used to be white, and with as many charges of both signs, which used to be grey. A disk
    that turns."""
    torch.manual_seed(4)
    n, middle = 60_000, torch.tensor([260.0, 140.0], device=DEVICE)         # of the 320 x 180 world units in the window
    offset = (torch.rand((n, 2), device=DEVICE) - 0.5) * torch.tensor([400.0, 260.0], device=DEVICE)
    dense = int(core * n)
    offset[:dense] = torch.randn((dense, 2), device=DEVICE) * 12.0
    velocity = torch.stack((-offset[:, 1], offset[:, 0]), dim=1) + torch.randn((n, 2), device=DEVICE) * 5.0
    charge = torch.where(torch.rand(n, device=DEVICE) < 0.5, 1.0, -1.0)
    window = ViewWindow(100.0, 50.0, scale, round(320 * scale), round(180 * scale))
    image = draw(MODES[key], particles(offset + middle, velocity, charge), window)
    assert float(saturation(image).median()) >= 0.3


def test_the_scale_of_the_charge_follows_what_there_is():
    """Each sign on a side of its own: it ends at 1. As many of both everywhere: at what is left over by chance, and the
    legend says so."""
    ends = []
    for apart in (True, False):
        torch.manual_seed(5)
        charge = torch.tensor([1.0, -1.0], device=DEVICE).repeat_interleave(20_000)
        pos = torch.rand((40_000, 2), device=DEVICE) * torch.tensor([160.0, 180.0], device=DEVICE) + 50.0
        pos[:, 0] += torch.where(charge > 0.0, 50.0, 210.0)
        if not apart:
            charge = charge[torch.randperm(40_000, device=DEVICE)]
        store = particles(pos, torch.zeros_like(pos), charge)
        mode, picture = MODES["charge"], DensityPicture()
        cell = color_modes.crowd_cell(mode, WINDOW, 10 ** 6, 320.0 * 180.0)
        sums = KERNELS.splat_sums(store, color_modes.crowd_window(WINDOW, cell), "charge")
        counts = KERNELS.splat_view(store.pos, store.num_active, WINDOW)
        picture.draw(Picture(counts, WINDOW.scale, mode=mode, sums=sums, crowd_cell=cell), COLORS.get(0), ViewState())
        legend = picture.scale.legend
        assert legend.low == -legend.high
        ends.append(legend.high)
    assert ends[0] == pytest.approx(1.0, abs=0.01) and ends[1] < 0.3


def test_dots_of_few_particles_and_large_ones_keep_their_sign():
    """From near by, or in a scene of few, a dot is the neighbourhood of its own."""
    charge, spread = MODES["charge"], MODES["spread"]
    assert [color_modes.crowd_cell(charge, WINDOW, 10 ** 6, 1e6, dot, cell)
            for dot, cell in ((0.7, 1), (1.99, 1), (2.0, 1), (0.7, 2), (0.0, 4), (16.0, 4))] == [6, 6, 0, 3, 2, 0]
    assert color_modes.crowd_cell(charge, WINDOW, 200_000, 1e6, point_size(200_000)) == 0
    assert color_modes.crowd_cell(spread, WINDOW, 10 ** 9, 1e6, 16.0) == 1
    assert color_modes.crowd_cell(MODES["speed"], WINDOW, 10 ** 6, 1e6) == 0


@pytest.mark.parametrize("mode", HUES, ids=lambda mode: mode.key)
def test_nothing_is_lit_where_nothing_is(mode):
    store = crowd(500)
    lit, there = draw(mode, store).amax(dim=2) > 0.0, KERNELS.splat_view(store.pos, store.num_active, WINDOW) > 0
    assert torch.equal(lit, there)


@pytest.mark.parametrize("mode", HUES, ids=lambda mode: mode.key)
def test_cells_without_a_sampled_particle_have_a_hue(mode):
    """The counts are those of all particles, the sums those of some."""
    counts = torch.ones((8, 8), dtype=torch.int32, device=DEVICE)
    sums = torch.zeros((SUMS[mode.sums], 8, 8), device=DEVICE)
    image = DensityPicture().draw(Picture(counts, 1.0, mode=mode, sums=sums), COLORS.get(0), ViewState()).image()
    assert (image & 0xFFFFFF).unique().numel() == 1 and int((image & 0xFFFFFF)[0, 0]) != 0


# ---- which one is shown

def shown(session):
    engine = session.engine
    return color_modes.in_use(session.view.color_by, engine.potential, engine.solver.has_field).key


@pytest.mark.parametrize("solver,usual", [("pm", "density"), ("nbody", "speed")])
def test_the_automatic_mode_follows_the_potential_both_ways(make_engine, solver, usual):
    session = make_session(make_engine(100, solver))
    seen = []
    for potential in ("gravity", "coulomb", "gravity", "lennard_jones", "coulomb", "lennard_jones"):
        choose_force(session, potential)
        seen.append(shown(session))
    # Atoms keep their distance: their density is the same everywhere
    assert seen == [usual, "charge", usual, "speed", "charge", "speed"] and session.view.color_by == "auto"


def test_a_picked_mode_stays_unless_it_makes_no_sense(make_engine):
    session = make_session(make_engine(100))
    commands.run(session, "color.charge")
    assert session.view.color_by == "auto"
    assert session.notices.current.text == "Show: charge: only with charges (Coulomb)"
    commands.run(session, "color.direction")
    for potential in ("coulomb", "gravity"):
        choose_force(session, potential)
        assert shown(session) == "direction"
    choose_force(session, "coulomb")
    commands.run(session, "color.charge")
    choose_force(session, "gravity")
    assert session.view.color_by == "auto" and session.notices.current.text == "Colours show the density (automatic)"


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_only_springs_have_blobs(make_engine, solver):
    session = make_session(make_engine(100, solver))
    session.view.color_by = "body"
    for potential in ("gravity", "lennard_jones", "springs", "coulomb"):
        session.engine.set_potential(potential)
        assert (shown(session) == "body") == (potential == "springs")
    session.engine.set_potential("springs")
    assert commands.COMMANDS["color.body"].enabled(session) and not commands.COMMANDS["color.charge"].enabled(session)
    assert not commands.COMMANDS["palette_next"].enabled(session)
    session.view.color_by = "auto"
    assert shown(session) == "speed"
    refusals = [commands.COMMANDS[f"color.{key}"].refusal for key in ("body", "charge")]
    assert refusals == ["Only with springs", commands.CHARGES_ONLY]


@pytest.mark.parametrize("potential", ["gravity", "coulomb"])
@pytest.mark.parametrize("key", [*(key for key, mode in MODES.items() if not mode.only_near), "potential"])
def test_the_palettes_are_off_where_they_change_nothing(make_engine, potential, key):
    """And only there. With the directions and the charges it only makes sparse places a little brighter or darker, and in a
    potential of two signs not even that."""
    if key == "charge" and potential != "coulomb":
        pytest.skip("there are no charges")
    session = make_session(make_engine(500))
    engine, view = session.engine, session.view
    engine.set_potential(potential)
    engine.step(1e-4)
    view.color_by, view.show_potential = (key, False) if key != "potential" else ("auto", True)
    ice = [palette.name for palette in PALETTES].index("Ice")
    ember, other = (MeshRenderer(engine.kernels, TEST_SETTINGS)._image(engine, session.camera, COLORS.get(i), view)
                    for i in (0, ice))
    ember, other = (torch.stack([image >> shift & 0xFF for shift in (0, 8, 16)]) for image in (ember, other))
    lit = ember.amax(dim=0) > 8
    changes = float((ember - other).abs().amax(dim=0)[lit].float().mean()) > 25.0       # of 255
    assert changes == commands.COMMANDS["palette_next"].enabled(session)
    commands.run(session, "palette_next")
    assert (session.view.palette != 0) == changes
    assert changes or session.notices.current.text.startswith("Next colours: these colours are fixed: ")


def test_the_key_goes_through_what_there_is(make_engine):
    session = make_session(make_engine(100))
    session.view.show_potential = True

    def around():
        """Once around, from the automatic colours."""
        seen, there = [], [key for key in ("auto", *MODES) if commands.COMMANDS[f"color.{key}"].enabled(session)]
        for _ in there:
            commands.run(session, "color_by_next")
            seen.append(session.view.color_by)
        assert seen == [*there[1:], "auto"]
        return seen
    seen = around()
    assert {"density", "speed", "direction", "spread", "auto"} <= set(seen) and "charge" not in seen
    assert not session.view.show_potential
    for potential, more in ("coulomb", "charge"), ("springs", "body"):
        choose_force(session, potential)
        assert more in around()


@pytest.mark.parametrize("point", [0, 6.0], ids=["pixels", "dots"])
@pytest.mark.parametrize("key", MODES)
def test_the_picture_is_the_same_whoever_counts(make_engine, monkeypatch, key, point):
    """Without counts from the step, the sums of a mode serve as such: the particles are not counted twice."""
    engine, images, splats = make_engine(500, "nbody"), [], []
    camera = SimulationCamera(TEST_SETTINGS.width, TEST_SETTINGS.height, engine.universe_w, engine.universe_h)
    splat = engine.kernels.splat_view
    monkeypatch.setattr(engine.kernels, "splat_view", lambda *args: splats.append(1) or splat(*args))
    for given in (True, False):
        renderer = MeshRenderer(engine.kernels, TEST_SETTINGS)
        counts = splat(engine.pos, engine.num_active, renderer.window(camera)).clone() if given else None
        images.append(renderer._density_image(counts, engine, camera, COLORS.get(0),
                                              ViewState(color_by=key, dot_size=point)).image())
    # Not equal: the order in which the GPU adds up velocities is another every time, and so is the rounding
    assert float((images[0] != images[1]).float().mean()) < 1e-3
    assert len(splats) == (key in ("density", "spread"))


@pytest.mark.parametrize("point", [0.0, 0.7], ids=["pixels", "dots"])
@pytest.mark.parametrize("key", ["speed", "direction", "charge", "body"])
def test_the_number_among_the_sums_serves_as_counts(key, point):
    """They are blurred together, which saves a blur, and the picture is the same as with counts of their own."""
    store, mode, images = crowd(), MODES[key], []
    sums = KERNELS.splat_sums(store, WINDOW, mode.sums).clone()
    for counts in (KERNELS.splat_view(store.pos, store.num_active, WINDOW), None):
        picture = Picture(counts, 1.0, point=point, mode=mode, sums=sums.clone())
        images.append(DensityPicture().draw(picture, COLORS.get(0), ViewState()).image())
    assert float((images[0] != images[1]).float().mean()) < 1e-3        # not equal: see above


def test_a_potential_without_a_field_or_charges_is_drawn_in_every_mode(make_engine):
    """The renderer draws whatever the view says, also a mode that makes no sense."""
    engine = make_engine(500, "nbody")
    renderer = MeshRenderer(engine.kernels, TEST_SETTINGS)
    camera = SimulationCamera(TEST_SETTINGS.width, TEST_SETTINGS.height, engine.universe_w, engine.universe_h)
    counts = engine.kernels.splat_view(engine.pos, engine.num_active, renderer.window(camera)).clone()
    for key in ("auto", *MODES):
        view = ViewState(color_by=key, dot_size=0)
        image = renderer._density_image(counts.clone(), engine, camera, COLORS.get(0), view).image()
        assert torch.equal((image & 0xFFFFFF) != 0, counts > 0), key


def test_a_grey_palette_borrows_hues():
    """Silver showed nothing of the speed."""
    names = COLORS.names
    for name in names:
        hues = MODES["speed"].hues(COLORS.get(names.index(name)))
        apart = ((hues.amax(dim=1) - hues.amin(dim=1)) / hues.amax(dim=1)).max()
        assert apart > 0.5, name
    silver, dusk = (MODES["speed"].hues(COLORS.get(names.index(name))) for name in ("Silver", "Dusk"))
    assert torch.equal(silver, dusk)
