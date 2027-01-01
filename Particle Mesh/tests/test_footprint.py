"""The dots that stand for particles: as bright at every zoom, always to be seen, and the same with both solvers."""
import math
from types import SimpleNamespace

import pytest
import torch

from particle_mesh.kernels.torch_impl import splat_view
from particle_mesh.render import footprint, tone
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.density import DensityPicture, Picture
from particle_mesh.render.footprint import (
    ACROSS,
    FEW,
    GROWTH,
    MAX_GROWN,
    MAX_POINT,
    MAX_SIGMA,
    SPREAD,
    STEP,
    SmallestDot,
    dot,
    edge,
    point_size,
    spread,
)
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.render.tone import SOFT
from particle_mesh.view_state import ViewState
from support import DEVICE, TEST_SETTINGS
from test_tone import EACH_PALETTE, PALETTES, brightness

SIZE = 768


def colored(counts, scale, top=None, point=0.0, palette=0, cell=1):
    """The brightness of a picture. top: the exposure; None: the picture's own."""
    picture = DensityPicture()
    if top is not None:
        picture.exposure = SimpleNamespace(follow=lambda *_: top, jump=lambda: None)
    return brightness(picture.draw(Picture(counts, scale, cell, point), PALETTES.get(palette), ViewState()).image())


def drawn(positions, scale, *args, **kwargs):
    """The same of SIZE x SIZE render cells with these particles."""
    return colored(splat_view(positions, len(positions), 0.0, 0.0, scale, SIZE, SIZE), scale, *args, **kwargs)


def strewn(count, side):
    """Particles at random in a square."""
    torch.manual_seed(1)
    return torch.rand((count, 2), device=DEVICE) * side


@pytest.mark.parametrize("top", [40.0, None], ids=["fixed", "automatic"])
@pytest.mark.parametrize("density", [1.0, 8.0])
def test_a_patch_is_as_bright_at_every_zoom(density, top):
    inside = slice(50, -50)         # those beyond the edge are missing
    means = []
    for zoom in (1.0, 1.5, 2.0, 4.0, 16.0, 32.0):
        side = SIZE / zoom
        light = drawn(strewn(int(density * side ** 2), side), zoom, top)
        means.append(float(light[inside, inside].mean()))
    assert means == pytest.approx([means[0]] * len(means), rel=0.10)


NOTCH = 1.2         # of the wheel


@pytest.mark.parametrize("count, density", [(200_000, 0.024), (1_000_000, 0.12), (1_600_000, 0.19)])
def test_zooming_does_not_darken_the_scene(count, density):
    """Thin scenes, whose dots are larger than what they stand for: zooming in used to spread their light until the default
    scene was 3.5 times darker. With the exposure of a scene that has dense places, held. density: as if the particles were
    spread over a 4K window."""
    torch.manual_seed(1)

    def light(zoom):
        counts = torch.poisson(torch.full((4, 3 * SIZE, 3 * SIZE), density / zoom ** 2, device=DEVICE)).int()
        return sum(float(colored(some, zoom, 30.0, point_size(count)).mean()) for some in counts) / len(counts)
    zooms = [NOTCH ** notch for notch in range(-4, 20)]
    lights = [light(zoom) for zoom in zooms]
    start = lights[zooms.index(1.0)]
    for zoom, before, after in zip(zooms[1:], lights, lights[1:], strict=False):
        assert after == pytest.approx(before, rel=0.10), f"the notch to {zoom:.2f}"
        if 1.0 < zoom <= 8.0:
            assert after == pytest.approx(start, rel=0.15), f"at {zoom:.2f}"


@pytest.mark.parametrize("multiplier", [1, 2, 4])
@pytest.mark.parametrize("count, density", [(200_000, 0.024), (400_000, 0.048), (1_000_000, 0.12)])
def test_an_exposure_of_its_own_does_not_darken_a_thin_scene(count, density, multiplier):
    """Where only single dots are in view, their bright middles are not what is dense: the exposure fell with every notch, until
    200,000 particles had a quarter of their light left at zoom 32."""
    torch.manual_seed(1)
    side = 4 * SIZE // multiplier

    def light(zoom):
        counts = torch.poisson(torch.full((side, side), density * (multiplier / zoom) ** 2, device=DEVICE)).int()
        return float(colored(counts, zoom / multiplier, None, point_size(count), cell=multiplier).mean())
    start = light(1.0)
    for zoom in (2.0, 4.0, 8.0, 16.0, 32.0):
        assert 1.0 / 1.5 <= light(zoom) / start <= 1.5, zoom


@pytest.mark.parametrize("zoom", [0.5, 1.0, 2.0, 4.0, 9.0, 32.0])
@pytest.mark.parametrize("count", [200_000, 400_000, 1_000_000])
def test_a_dot_gives_as_much_light_in_a_coarse_picture(count, zoom):
    def light(multiplier):
        counts = torch.zeros((960 // multiplier, 960 // multiplier), dtype=torch.int32, device=DEVICE)
        counts[480 // multiplier, 480 // multiplier] = 1
        return float(colored(counts, zoom / multiplier, 30.0, point_size(count), cell=multiplier).sum()) * multiplier ** 2
    fine = light(1)
    assert [light(2), light(4)] == pytest.approx([fine] * 2, rel=0.10)


def test_the_size_of_a_dot():
    assert dot(1.0, 0.0) == (pytest.approx(SPREAD), 1.0)                    # that shows the density and nothing else
    assert dot(4.0, 0.0) == (pytest.approx(4.0 * SPREAD), 16.0)
    sizes = [dot(zoom, 0.7)[0] for zoom in (0.5, 1.0, 2.0, 4.0, 10.0, 100.0)]
    assert sizes == pytest.approx([0.7, 0.7, 0.7 * 2.0 ** GROWTH, 0.7 * 4.0 ** GROWTH, 0.7 * 10.0 ** GROWTH, MAX_SIGMA],
                                  abs=STEP / 2 + 1e-9)
    assert dot(32.5, 2.0)[0] == dot(1000.0, 2.0)[0] == MAX_GROWN            # few particles grow longer
    assert dot(3.0, 2.0, 6.0)[0] == MAX_SIGMA and dot(0.5, 2.0, 6.0)[0] == pytest.approx(3.0)       # an atom
    # Few sizes while the zoom glides: their weights are kept
    assert len({dot(1.0 + step / 1000.0, 2.0)[0] for step in range(1000)}) <= 2.0 * (2.0 ** GROWTH - 1.0) / STEP + 2


@pytest.mark.parametrize("zoom", [1.0, 2.0, 9.0, 32.0])
@pytest.mark.parametrize("multiplier", [1, 2, 4])
@EACH_PALETTE
def test_a_lone_particle_can_be_seen(palette, multiplier, zoom):
    """Alone in the world, but in the exposure of a scene with dense places."""
    particle = torch.tensor([[200.4, 150.7]], device=DEVICE) / zoom
    light = drawn(particle, zoom / multiplier, 300.0, point_size(1), palette, multiplier)
    assert (float(light.max()) + 0.05) / 0.05 >= 3.0
    assert light[200 // multiplier, 150 // multiplier] == light.max()


def test_dots_shrink_with_the_number_of_particles():
    assert point_size(0) == point_size(1) == point_size(FEW) == MAX_POINT and point_size(200_000) == pytest.approx(1.15)
    assert [point_size(n) for n in (500_000, 10 ** 6, 1_550_000, 1_600_000, 10 ** 8)] == pytest.approx([0.9, 0.7, 0.3, 0.0, 0.0])


@pytest.mark.parametrize("point", [0.0, 0.7, MAX_POINT])
def test_a_dot_stays_as_it_is_once_it_does_not_grow(point):
    """It got brighter and brighter, until all of it was white: a square of 128 pixels at zoom 1000."""
    def dot_at(zoom):
        counts = torch.zeros((221, 221), dtype=torch.int32, device=DEVICE)
        counts[110, 110] = 1
        return spread(counts, zoom, point)
    widest = MAX_GROWN if point == MAX_POINT else MAX_SIGMA
    largest = next(zoom for zoom in range(1, 1000) if dot(float(zoom), point)[0] == widest)
    near, far = dot_at(1.02 * largest), dot_at(1000.0)
    assert torch.allclose(near[0], far[0], rtol=0.05, atol=0.0)
    density = 1000.0 ** 2 / (2.0 * math.pi * widest ** 2)                   # what the legend says of its middle
    assert float(far[0].amax()) / far[1] == pytest.approx(density, rel=0.01)
    # It is round: nothing at the edge of the square that the weights cover
    last = 110 + math.ceil(4.0 * widest)
    assert 0.0 <= float(far[0][last].amax()) < 1e-4 * float(far[0].amax())


@pytest.mark.parametrize("count", [50_000, 222_900, 400_000, 1_000_000, 1_580_000])
def test_a_few_more_particles_do_not_show(count):
    """No sudden switch from dots to pixels while one paints."""
    positions = strewn(int(count * 1.01), SIZE)
    before, after = (float(drawn(positions[:n], 1.0, point=point_size(n)).mean()) for n in (count, len(positions)))
    assert after == pytest.approx(before, rel=0.03)


def test_the_footprint_keeps_the_light_together():
    counts = torch.zeros((101, 91), dtype=torch.int32, device=DEVICE)
    counts[60, 40] = 3
    u, excess = spread(counts.clone(), 4.0, 0.0)
    assert excess == pytest.approx(1.0)
    assert int(u.argmax()) == 60 * 91 + 40
    assert torch.allclose(u, u.flip(0).roll(20, 0), atol=1e-5)      # round
    assert float(u.sum()) == pytest.approx(3 * 16.0, rel=0.05)      # each covers a world unit squared
    assert float(spread(counts.clone(), 1.0, 2.0)[0].max()) == pytest.approx(3 * 1.3, rel=0.01)
    wide = spread(counts.clone(), 100.0, 0.0)[0]                       # not as wide as the world unit any more
    assert float(wide.max()) >= 3.0


@pytest.mark.parametrize("scale", [1.0, 4.0])
def test_pictures_spread_together_are_what_they_are_alone(scale):
    torch.manual_seed(2)
    several = torch.rand((3, 70, 50), device=DEVICE)
    torch.testing.assert_close(spread(several, scale, 2.0)[0], torch.stack([spread(one, scale, 2.0)[0] for one in several]))


def test_a_scene_of_many_is_drawn_without_dots(make_engine, monkeypatch):
    """The default view does not pay for them."""
    eng = make_engine(1000)
    renderer = MeshRenderer(eng.kernels, TEST_SETTINGS)
    camera = SimulationCamera(TEST_SETTINGS.width, TEST_SETTINGS.height, eng.universe_w, eng.universe_h)
    colors, view = Palettes(DEVICE).get(0), ViewState(auto_exposure=False)
    counts = eng.kernels.splat_view(eng.pos, 1000, renderer.window(camera))
    many = SimpleNamespace(num_active=10 ** 7, live_count=10 ** 7, scene_version=0, potential=eng.potential,
                           force_params=eng.force_params, shows_field=True)
    calls = []
    monkeypatch.setattr(footprint, "spread", lambda counts, *_: calls.append(1) or (counts.float(), 1.0))
    renderer._density_image(counts.clone(), many, camera, colors, view)
    assert not calls
    renderer._density_image(counts.clone(), eng, camera, colors, view)
    assert calls


def test_erased_particles_have_no_say_in_the_size_of_a_dot(make_engine, monkeypatch):
    """While paused they keep their slots."""
    eng = make_engine(800_000)
    renderer = MeshRenderer(eng.kernels, TEST_SETTINGS)
    camera = SimulationCamera(TEST_SETTINGS.width, TEST_SETTINGS.height, eng.universe_w, eng.universe_h)
    points = []
    monkeypatch.setattr(footprint, "spread", lambda counts, scale, point, *_: points.append(point) or (counts.float(), 1.0))
    eng.editor.remove_particles(eng.universe_w / 2 + 300.0, eng.universe_h / 2, eng.universe_w / 2)
    left = int((eng.pos[:eng.num_active, 0] > 0.0).sum())
    while eng.live_count > left:
        eng.refresh(1e-3)
    eng.precompute_kernel()
    renderer._density_image(None, eng, camera, Palettes(DEVICE).get(0), ViewState(auto_exposure=False))
    assert points == [point_size(left)] and points[0] == MAX_POINT and left < FEW


def test_both_solvers_draw_a_particle_in_the_same_place(make_engine):
    images = []
    for solver in ("pm", "nbody"):
        eng = make_engine(500, solver)
        torch.manual_seed(2)
        eng.pos[:500] = torch.rand((500, 2), device=DEVICE) * 500.0 + eng.universe_w / 2
        renderer = MeshRenderer(eng.kernels, TEST_SETTINGS)
        camera = SimulationCamera(TEST_SETTINGS.width, TEST_SETTINGS.height, eng.universe_w, eng.universe_h)
        counts = eng.kernels.splat_view(eng.pos, 500, renderer.window(camera))
        images.append(renderer._density_image(counts, eng, camera, PALETTES.get(0), ViewState(color_by="density")).image())
    assert torch.equal(*images) and int((brightness(images[0]) > 0.1).sum()) > 500


@pytest.mark.parametrize("zoom", [0.5, 1.0, 3.0])
def test_atoms_fill_their_place(make_engine, monkeypatch, zoom):
    """With Lennard-Jones a dot is as large as the atom, but for scenes of so many that they would only be a blur."""
    eng = make_engine(100)
    eng.set_potential("lennard_jones")
    renderer = MeshRenderer(eng.kernels, TEST_SETTINGS)
    camera = SimulationCamera(TEST_SETTINGS.width, TEST_SETTINGS.height, eng.universe_w, eng.universe_h)
    camera.zoom_around_mouse(100.0, 100.0, zoom)
    dots = []
    monkeypatch.setattr(footprint, "spread", lambda counts, scale, point, cell, size:
                        dots.append((point, size)) or (counts.float(), 1.0))
    for few in (100, 50, 10):
        monkeypatch.setattr("particle_mesh.render.mesh_renderer.FEW_ATOMS", few)
        renderer._density_image(None, eng, camera, PALETTES.get(0), ViewState(auto_exposure=False))
    # Not from one to the other at once: a stroke would change them all
    assert dots == [(MAX_POINT, pytest.approx(0.22 * 40.0)), (MAX_POINT, pytest.approx(0.22 * 40.0 / 4.0)), (MAX_POINT, SPREAD)]


# ---------------------------------------------------------------------- the rim, and who says how large a dot is

def alone(point, zoom=1.0, multiplier=1, soft=False, monkeypatch=None):
    """The light of a single dot in the exposure of a scene with dense places, compared with that of a density of 1."""
    counts = torch.zeros((241, 241), dtype=torch.int32, device=DEVICE)
    counts[120, 120] = 1
    with monkeypatch.context() as patch:
        if soft:
            patch.setattr(footprint, "edge", lambda *_: SOFT)
        light = colored(counts, zoom / multiplier, 300.0, point, cell=multiplier)
    return light / brightness(tone.bar(PALETTES.get(0), tone.tone(300.0), 2))[0]


@pytest.mark.parametrize("multiplier", [1, 2, 4])
@pytest.mark.parametrize("point", [0.7, 1.15, MAX_POINT, 4.0])
@pytest.mark.parametrize("zoom", [1.0, 3.0, 20.0])
def test_a_dot_has_a_rim_and_keeps_its_light(monkeypatch, point, zoom, multiplier):
    """It no longer fades away over as many pixels as it is wide, and the picture is as bright as it was."""
    rim, faded = (alone(point, zoom, multiplier, soft, monkeypatch) for soft in (False, True))
    assert float(rim.sum()) == pytest.approx(float(faded.sum()), rel=0.10)
    top = min(float(rim.max()), 1.0)                            # less where a dot has to be fainter
    line = rim[120, 120:] / top
    assert int(((line > 0.1) & (line < 0.9)).sum()) <= 2
    if zoom == multiplier == 1 and point >= 1.0:                # as wide as the slider says
        assert 2.0 * math.sqrt(float((rim > 0.5).sum()) / math.pi) == pytest.approx(ACROSS * point, rel=0.10)


def test_the_picture_of_a_million_stays_as_it_was():
    """Their dots are too small for a rim."""
    assert edge(1.0, point_size(1_000_000)) == SOFT and edge(1.0, MAX_POINT).half < 0.25
    assert all(edge(zoom, point_size(1_000_000)) == SOFT for zoom in (0.2, 0.3, 0.5))      # one table of colours for them all
    assert edge(1.5, 0.0).half == 0.5 and edge(8.0, 0.0).half < 0.15        # seen from near by they are larger


def test_a_stroke_looks_alike_in_a_world_with_others():
    """Its dots were three times as wide among 200,000 particles as among a million, and it gave nearly ten times as much
    light. Now it is 1.6 and 2.9 times."""
    stroke = strewn(6000, SIZE)
    few, many = (float(drawn(stroke, 1.0, 30.0, point_size(n)).mean()) for n in (200_000, 1_000_000))
    assert few < 3.0 * many
    empty, some = (float(drawn(stroke, 1.0, 30.0, point_size(n)).mean()) for n in (6000, 200_000))
    assert empty < 2.1 * some


def test_the_smallest_dot_glides_while_one_paints():
    """A large stroke into an empty world: no frame shows all dots in another size than the one before."""
    now = [0.0]
    dots = SmallestDot(lambda: now[0])
    assert dots.follow(10_000, 1) == MAX_POINT
    sizes = []
    for _ in range(120):
        now[0] += 1.0 / 120.0
        sizes.append(dots.follow(1_000_000, 1))
    assert all(0.0 <= before - after <= STEP + 1e-9 for before, after in zip(sizes, sizes[1:], strict=False))
    assert sizes[10] > 1.0 and sizes[-20] == sizes[-1] == pytest.approx(point_size(1_000_000))
    assert dots.follow(10 ** 8, 2) == 0.0                       # another scene: at once
    for _ in range(90):
        now[0] += 1.0 / 120.0
        size = dots.follow(10_000, 2)
    assert size == pytest.approx(MAX_POINT, abs=STEP)


@pytest.mark.parametrize("dot_size,point", [(0.0, 0.0), (1.29, MAX_POINT), (1.3, 1.3 / 3.0), (6.0, 2.0), (12.0, 4.0)])
def test_the_slider_says_how_large_a_dot_is(make_engine, monkeypatch, dot_size, point):
    """Whatever the force is. At its lower end that is left to the number of particles and to the size of an atom."""
    eng = make_engine(100)
    eng.set_potential("lennard_jones")
    renderer, dots = MeshRenderer(eng.kernels, TEST_SETTINGS), []
    camera = SimulationCamera(TEST_SETTINGS.width, TEST_SETTINGS.height, eng.universe_w, eng.universe_h)
    camera.zoom_around_mouse(100.0, 100.0, 2.0)
    monkeypatch.setattr(footprint, "spread", lambda counts, scale, point, cell, size:
                        dots.append((point, size)) or (counts.float(), 1.0))
    renderer._density_image(None, eng, camera, PALETTES.get(0), ViewState(dot_size=dot_size))
    assert dots == [(pytest.approx(point), pytest.approx(0.22 * 40.0) if dot_size == 1.29 else SPREAD)]
