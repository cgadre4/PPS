"""The dots that stand for particles: as bright at every zoom, always to be seen, and the same with both solvers."""
from types import SimpleNamespace

import pytest
import torch

from particle_mesh.kernels.torch_impl import splat_view
from particle_mesh.render import footprint
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.density import DensityPicture, Picture
from particle_mesh.render.footprint import FEW, MAX_POINT, point_size, spread
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.view_state import ViewState
from support import DEVICE, TEST_SETTINGS
from test_tone import EACH_PALETTE, PALETTES, brightness

SIZE = 768


def drawn(positions, scale, top=None, point=0.0, palette=0):
    """The brightness of a picture of SIZE x SIZE render cells. top: the exposure; None: the picture's own."""
    picture = DensityPicture()
    if top is not None:
        picture.exposure = SimpleNamespace(follow=lambda *_: top, jump=lambda: None)
    counts = splat_view(positions, len(positions), 0.0, 0.0, scale, SIZE, SIZE)
    return brightness(picture.draw(Picture(counts, scale, point=point), PALETTES.get(palette), ViewState()).image())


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


@pytest.mark.parametrize("zoom", [1.0, 2.0, 9.0, 32.0])
@pytest.mark.parametrize("multiplier", [1, 2, 4])
@EACH_PALETTE
def test_a_lone_particle_can_be_seen(palette, multiplier, zoom):
    """Alone in the world, but in the exposure of a scene with dense places."""
    particle = torch.tensor([[200.4, 150.7]], device=DEVICE) / zoom
    light = drawn(particle, zoom / multiplier, 300.0, point_size(1) / multiplier, palette)
    assert (float(light.max()) + 0.05) / 0.05 >= 3.0
    assert light[200 // multiplier, 150 // multiplier] == light.max()


def test_dots_shrink_with_the_number_of_particles():
    assert point_size(0) == point_size(1) == point_size(FEW) == MAX_POINT
    assert [point_size(n) for n in (500_000, 10 ** 6, 1_550_000, 1_600_000, 10 ** 8)] == [1.3, 0.7, 0.3, 0.0, 0.0]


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
    many = SimpleNamespace(num_active=10 ** 7, live_count=10 ** 7, scene_version=0, potential=eng.potential, solver=eng.solver)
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
    eng.remove_particles(eng.universe_w / 2 + 300.0, eng.universe_h / 2, eng.universe_w / 2)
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
    points = []
    monkeypatch.setattr(footprint, "spread", lambda counts, scale, point, *_: points.append(point) or (counts.float(), 1.0))
    for many in (False, True):
        if many:
            monkeypatch.setattr("particle_mesh.render.mesh_renderer.FEW_ATOMS", 50)
        renderer._density_image(None, eng, camera, PALETTES.get(0), ViewState(auto_exposure=False))
    assert points == [pytest.approx(max(MAX_POINT, 0.15 * 40.0 * zoom)), MAX_POINT]
