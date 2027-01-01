"""The potential view: which part of the colours is used, how the range follows, and the contour lines."""
import pytest
import torch

from particle_mesh.physics.registry import POTENTIALS
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.palettes import Palettes
from particle_mesh.render.potential import CONTOURS, LINE_LIGHT, PotentialPicture, _signed_ends
from particle_mesh.render.viewport import cells_within
from particle_mesh.view_state import ViewState, ViewWindow
from support import DEVICE, TEST_SETTINGS
from test_exposure import Clock
from test_tone import brightness, unpack

COLORS = Palettes(DEVICE).get(0)
WHITE = torch.full((256, 3), 255.0, device=DEVICE)      # a palette in which only the lines are to be seen


def slope(width=480, height=80, low=-300.0, high=-100.0):
    """A potential that rises evenly from left to right."""
    return torch.linspace(low, high, width, device=DEVICE)[:, None].expand(width, height).clone()


def test_deep_wells_are_bright():
    y = brightness(PotentialPicture().draw(slope(), COLORS).image())[:, 40]
    assert y[:3].min() > 0.9 and y[-4:].max() < 0.02
    between_lines = [round(5 + (line + 0.5) * 470 / CONTOURS) for line in range(CONTOURS)]
    assert (y[between_lines].diff() < 0.0).all()


@pytest.mark.parametrize("cell", [1, 4])
@pytest.mark.parametrize("width", [480, 1900])
def test_contours_are_as_wide_on_any_slope(cell, width):
    """What a line takes from the light along a row adds up to its width: 1.5 screen pixels."""
    y = brightness(PotentialPicture().draw(slope(width), WHITE, cell=cell).image())[:, 40]
    lines = (1.0 - y[1:-1]).sum() / (1.0 - LINE_LIGHT)
    assert float(lines) == pytest.approx((CONTOURS + 1) * 1.5 / cell, rel=0.25)
    assert ((1.0 - y[1:-1]) > 0.05).sum() < 5 * (CONTOURS + 1)


def test_lines_that_would_touch_are_left_out():
    cliff = slope(480)
    cliff[:200], cliff[210:] = -300.0, -100.0
    cliff[200:210] = torch.linspace(-300.0, -100.0, 10, device=DEVICE)[:, None]
    y = brightness(PotentialPicture().draw(cliff, WHITE).image())[202:208, 40]
    assert y.min() > 0.999


def test_charges_have_a_dark_middle_and_two_hues():
    image = unpack(PotentialPicture().draw(slope(low=-50.0, high=100.0), COLORS, signed=True).image())[:, 40]
    red, blue = image[:, 0], image[:, 2]
    assert image[158:163].max() < 0.2                           # zero, a third of the way
    assert (red[-8:] > blue[-8:]).all() and (blue[4:12] > red[4:12]).all()
    assert image[-8:].mean() > image[4:12].mean()               # -50 is half as far from zero as 100


def test_charges_on_one_side_of_zero_use_all_of_it():
    assert _signed_ends(-50.0, 100.0) == (-100.0, 100.0) and _signed_ends(0.0, 100.0) == (-100.0, 100.0)
    assert _signed_ends(80.0, 100.0) == (60.0, 100.0) and _signed_ends(-100.0, -80.0) == (-100.0, -60.0)
    for low, high in ((80.0, 100.0), (-80.0, -100.0)):
        image = unpack(PotentialPicture().draw(slope(low=low, high=high), COLORS, signed=True).image())[:, 40]
        red, blue = image[:, 0], image[:, 2]
        assert (red >= blue - 0.05).all() if low > 0.0 else (blue >= red - 0.05).all()
        assert image[:4].max() < 0.2 and image[-4:].max() > 0.8


def test_the_range_follows_and_can_be_locked():
    picture = PotentialPicture(clock := Clock())

    def ends(low, automatic=True, scene=0, frames=1):
        for _ in range(frames):
            clock.time += 1.0 / 60.0
            picture.draw(slope(low=low), COLORS, automatic=automatic, scene=scene)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
        return picture.range.values
    assert ends(-300.0) == pytest.approx((-298.0, -102.0), abs=1.5)
    assert ends(-900.0, automatic=False, frames=10) == pytest.approx((-298.0, -102.0), abs=1.5)
    assert -800.0 < ends(-900.0, frames=6)[0] < -300.0          # on its way
    assert ends(-900.0, frames=120) == pytest.approx((-892.0, -108.0), abs=8.0)
    assert ends(-300.0, scene=1, frames=3) == pytest.approx((-298.0, -102.0), abs=1.5)          # another scene: at once


def test_without_a_potential_it_is_black():
    picture = PotentialPicture()
    assert int((picture.draw(torch.zeros((80, 60), device=DEVICE), COLORS).image() & 0xFFFFFF).max()) == 0
    assert picture.draw(torch.zeros((0, 0), device=DEVICE), COLORS).image().shape == (0, 0)


def test_which_cells_are_on_the_mesh():
    assert cells_within(ViewWindow(10.0, 10.0, 1.0, 50, 40), 0.0, 0.0, 100.0, 100.0) == (slice(0, 50), slice(0, 40))
    assert cells_within(ViewWindow(-10.0, 80.0, 0.5, 50, 40), 0.0, 0.0, 60.0, 100.0) == (slice(5, 35), slice(0, 10))
    assert cells_within(ViewWindow(200.0, 0.0, 1.0, 50, 40), 0.0, 0.0, 100.0, 100.0) == (slice(0, 0), slice(0, 0))


def _renderer(engine):
    return MeshRenderer(engine.kernels, TEST_SETTINGS), SimulationCamera(TEST_SETTINGS.width, TEST_SETTINGS.height,
                                                                         engine.universe_w, engine.universe_h)


@pytest.mark.parametrize("potential", POTENTIALS)
def test_the_colours_fit_every_potential(make_engine, potential):
    """Less than 5 % is cut off, and at least half of the colours are used, at the start and later: just half of them for
    charges, if all of the picture is on one side of zero."""
    engine = make_engine(50_000, start_scene="two_disks")
    engine.set_potential(potential)
    engine.precompute_kernel()
    renderer, camera = _renderer(engine)
    renderer._potential = PotentialPicture(clock := Clock())
    window = camera.window(TEST_SETTINGS.width // 4, TEST_SETTINGS.height // 4, 4)
    x, y = cells_within(window, 0.0, 0.0, engine.universe_w, engine.universe_h)
    corner = round(camera.cam_x / 4.0), round(camera.cam_y / 4.0)           # the mesh has cells of 4 units
    for steps in (1, 60):
        for _ in range(steps):
            engine.step(1.0 / 120.0)
            clock.time += 1.0 / 120.0
            renderer._potential_image(engine, camera, COLORS, ViewState())
        low, high = renderer._potential.range.values
        if engine.potential.uses_charge:
            low, high = _signed_ends(low, high)
        shown = engine.solver.phi[corner[1]:corner[1] + y.stop, corner[0]:corner[0] + x.stop]
        at = ((shown - low) / (high - low)).reshape(-1).sort().values
        assert float(((at < 0.0) | (at > 1.0)).float().mean()) < 0.05
        first, last = (float(at.clamp(0.0, 1.0)[place]) for place in (len(at) // 100, -len(at) // 100))
        assert last - first >= 0.48             # what follows the picture is a little behind it


def test_beyond_the_mesh_it_is_black(make_engine):
    engine = make_engine(5000)
    engine.step(1e-3)
    renderer, camera = _renderer(engine)
    camera.cam_x = -100.0
    image = renderer._potential_image(engine, camera, COLORS, ViewState()).image() & 0xFFFFFF
    assert int(image[:100].max()) == 0 and int(image[100:].min()) > 0


@pytest.mark.parametrize("potential, signed", [("gravity", False), ("harmonic", False), ("coulomb", True),
                                               ("lennard_jones", True)])
def test_which_potentials_have_a_zero_that_means_something(make_engine, monkeypatch, potential, signed):
    """That of atoms is a little below zero nearly everywhere and far above it where they are. In the colours of wells
    almost all of it was white."""
    engine = make_engine(2000)
    engine.set_potential(potential)
    engine.step(1e-4)
    renderer, camera = _renderer(engine)
    seen = []
    draw = renderer._potential.draw
    monkeypatch.setattr(renderer._potential, "draw", lambda *args: seen.append(args[2]) or draw(*args))
    light = brightness(renderer._potential_image(engine, camera, COLORS, ViewState()).image())
    assert seen == [signed]
    if potential == "lennard_jones":
        assert float((light > 0.8).float().mean()) < 0.2
