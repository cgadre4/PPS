"""The blurred picture behind the cards."""
from types import SimpleNamespace

import pytest
import torch

from particle_mesh.app import has_glass
from particle_mesh.geometry import ViewSpec
from particle_mesh.render import window_shader as W
from particle_mesh.render.colormap import ALPHA, Indexed, pack
from particle_mesh.render.glass import EVERY, EVERY_MOVING, Glass
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.view_state import ViewState, ViewWindow
from support import DEVICE

HERE = ViewWindow(0.0, 0.0, 1.0, 640, 360)


def light(glass):
    """(w, h, 3) linear light."""
    s = glass.contiguous().view(torch.uint8).view(*glass.shape, 4)[..., :3].double() / 255.0
    return torch.where(s <= 0.04045, s / 12.92, ((s + 0.055) / 1.055) ** 2.4)


def halves(w, h):
    """Black on the left, a colour on the right."""
    image = torch.full((w, h), ALPHA, dtype=torch.int32, device=DEVICE)
    image[w // 2:] = 0x4080C0 + ALPHA
    return image


@pytest.mark.parametrize("size", [(640, 360, 1), (640, 360, 2), (640, 360, 4), (633, 355, 1), (633, 355, 4)])
def test_it_is_the_picture_but_soft(size):
    view = ViewSpec(*size)
    image = halves(view.width, view.height)
    glass = Glass(view).picture(image, HERE)
    assert glass.shape == W.glass_size(view.screen_w, view.screen_h)
    columns = light(glass).mean(1)
    assert light(glass).std(1).max() < 1e-3
    color = light(image[-1:, -1:])[0, 0]
    assert columns[0].max() == 0.0 and torch.allclose(columns[-1], color, atol=5e-3)
    share = (columns / color).mean(1)
    assert (share.diff() >= -1e-3).all()
    # From a tenth to nine tenths of the way it takes 2.6 standard deviations of 32 pixels
    width = ((share > 0.1) & (share < 0.9)).sum() * W.GLASS
    assert 48 <= width <= 112
    assert float((share > 0.5).sum()) * W.GLASS == pytest.approx(view.screen_w / 2, abs=W.GLASS)


def test_numbers_and_colors_look_the_same():
    generator = torch.Generator().manual_seed(1)
    colors = pack(torch.rand((300, 3), generator=generator) * 255.0).to(DEVICE)
    index = torch.randint(0, 300, (640, 360), generator=generator, dtype=torch.int32).to(DEVICE)
    view = ViewSpec(640, 360)
    index[:, 200] = 64512                                   # a mark: it counts as what has number 0
    glass = Glass(view).picture(Indexed(index, colors, colors[:1]), HERE)
    assert torch.equal(glass, Glass(view).picture(colors[torch.where(index < 300, index, 0)], HERE))


def test_scattered_points_keep_their_light():
    """One white pixel in 16 is as bright from afar as a grey with a 16th of its light, not of its number."""
    generator = torch.Generator().manual_seed(2)
    image = torch.where(torch.rand((640, 360), generator=generator) < 1 / 16, -1, ALPHA).int().to(DEVICE)
    assert float(light(Glass(ViewSpec(640, 360)).picture(image, HERE)).mean()) == pytest.approx(1 / 16, rel=0.05)


def test_when_it_is_made_again():
    glass = Glass(ViewSpec(640, 360))
    images = [torch.full((640, 360), ALPHA + 5 * k, dtype=torch.int32, device=DEVICE) for k in range(20)]
    frames = iter(images)

    def made(window, look="a"):
        """Whether this frame's picture is of this frame."""
        image = next(frames)
        return int(glass.picture(image, window, look)[0, 0]) == int(image[0, 0])
    assert [made(HERE) for _ in range(9)] == [True, False, False, False] * 2 + [True] and EVERY == 4
    assert made(HERE, "b")                                  # another scene, other colours
    assert [made(HERE._replace(cam_x=float(k)), "b") for k in range(1, 6)] == [False, True] * 2 + [False]
    assert EVERY_MOVING == 2


def test_a_slider_of_the_light_does_not_hurry_the_glass(make_engine):
    """It is made anew when the slider is let go, and in its usual rhythm while it moves."""
    engine = make_engine(0)
    renderer, view = MeshRenderer(engine.kernels, engine.settings), ViewState.from_settings(engine.settings)
    before = renderer._look(engine, None, view)
    renderer.changing = "exposure"
    held = renderer._look(engine, None, view)
    view.exposure += 1.0
    assert renderer._look(engine, None, view) == held != before
    renderer.changing = None
    assert renderer._look(engine, None, view) not in (held, before)
    renderer.changing = "friction"
    seen = renderer._look(engine, None, view)
    view.exposure += 1.0
    assert renderer._look(engine, None, view) != seen


def test_who_has_glass():
    def engine(device, has_field):
        return SimpleNamespace(device=torch.device(device), solver=SimpleNamespace(has_field=has_field))
    assert [has_glass("auto", engine(*which)) for which in (("cuda", True), ("cuda", False), ("xpu", True))] == [
        True, False, False]
    assert has_glass(True, engine("xpu", False)) is True and has_glass(False, engine("cuda", True)) is False
