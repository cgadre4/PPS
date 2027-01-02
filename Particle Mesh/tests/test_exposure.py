"""The automatic exposure: what it measures, when it jumps, and that a collapse makes the picture neither flicker nor pulse."""
import math

import pytest
import torch

from particle_mesh.physics.snapshots import restore, snapshot
from particle_mesh.render import tone
from particle_mesh.render.density import DensityPicture, Picture, scatter
from particle_mesh.render.exposure import MIN_CHANGE, AutoExposure, Measured, _bright
from particle_mesh.render.follow import EVERY, Follower
from particle_mesh.render.palettes import Palettes
from particle_mesh.view_state import ViewState, ViewWindow
from support import DEVICE, VIEW, add_disk
from test_tone import brightness

FRAME = 1.0 / 60.0


class Clock:
    def __init__(self):
        self.time = 0.0

    def __call__(self):
        return self.time


@pytest.fixture
def clock():
    return Clock()


def picture(value, lit=1.0, size=400):
    """Counts of `value` in the part `lit` of the picture."""
    out = torch.zeros((size, size), dtype=torch.int32, device=DEVICE)
    out[:round(size * lit)] = value
    return out


def run(exposure, clock, counts, frames, **options):
    """`top` after each of these frames."""
    tops = []
    for _ in range(frames):
        clock.time += FRAME
        tops.append(exposure.follow(counts, Measured(1.0), **options))
        if DEVICE.type == "cuda":
            torch.cuda.synchronize()            # the readback has arrived by the next frame
    return tops


def test_what_is_measured():
    counts = picture(0)
    counts[:, :] = torch.arange(400, device=DEVICE)[:, None]
    assert float(_bright(counts, Measured(0.5))) == pytest.approx(0.5 * 398, abs=1.0)
    counts[:200] = 0                                            # empty cells do not count
    assert float(_bright(counts, Measured(1.0))) == pytest.approx(398, abs=3.0)
    assert float(_bright(picture(3), Measured(1.0, lit=5.0))) <= 5.0
    assert float(_bright(picture(0), Measured(1.0))) == 0.0


def test_the_first_picture_is_measured_at_once(clock):
    exposure = AutoExposure(clock)
    assert exposure.follow(picture(100), Measured(1.0)) == pytest.approx(100.0)


def test_it_follows_smoothly(clock):
    exposure = AutoExposure(clock)
    run(exposure, clock, picture(100), 3)
    tops = run(exposure, clock, picture(200), 120)
    octaves = [math.log2(b / a) for a, b in zip([100.0, *tops], tops, strict=False)]
    assert tops[EVERY - 1] < 110.0 and min(octaves) > -1e-9 and max(octaves) <= 2.0 * FRAME + MIN_CHANGE
    assert tops[-1] == pytest.approx(200.0, rel=0.1)
    # The further it is off, the faster it goes: 7 octaves in less than two seconds
    assert run(exposure, clock, picture(200 * 128), 110)[-1] == pytest.approx(200.0 * 128, rel=0.25)


def test_up_may_be_quicker_than_down(clock):
    """Follower's `rise`. Down it is the same with and without."""
    usual, quick = Follower(clock), Follower(clock, rise=0.03)

    def go(goal, frames):
        for _ in range(frames):
            clock.time += FRAME
            for follower in usual, quick:
                follower.follow(lambda: (torch.tensor([goal]), lambda values: values), wait=True)
        return usual.values[0], quick.values[0]
    assert go(4.0, 10) == (4.0, 4.0)
    slow, fast = go(8.0, 12)
    assert slow < 6.0 and fast == pytest.approx(8.0, abs=0.05)
    usual.values = quick.values = (8.0,)
    down = go(4.0, 30)
    assert down[0] == down[1] and 4.0 < down[0] < 7.5


def test_a_jump_takes_the_next_measurement(clock):
    exposure = AutoExposure(clock)
    run(exposure, clock, picture(100), 6)
    exposure.jump()
    assert run(exposure, clock, picture(0), 10)[-1] == pytest.approx(100.0)         # nothing to see: nothing changes
    tops = run(exposure, clock, picture(2000, lit=0.01), 3 + EVERY)
    assert tops[0] == pytest.approx(100.0) and tops[-1] == pytest.approx(2000.0)


def test_it_stays_where_it_is_when_it_is_off(clock):
    exposure = AutoExposure(clock)
    assert run(exposure, clock, picture(50), 1, active=False)[0] == pytest.approx(50.0)      # it has to be somewhere
    assert set(run(exposure, clock, picture(5000), 20, active=False)) == {exposure.top}
    assert run(exposure, clock, picture(5000), 100)[-1] > 1000.0


def test_thin_scenes_stay_thin(clock):
    assert run(AutoExposure(clock), clock, picture(1), 5)[-1] == tone.MIN_TOP


def test_a_new_scene_jumps(clock):
    """engine.scene_version tells it."""
    density, colors, view = DensityPicture(clock), Palettes(DEVICE).get(0), ViewState()
    for scene, count in ((0, 10), (0, 1000), (1, 1000)):
        for _ in range(4):
            density.draw(Picture(picture(count), 1.0, scene=scene), colors, view)
            if DEVICE.type == "cuda":
                torch.cuda.synchronize()
        assert (density.exposure.top > 900.0) == (scene == 1)       # no time passes, so it cannot have followed


@pytest.mark.parametrize("change", ["clear", "restart", "undo", "potential"])
def test_what_makes_a_new_scene(make_engine, change):
    eng = make_engine(100)
    before, saved = eng.scene_version, snapshot(eng)
    eng.step(1e-3)
    add_disk(eng, eng.universe_w / 2, eng.universe_h / 2, 100.0, count=100)
    assert eng.scene_version == before
    {"clear": eng.clear, "restart": eng.restart, "undo": lambda: restore(eng, saved),
     "potential": lambda: eng.set_potential("coulomb")}[change]()
    assert eng.scene_version > before


@pytest.mark.parametrize("mean", [1.0, 4.0, 30.0])
def test_chance_counts_the_same_at_every_scale(clock, mean):
    """Cells that cover more of the world average the chance out. The exposure of an even area must not depend on it."""
    torch.manual_seed(1)
    tops = []
    for scale in (1.0, 0.5, 0.25):
        counts = torch.poisson(torch.full((800, 800), mean / scale ** 2, device=DEVICE)).int()
        exposure = AutoExposure(clock)
        exposure.follow(counts, Measured(scale ** 2, scatter=scatter(scale)))
        tops.append(exposure.top)
    assert max(tops) / min(tops) < 1.2, tops


def test_a_collapse_neither_flickers_nor_pulses(make_engine, clock):
    """600 steps of the scene that the app starts with. Not of the rectangle, which gets darker by 8 % from one step to the
    next when it falls together, with a fixed exposure too."""
    eng = make_engine(500_000, start_scene="two_disks")
    density, colors, view = DensityPicture(clock), Palettes(DEVICE).get(0), ViewState()
    window = ViewWindow((eng.universe_w - VIEW.width) / 2, (eng.universe_h - VIEW.height) / 2, 1.0, VIEW.width, VIEW.height)
    light, tops = [], []
    for _ in range(600):
        counts = eng.step(1.0 / 120.0, window)
        if counts is None:
            counts = eng.kernels.splat_view(eng.pos, eng.num_active, window)
        clock.time += 1.0 / 120.0
        light.append(brightness(density.draw(Picture(counts, 1.0, scene=eng.scene_version), colors, view).image()).mean())
        tops.append(density.exposure.top)
    light = torch.stack(light).cpu()
    assert (light[1:] / light[:-1] - 1.0).abs().max() < 0.03
    assert max(tops) / min(tops) > 1.5                  # there was something to follow
    # Within a second, it does not go up and down again, or down and up, by more than 5 %
    seconds = light.unfold(0, 120, 10)
    middle = seconds[:, 60:61]
    for sign in (1.0, -1.0):
        ends = torch.maximum(sign * seconds[:, :1], sign * seconds[:, -1:])
        assert ((sign * middle - ends) / middle).max() < 0.05
