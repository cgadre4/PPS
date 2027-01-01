"""The shapes of a stamp, a stamp that is thrown, and the nozzle."""
import math

import pytest
import torch

from particle_mesh.physics import emitters
from particle_mesh.physics.emitters import SHAPES, Stream, Throw
from particle_mesh.ui.kit.icons import ICONS
from support import DEVICE

CENTRE, R = (900.0, 500.0), 120.0
COUNT = 50_000


def place(key, angle=0.0, count=COUNT, seed=0):
    """Positions in units of the radius, relative to the centre, in float64 on the host."""
    pos = SHAPES[key].place(count, CENTRE, R, angle, torch.Generator(DEVICE).manual_seed(seed), DEVICE)
    assert pos.shape == (count, 2) and pos.device.type == DEVICE.type
    return relative(pos) / R


def relative(pos):
    return pos.double().cpu() - torch.tensor(CENTRE, dtype=torch.float64)


def turned_back(pos, angle):
    c, s = math.cos(angle), math.sin(angle)
    return torch.stack((pos[:, 0] * c + pos[:, 1] * s, pos[:, 1] * c - pos[:, 0] * s), dim=1)


def assert_even(first, second):
    """Two numbers from 0 to 1 per particle: 20 x 20 cells of them should all hold equally many. chi^2 per degree of freedom
    is 1 on average then, with a standard deviation of 0.07."""
    cells = [(values * 20.0).long().clamp(0, 19) for values in (first, second)]
    counts = torch.bincount(cells[0] * 20 + cells[1], minlength=400).double()
    expected = len(first) / 400
    assert float(((counts - expected) ** 2 / expected).sum()) / 399 < 1.3


@pytest.mark.parametrize("key", SHAPES)
def test_a_row_of_the_table(key):
    shape = SHAPES[key]
    assert shape.key == key and 0 < len(shape.label) <= 20 and shape.help and shape.icon in ICONS
    for angle in (0.0, 0.7):
        assert float(place(key, angle).norm(dim=1).max()) <= 1.0 + 1e-5
    assert torch.equal(place(key), place(key)) and not torch.equal(place(key), place(key, seed=1))
    assert place(key, count=0).shape == (0, 2)
    assert shape.place(5, CENTRE, R, 0.0, None, DEVICE).shape == (5, 2)


@pytest.mark.parametrize("key", SHAPES)
def test_the_area_is_that_of_the_outline(key):
    """As seen by darts that are thrown at the square around it."""
    shape, pos = SHAPES[key], place(key)
    darts = torch.rand((200_000, 2), generator=torch.Generator().manual_seed(1), dtype=torch.float64) * 2.0 - 1.0
    if shape.turns:
        hits = (darts.norm(dim=1) <= 1.0) & (darts.norm(dim=1) >= shape.hole)
        assert float(pos.norm(dim=1).min()) >= shape.hole - 1e-5
    else:
        hits = (darts[:, 0].abs() <= emitters.half_length(shape.half_width)) & (darts[:, 1].abs() <= shape.half_width)
        assert float(pos[:, 1].abs().max()) <= shape.half_width + 1e-5
    assert 4.0 * float(hits.double().mean()) == pytest.approx(shape.area, rel=0.03)


@pytest.mark.parametrize("key", ["disk", "ring", "cloud"])
def test_round_shapes_are_evenly_filled(key):
    """Over the angle, and over the part of the particles that is nearer to the centre."""
    pos = place(key)
    squared = (pos ** 2).sum(dim=1)
    if key == "cloud":
        double_variance = 2.0 * emitters.CLOUD_SIGMA ** 2
        nearer = (1.0 - torch.exp(-squared / double_variance)) / (1.0 - math.exp(-1.0 / double_variance))
    else:
        hole = emitters.RING_HOLE ** 2 if key == "ring" else 0.0
        assert float(squared.min()) >= hole - 1e-5
        nearer = (squared - hole) / (1.0 - hole)
    assert_even(nearer, torch.atan2(pos[:, 1], pos[:, 0]) / (2.0 * math.pi) + 0.5)


@pytest.mark.parametrize("key,width", [("block", math.sqrt(0.5)), ("line", emitters.LINE_WIDTH)])
@pytest.mark.parametrize("angle", [0.0, 0.5, -2.0])
def test_bars_are_evenly_filled_and_turn(key, width, angle):
    along, across = turned_back(place(key, angle), angle).unbind(1)
    length = math.sqrt(1.0 - width ** 2)
    assert float(along.abs().max()) == pytest.approx(length, rel=1e-2)
    assert float(across.abs().max()) == pytest.approx(width, rel=1e-2)
    assert_even((along / length + 1.0) / 2.0, (across / width + 1.0) / 2.0)


def test_a_throw():
    throw = Throw((100.0, 200.0), (100.0 + 2.0 * R, 200.0 - R), R)
    assert throw.velocity(800.0) == pytest.approx((1600.0, -800.0))
    assert Throw((1.0, 2.0), (1.0, 2.0), R).velocity(800.0) == (0.0, 0.0)
    assert Throw((1.0, 2.0), (3.0, 2.0), 0.0).velocity(800.0) == (0.0, 0.0)


# ---- the nozzle

UNEVEN = [0.002 + 0.013 * (i * 7 % 10) / 10 for i in range(100)]        # seconds per frame


def flow(stream, frames):
    """(positions, velocities) at the end of these frames of all that has come out and flown on since, and how many came in
    each frame. The nozzle is at CENTRE."""
    g = torch.Generator(DEVICE).manual_seed(0)
    pos, vel, counts = torch.empty((0, 2), device=DEVICE), torch.empty((0, 2), device=DEVICE), []
    for seconds in frames:
        new_pos, new_vel = stream.emit(*CENTRE, seconds, g, DEVICE)
        assert new_pos.shape == new_vel.shape == (len(new_pos), 2)
        counts.append(len(new_pos))
        pos, vel = torch.cat((pos + vel * seconds, new_pos)), torch.cat((vel, new_vel))
    return pos, vel, counts


@pytest.mark.parametrize("rate", [37.0, 1234.5, 40_000.0])
def test_a_stream_is_steady(rate):
    counts = flow(Stream(rate, 500.0, 0.3, 0.1, 20.0), UNEVEN)[2]
    assert sum(counts) == pytest.approx(rate * sum(UNEVEN), abs=1.0)
    for count, seconds in zip(counts, UNEVEN, strict=True):
        assert abs(count - rate * seconds) <= 1.0


def test_frames_do_not_show_in_a_stream():
    """Along the jet every particle is as far from the next, also from one frame to the next."""
    rate, speed = 5000.0, 500.0
    along = relative(flow(Stream(rate, speed, 0.0, 0.0, 20.0), UNEVEN)[0])[:, 0]
    assert (along[:-1] - along[1:]).tolist() == pytest.approx([speed / rate] * (len(along) - 1), abs=0.01)
    assert float(along.min()) >= -1e-3
    assert float(along.max()) == pytest.approx(speed * sum(UNEVEN), abs=0.2)


def test_the_mouth_and_the_cone():
    angle, spread = 0.9, 0.3
    vel = flow(Stream(20_000.0, 500.0, angle, spread, 20.0), [0.25] * 4)[1]
    for values, middle in ((torch.atan2(vel[:, 1], vel[:, 0]), angle), (vel.norm(dim=1) / 500.0, 1.0)):
        assert float((values - middle).abs().max()) <= 0.5 * spread + 1e-4
        assert float(values.std()) == pytest.approx(spread / math.sqrt(12.0), rel=0.05)
    across = turned_back(relative(flow(Stream(20_000.0, 500.0, angle, 0.0, 20.0), [0.1])[0]), angle)[:, 1]
    assert float(across.abs().max()) == pytest.approx(20.0, rel=0.02) and abs(float(across.mean())) < 1.0


def test_a_nozzle_that_sprays_all_around_throws_nothing_backwards():
    vel = flow(Stream(10_000.0, 500.0, 0.0, 2.0 * math.pi, 0.0), [1.0])[1]
    assert 249.0 <= float(vel.norm(dim=1).min()) and float(vel.norm(dim=1).max()) <= 751.0
    assert float(vel.mean(dim=0).norm()) < 20.0                         # and it does so evenly


def test_a_moving_nozzle_leaves_no_gaps():
    stream, g = Stream(1000.0, 0.0, 0.0, 0.0, 0.0), torch.Generator(DEVICE).manual_seed(0)
    stream.emit(0.0, 0.0, 0.01, g, DEVICE)
    x = torch.cat([stream.emit(100.0 * i, 0.0, 0.1, g, DEVICE)[0] for i in range(1, 4)])[:, 0]
    assert (x[1:] - x[:-1]).tolist() == pytest.approx([1.0] * 299, abs=0.01)


def test_a_stream_without_time_or_rate_gives_nothing():
    for stream, seconds in ((Stream(1e6, 1.0, 0.0, 0.0, 1.0), 0.0), (Stream(0.0, 1.0, 0.0, 0.0, 1.0), 1.0)):
        for _ in range(3):
            assert stream.emit(1.0, 2.0, seconds, None, DEVICE)[0].shape == (0, 2)
