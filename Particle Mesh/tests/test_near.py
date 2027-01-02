"""
Springs between neighbours (kernels.near): against all pairs added up with NumPy, and what must hold for any law: momentum,
energy, rest, and that nothing explodes, whatever the sliders say.
"""
import math
from types import SimpleNamespace

import numpy as np
import pytest
import torch

from particle_mesh.kernels import near
from particle_mesh.kernels.interface import HELD, NO_FORCE, PACK, PARKED, Push, SpringLaw, ToolForce, Walls
from particle_mesh.kernels.taichi_near import CORE, FULL, SQRT2, STICK_WIDTH
from support import DEVICE, fullest_row

WORLD = 8192.0
A = 12.0
LAW = SpringLaw(stiffness=20_000.0, damping=0.1, reach=1.5, stickiness=1.5, spacing=A)
SMALLEST = LAW._replace(reach=1.1, spacing=5.0)
DT = 1.0 / 120.0
MIDDLE = WORLD / 2.0


def kernels(most=60_000):
    return near.NearKernels(most, (WORLD, WORLD), SMALLEST, DEVICE)


def blob(square, radius, x=MIDDLE, y=MIDDLE, body=1, speed=(0.0, 0.0), tilt=0.0, a=A, jitter=0.01):
    """(pos, vel, ties) of a round piece."""
    m = int(radius / a) + 2
    row, column = np.meshgrid(np.arange(-2 * m, 2 * m + 1), np.arange(-2 * m, 2 * m + 1), indexing="ij")
    row, column = row.ravel(), column.ravel()
    px, py = ((column, row) if square else (column + 0.5 * row, row * math.sqrt(0.75)))
    px, py = px * a, py * a
    keep = px * px + py * py <= radius * radius
    px, py, row, column = px[keep], py[keep], row[keep], column[keep]
    pos = np.stack((math.cos(tilt) * px - math.sin(tilt) * py + x, math.sin(tilt) * px + math.cos(tilt) * py + y), 1)
    pos += np.random.default_rng(body).uniform(-jitter * a, jitter * a, pos.shape)
    ties = np.stack((np.full(len(pos), body * 2 + square), (row + 20000) << 16 | (column + 20000)), 1)
    return pos, np.tile(np.array(speed, float), (len(pos), 1)), ties


def together(*parts):
    """A store of them, as far as the kernels look at it."""
    pos, vel, ties = (np.concatenate(columns) for columns in zip(*parts, strict=True))
    tensor = lambda array, dtype: torch.tensor(array, dtype=dtype, device=DEVICE)       # noqa: E731
    return SimpleNamespace(pos=tensor(pos, torch.float32), vel=tensor(vel, torch.float32), ties=tensor(ties, torch.int32),
                           num_active=len(pos), escaped=torch.zeros(1, dtype=torch.int32, device=DEVICE), held_from=math.inf)


def all_pairs(pos, vel, ties, law):
    """The accelerations, written down once more, from the description of the law and not from the kernel."""
    a, k = law.spacing, law.stiffness
    d = (pos[None] - pos[:, None]) / a
    r = np.hypot(d[..., 0], d[..., 1])
    np.fill_diagonal(r, np.inf)
    ways = d / r[..., None]
    body, column, row = ties[:, 0], ties[:, 1] & 0xffff, ties[:, 1] >> 16
    across, up = (np.abs(q[None] - q[:, None]) for q in (column, row))
    same_sign = (column[None] - column[:, None]) * (row[None] - row[:, None]) > 0
    square = body % 2 == 1
    joined = (body[None] == body[:, None]) & (body > 0) & (across <= 1) & (up <= 1) & (square | ~same_sign)
    rest = np.where(joined & square & (across * up == 1), math.sqrt(2.0), 1.0)
    strength = np.where(joined, 1.0, law.stickiness)
    width = np.where(joined, law.reach - 1.0, min(STICK_WIDTH, law.reach - 1.0))
    x = r - rest
    pulls = (x >= 0.0) & (x < width) & (strength > 0.0)
    with np.errstate(invalid="ignore"):
        f = np.where(x < 0.0, x, np.where(pulls, strength * x * (1.0 - (x / width) ** 2), 0.0))
    f = k * a * (f - CORE * np.maximum(1.0 - r, 0.0) ** 2)
    relative = ((vel[None] - vel[:, None]) * ways).sum(-1)
    f += ((x < 0.0) | pulls) * 2.0 * law.damping * math.sqrt(k) * relative
    return (f[..., None] * ways).sum(1)


@pytest.mark.parametrize("law", [LAW, LAW._replace(damping=0.5, reach=1.1, stickiness=3.0, stiffness=1000.0),
                                 LAW._replace(damping=0.0, reach=2.0, stickiness=0.0, spacing=5.0)], ids=str)
@pytest.mark.parametrize("substeps", [2, 6])
def test_it_is_the_sum_over_all_pairs(law, substeps):
    """Two blobs that run into each other, one of each lattice, and loose ones in between. Particle by particle."""
    a, rng = law.spacing, np.random.default_rng(1)
    loose = rng.uniform(-9 * a, 9 * a, (60, 2)) + MIDDLE
    store = together(blob(0, 7 * a, MIDDLE - 6 * a, speed=(300.0, 0.0), a=a, jitter=0.1),
                     blob(1, 6 * a, MIDDLE + 6 * a, body=2, speed=(-300.0, 50.0), tilt=0.3, a=a, jitter=0.1),
                     (loose, rng.normal(0.0, 100.0, (60, 2)), np.zeros((60, 2), int)))
    pos, vel = (t.double().cpu().numpy() for t in (store.pos, store.vel))
    ties, dt = store.ties.cpu().numpy(), DT / 20
    start = pos.copy()
    push = Push(substeps * dt, 0.98, uniform=(30.0, -200.0))
    for _ in range(substeps):
        vel = (vel + (all_pairs(pos, vel, ties, law) + push.uniform) * dt) * push.damping ** (1.0 / substeps)
        pos = pos + vel * dt
    top = kernels().advance(store, law, push, substeps, parks=True)
    # A place is known to 1/4096 of a world unit
    assert np.abs(store.pos.cpu().numpy() - pos).max() < 2e-3 * substeps and np.abs(pos - start).max() > 0.1
    wrong = np.abs(store.vel.cpu().numpy() - vel).max()
    assert wrong < 2e-3 * np.abs(vel).max() * substeps, wrong
    assert float(top) == pytest.approx(np.hypot(*vel.T).max(), rel=1e-2)


def distances(pos):
    return torch.cdist(pos.double(), pos.double(), compute_mode="donot_use_mm_for_euclid_dist")


def run(store, law, steps, dt=DT, kernel=None, **push):
    """Steps as the engine makes them: with a speed that is known one step late."""
    kernel, top = kernel or kernels(), float(store.vel.norm(dim=1).max())
    pull = math.hypot(*push.get("uniform", (0.0, 0.0)))
    for _ in range(steps):
        before = top
        top = float(kernel.advance(store, law, Push(dt, **push), near.substeps_for(law, dt, before + 3.0 * pull * dt), True))


def energy_of(store, law, substep, kernel, uniform=(0.0, 0.0)):
    """Of motion, weight and all pairs, per particle. With a potential that is 0 beyond the reach of a pair: damping and walls can
    only make it less, whoever clings to whom. substep: of the steps. The velocities are those of half of it before the places."""
    a, k, n = law.spacing, law.stiffness, store.num_active
    now = SimpleNamespace(**{**vars(store), **{name: getattr(store, name).clone() for name in ("pos", "vel", "escaped")}})
    kernel.advance(now, law._replace(damping=0.0), Push(0.5 * substep, uniform=uniform), 2, True)
    pos, parts = (store.pos[:n] - MIDDLE) / a, []
    for some in torch.arange(n, device=DEVICE).split(2000):         # first find the few that are near each other
        close = torch.cdist(pos[some], pos, compute_mode="donot_use_mm_for_euclid_dist") < SQRT2 + law.reach - 1.0
        parts.append(close.nonzero() + torch.tensor([int(some[0]), 0], device=DEVICE))
    i, j = torch.cat(parts).unbind(1)
    i, j = i[i < j], j[i < j]
    r = (pos[i].double() - pos[j].double()).norm(dim=1)
    (body, place), (other, place2) = store.ties[i].unbind(1), store.ties[j].unbind(1)
    across, up = (place & 0xffff) - (place2 & 0xffff), (place >> 16) - (place2 >> 16)
    square = body % 2 == 1
    joined = (body == other) & (body > 0) & (across.abs() <= 1) & (up.abs() <= 1) & (square | (across * up <= 0))
    x = r - torch.where(joined & square & (across * up != 0), SQRT2, 1.0)
    strength = torch.where(joined, 1.0, law.stickiness)
    width = torch.where(joined, law.reach - 1.0, min(STICK_WIDTH, law.reach - 1.0)).double()
    deepest = strength * width ** 2 / 4.0
    pulled = torch.where(x < width, strength * (x ** 2 / 2.0 - x ** 4 / (4.0 * width ** 2)) - deepest, 0.0)
    pairs = torch.where(x < 0.0, x ** 2 / 2.0 - deepest, pulled) + CORE / 3.0 * (1.0 - r).clamp(min=0.0) ** 3
    return (float((now.vel[:n].double() ** 2).sum()) / 2.0 - float((store.pos[:n].double() * torch.tensor(
        uniform, dtype=torch.float64, device=DEVICE)).sum()) + k * a * a * float(pairs.sum())) / n


@pytest.mark.parametrize("square", [0, 1])
def test_momentum_and_spin(square):
    """Of two blobs that hit each other off the middle."""
    store = together(blob(square, 100.0, MIDDLE - 130.0, speed=(400.0, 0.0)),
                     blob(square, 100.0, MIDDLE + 130.0, MIDDLE + 60.0, body=2, speed=(-380.0, 20.0)))

    def sums():
        p, v = (store.pos - MIDDLE).double(), store.vel.double()
        return v.sum(0), float((p[:, 0] * v[:, 1] - p[:, 1] * v[:, 0]).sum())
    size = float(store.vel.double().norm(dim=1).sum())
    (before, spin), _ = sums(), run(store, LAW, 120)
    after, spin_after = sums()
    assert float((after - before).norm()) < 1e-5 * size
    assert abs(spin_after - spin) < 1e-4 * size * 100.0


@pytest.mark.parametrize("square", [0, 1])
def test_a_blob_at_rest_stays(square):
    store = together(blob(square, 150.0, tilt=0.2))
    before = store.pos.clone()
    run(store, LAW, 600)
    assert float((store.pos - before).norm(dim=1).max()) < 0.03 * A, "only what the jitter asks for"
    assert float(store.vel.norm(dim=1).max()) < 1.0
    # Square stays square, and the hexagons stay hexagons: who was a neighbour is one, at the same distance
    near_ones = distances(store.pos)
    count = ((near_ones > 0.0) & (near_ones < 1.2 * A)).sum(1).float()
    assert float(count.max()) == (4 if square else 6)


def test_a_square_resists_shear():
    """It comes back after having been pushed aslant, instead of becoming hexagonal."""
    store = together(blob(1, 100.0, jitter=0.0))
    before = store.pos.clone()
    store.pos[:, 0] += 0.15 * (store.pos[:, 1] - MIDDLE)
    run(store, LAW._replace(damping=0.3), 400)
    d, d0 = map(distances, (store.pos, before))
    close = (d0 > 0.0) & (d0 < 1.5 * A)
    assert float((d - d0)[close].abs().max()) < 0.01 * A


def two_blobs(square, law, part=0.3, radius=130.0):
    """That run into each other, a little off the middle, each with this part of the speed of sound."""
    speed = part * law.spacing * math.sqrt(law.stiffness)
    return speed, together(blob(square, radius, MIDDLE - radius - 10.0, speed=(speed, 0.0)),
                           blob(square, radius, MIDDLE + radius + 10.0, MIDDLE + 40.0, body=2, speed=(-speed, 0.0)))


@pytest.mark.parametrize("square", [0, 1])
def test_without_damping_energy_is_kept(square):
    """Of two blobs that collide, cling to each other and wobble."""
    law, kernel = LAW._replace(damping=0.0), kernels()
    speed, store = two_blobs(square, law)
    substep = DT / near.substeps_for(law, DT, 0.0)
    start = energy_of(store, law, substep, kernel)
    for _ in range(4):
        run(store, law, 60, kernel=kernel)
        assert energy_of(store, law, substep, kernel) == pytest.approx(start, abs=0.02 * speed ** 2 / 2.0)


@pytest.mark.parametrize("square,radius,pull", [(0, 1000.0, 1500.0), (1, 500.0, 1500.0), (0, 150.0, 5000.0), (1, 150.0, 5000.0)])
def test_a_heavy_blob_on_a_floor_gains_no_energy(square, radius, pull):
    """Up to 25,000 particles fall on the floor of the world, and the heap comes to rest. The first law exploded there."""
    store, kernel, uniform = together(blob(square, radius, y=radius + A)), kernels(), (0.0, -pull)
    walls, substep = Walls(0.0, 0.0, WORLD, WORLD, 0.6), DT / near.substeps_for(LAW, DT, 0.0)
    last = energy_of(store, LAW, substep, kernel, uniform)
    for _ in range(8):
        run(store, LAW, 90, kernel=kernel, uniform=uniform, walls=walls)
        now = energy_of(store, LAW, substep, kernel, uniform)
        assert now < last + 1e-3 * pull * radius            # a heap in which some still tremble goes up and down by 2e-4
        last = now
    assert int(store.escaped) == 0
    # It comes to rest. Sideways its pieces may slide on: the floor has no friction
    assert float(store.vel[:, 1].double().pow(2).mean().sqrt()) < 0.1 * math.sqrt(2.0 * pull * radius)


@pytest.mark.parametrize("stiffness", [1000.0, 100_000.0])
@pytest.mark.parametrize("damping", [0.0, 0.5])
@pytest.mark.parametrize("times", [0.2, 1.0, 10.0])
def test_every_corner_of_the_sliders_is_stable(stiffness, damping, times):
    """Two blobs run into each other. Whatever comes of it, there is no more energy than before."""
    kernel = kernels()
    for reach in (1.1, 2.0):
        for stickiness in (0.0, 3.0):
            for square in (0, 1):
                law = SpringLaw(stiffness, damping, reach, stickiness, A)
                speed, store = two_blobs(square, law, radius=80.0)
                dt = min(times * DT, near.longest_step(law))
                substep, steps = dt / near.substeps_for(law, dt, 0.0), max(20, min(200, int(400.0 / speed / dt)))
                start = energy_of(store, law, substep, kernel)
                run(store, law, steps, dt, kernel)
                assert bool(store.pos.isfinite().all()) and int(store.escaped) == 0, law
                gained = (energy_of(store, law, substep, kernel) - start) / (speed ** 2 / 2.0)
                assert gained < 0.05, (law, square, gained)


def test_parked_ones_change_nothing():
    """Many of them, and a blob at the corner that they would all be put into."""
    alone = together(blob(0, 60.0, 62.0, 62.0, speed=(20.0, 5.0)))
    nobody = np.full((3000, 2), PARKED), np.zeros((3000, 2)), np.full((3000, 2), 3)
    among = together(nobody, blob(0, 60.0, 62.0, 62.0, speed=(20.0, 5.0)))
    for store in (alone, among):
        run(store, LAW, 60)
        assert int(store.escaped) == 0
    assert torch.equal(among.pos[:3000], torch.full((3000, 2), PARKED, device=DEVICE)) and not among.vel[:3000].any()
    assert float((among.pos[3000:] - alone.pos).abs().max()) < 0.01


@pytest.mark.parametrize("parks", [True, False])
def test_who_leaves_the_world(parks):
    nowhere = np.array([[np.nan, 100.0]]), np.zeros((1, 2)), np.zeros((1, 2), int)
    store = together(blob(0, 30.0, WORLD - 40.0, speed=(2000.0, 0.0)), nowhere)
    kernel = kernels()
    for _ in range(10):
        kernel.advance(store, LAW, Push(DT), 16, parks)
    if parks:
        assert int(store.escaped) == store.num_active and bool((store.pos == PARKED).all()) and not store.vel.any()
    else:
        assert int(store.escaped) == 0 and bool((store.pos[:-1, 0] > WORLD).all())


def test_walls_throw_them_back():
    walls = Walls(3000.0, 3000.0, 5000.0, 5000.0, 1.0)
    store = together(blob(1, 80.0, 4700.0, 4000.0, speed=(900.0, 300.0)))
    inside = []
    for _ in range(40):
        run(store, LAW._replace(damping=0.0), 5, walls=walls)
        inside.append(bool(((store.pos >= 3000.0) & (store.pos < 5000.0)).all()))
    assert all(inside) and float(store.vel[:, 0].mean()) < 0.0


@pytest.mark.parametrize("count", [4000, 40_000])
def test_a_heap_makes_no_momentum(count):
    """Loose ones at rest, thousands on top of each other: more in a cell than are looked at. Who acts on whom is mutual
    there, too, so the heap bursts evenly to all sides."""
    rng = np.random.default_rng(3)
    way, far = rng.uniform(0.0, 2.0 * math.pi, count), 300.0 * np.sqrt(rng.uniform(0.0, 1.0, count))
    store = together((MIDDLE + far[:, None] * np.stack((np.cos(way), np.sin(way)), 1), np.zeros((count, 2)),
                      np.zeros((count, 2), int)))
    assert (fullest_row(store.pos, LAW) > 3 * FULL) == (count == 40_000)
    for _ in range(10):
        run(store, LAW, 10, DT / 8.0)           # so short that nobody is too fast for a substep
        speed = float(store.vel.double().norm(dim=1).mean())
        assert speed > 50.0 and float(store.vel.double().mean(0).norm()) < 1e-5 * speed
        assert float(store.vel.norm(dim=1).max()) < near.fastest(LAW, DT / 8.0)


def test_two_in_one_place_get_apart():
    store = together((np.full((2, 2), 4000.0), np.zeros((2, 2)), np.zeros((2, 2), int)))
    run(store, LAW._replace(stickiness=0.0), 30)
    assert float((store.pos[1] - store.pos[0]).norm()) > 0.9 * A
    assert float(store.pos[1, 0] - store.pos[0, 0]) > 0.0 and store.pos.mean(0).tolist() == pytest.approx([4000.0, 4000.0])


def test_a_hand_pulls_a_part_along_and_keeps_its_speed():
    """Exactly along its way, while the rest follows."""
    store = together(blob(0, 150.0, speed=(50.0, 10.0)))
    held = store.pos[:, 0] < MIDDLE - 40.0
    before, start = store.vel[held].clone(), store.pos[held].clone()
    store.vel[held] *= PACK
    store.held_from, kernel, speed = HELD, kernels(), 300.0
    for _ in range(120):
        kernel.advance(store, LAW, Push(DT), near.substeps_for(LAW, DT, 2.0 * speed), True, (0.0, speed))
    assert float((store.pos[held] - start - torch.tensor([0.0, speed], device=DEVICE)).abs().max()) < 0.3
    assert torch.equal(store.vel[held] / PACK, before)
    assert float(store.pos[~held][:, 1].mean()) - MIDDLE > 0.7 * speed, "the others come along"


def test_a_tool_pushes_them():
    """As the same tool pushes atoms, in every substep."""
    pos = np.stack((np.linspace(3800.0, 4200.0, 9), np.full(9, 4000.0)), 1)
    store = together((pos, np.zeros((9, 2)), np.zeros((9, 2), int)))
    tool = ToolForce(4000.0, 4000.0, 300.0, pull=500.0)
    kernels().advance(store, LAW, Push(DT, tool=tool), 4, True)
    from particle_mesh.kernels.interface import apply_tool
    there, vel = (torch.tensor(pos, dtype=torch.float32), torch.zeros(9, 2))
    apply_tool(there, vel, tool, DT)
    assert torch.allclose(store.vel.cpu(), vel, atol=0.02) and float(vel.abs().max()) > 1.0
    assert NO_FORCE.radius == 0.0


def test_how_many_substeps():
    """As many as the law asks for, or one more: only groups of an even number are compiled."""
    assert near.substeps_for(LAW, DT, 0.0) == math.ceil(DT * math.sqrt(20_000.0) / 0.21) == 6
    assert near.substeps_for(LAW._replace(damping=0.5), DT, 0.0) == math.ceil(DT * math.sqrt(20_000.0) * 0.5 / 0.06) == 10
    for speed in range(0, 7000, 100):
        needed, got = max(DT * math.sqrt(20_000.0) / 0.21, DT * speed / (0.15 * A)), near.substeps_for(LAW, DT, float(speed))
        assert got % 2 == 0 and needed - 1e-6 <= got < needed + 2.0
    assert near.substeps_for(LAW, 1e-6, 0.0) == 2 and near.SUBSTEPS % 2 == near.GROUP % 2 == 0
    assert near.substeps_for(LAW, DT, 1e9) == near.substeps_for(LAW, 1.0, 0.0) == near.SUBSTEPS
    for law in (LAW, LAW._replace(stiffness=100_000.0, damping=0.5)):
        dt = near.longest_step(law)
        assert near.substeps_for(law, dt, 0.0) == near.SUBSTEPS and near.substeps_for(law, 0.9 * dt, 0.0) < near.SUBSTEPS


@pytest.mark.skipif(DEVICE.type == "cpu", reason="Taichi sees all of torch's memory then")
def test_particles_that_taichi_cannot_see_go_through_the_host():
    """As with torch on an Intel GPU and Taichi on Vulkan: here with torch on the CPU and Taichi on the GPU."""
    one_leaves = np.array([[WORLD - 1.0, 100.0]]), np.array([[1e3, 0.0]]), np.zeros((1, 2), int)
    there = together(blob(0, 60.0, speed=(200.0, 50.0)), one_leaves)
    here = SimpleNamespace(**{name: getattr(value, "cpu", lambda value=value: value)() for name, value in vars(there).items()})
    ours = near.NearKernels(5000, (WORLD, WORLD), SMALLEST, torch.device("cpu"))
    for _ in range(3):
        tops = [float(k.advance(s, LAW, Push(DT), 8, True)) for k, s in ((kernels(), there), (ours, here))]
    assert tops[0] == pytest.approx(tops[1], rel=1e-3)
    assert here.pos.device.type == "cpu" and torch.allclose(here.pos, there.pos.cpu(), atol=0.01)
    assert torch.allclose(here.vel, there.vel.cpu(), atol=1.0) and int(here.escaped) == int(there.escaped) == 1
