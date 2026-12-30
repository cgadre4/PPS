"""ParticleStore (physics.particles): sorting, compaction, parked particles, the state key, the lagging escape count."""
import time

import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.interface import ALIVE_MIN, PARKED
from particle_mesh.physics import scene_builders
from particle_mesh.physics.particles import SORT_PATIENCE, ParticleStore
from particle_mesh.physics.registry import POTENTIALS
from particle_mesh.runtime import device
from support import DEVICE, WORLD_H, WORLD_W, SlowEvent, force_params

FUSED = K.make_backend(DEVICE).fused
needs_parking = pytest.mark.skipif(not FUSED, reason="this machine's backend never parks particles")
GRID, SIZE = 8192, 8192.0       # 256 x 256 tiles: the last tile has the highest int16 key there is


def _store(n=0, capacity=5000, grid=GRID, seed=0):
    store = ParticleStore(capacity, GridSpec(grid, grid, SIZE / grid), DEVICE, K.make_backend(DEVICE))
    if n:
        g = torch.Generator(device=DEVICE).manual_seed(seed)
        pos = torch.rand(n, 2, device=DEVICE, generator=g) * SIZE
        # vel and mass identify the particle, so that a mix-up between the arrays shows
        store.append(pos, pos * 2.0, (torch.arange(n, device=DEVICE) % 100).to(torch.int8))
    return store


def _park(store, rows):
    store.pos[rows] = PARKED
    store.vel[rows] = 0.0
    store.escaped += len(rows)


@pytest.mark.skipif(DEVICE.type == "cpu", reason="counts GPU memory")
@pytest.mark.parametrize("scene,limit", [("rectangle", 1e5), ("two_disks", 1.5e6)])
def test_the_start_scene_needs_no_second_copy(monkeypatch, scene, limit):
    """At 100M particles a copy to append would take 1.6 GB, which torch then keeps."""
    accelerator = getattr(torch, DEVICE.type)
    store = _store(capacity=1000000)
    accelerator.reset_peak_memory_stats()
    before = accelerator.memory_allocated()
    monkeypatch.setattr(scene_builders, "CHUNK", 50000)
    # Under a force without orbits, so that both scenes are almost at rest
    area = scene_builders.SceneArea(500.0, 300.0, 100.0, 40.0, 1000.0, 600.0, POTENTIALS["lennard_jones"], force_params(), 1.0,
                                    1.0, len(store.pos), torch.Generator(DEVICE).manual_seed(0))
    getattr(scene_builders, scene)(store.pos, store.vel, store.masses, area)
    assert accelerator.max_memory_allocated() - before < limit
    if scene == "rectangle":
        low, high = store.pos.min(dim=0).values.tolist(), store.pos.max(dim=0).values.tolist()
        assert low == pytest.approx([450.0, 280.0], abs=0.1) and high == pytest.approx([550.0, 320.0], abs=0.1)
    assert store.pos.mean(dim=0).tolist() == pytest.approx([500.0, 300.0], abs=0.2)
    assert 4.9 < float(store.vel.abs().max()) <= 5.0


def _rows(store, mask=None):
    """The active particles (where mask is set) as one sorted (n, 5) table, for comparing sets."""
    n = store.num_active
    table = torch.cat((store.pos[:n], store.vel[:n], store.masses[:n, None].float()), 1)
    return torch.tensor(sorted((table if mask is None else table[mask]).tolist()))


def test_tiles_always_fit_an_int16_key():
    for grid, tile in ((2048, 8), (8192, 32), (16384, 64), (100, 1)):
        store = _store(grid=grid, capacity=1)
        assert store.tile == tile and store.tiles_x * store.tiles_y <= 65536


def test_sort_orders_by_tile_and_keeps_every_particle():
    store = _store(4000)
    before = _rows(store)
    store.sort()
    keys = store.kernels.sort_keys(store.pos, 4000, 32.0, 256, 256).int()
    assert bool((keys[1:] >= keys[:-1]).all())
    assert torch.equal(_rows(store), before)


@needs_parking
def test_sort_drops_only_the_parked():
    """Live particles in the last tile must not be cut off with the parked ones: the sort is not stable, and that tile's
    natural key is the one parked particles have."""
    for seed in range(5):
        store = _store(3000, seed=seed)
        store.pos[1000:2000] = SIZE - 1.0 - torch.rand(1000, 2, device=DEVICE) * 30
        store.vel[1000:2000] = store.pos[1000:2000] * 2.0
        parked = torch.arange(500, 2500, 3, device=DEVICE)
        live = torch.ones(3000, dtype=torch.bool, device=DEVICE)
        live[parked] = False
        expected = _rows(store, live)
        _park(store, parked)
        store.sort()
        assert store.num_active == int(live.sum()) and int(store.escaped) == 0
        assert torch.equal(_rows(store), expected)


@needs_parking
def test_the_escape_counter_can_never_cost_a_live_particle():
    """Rows overwritten by hand leave the counter too high; the sort counts the parked rows itself."""
    store = _store(100)
    _park(store, torch.arange(10, device=DEVICE))
    store.pos[:10] = 77.0
    store.sort()
    assert store.num_active == 100


@needs_parking
def test_drop_parked_keeps_the_order():
    store = _store(1000)
    parked = torch.tensor([0, 5, 6, 999], device=DEVICE)
    live = torch.ones(1000, dtype=torch.bool, device=DEVICE)
    live[parked] = False
    pos, vel, masses = (t[:1000][live].clone() for t in (store.pos, store.vel, store.masses))
    assert not store.drop_parked()                              # nothing to drop, nothing moved
    _park(store, parked)
    assert store.drop_parked() and store.num_active == 996
    assert torch.equal(store.pos[:996], pos) and torch.equal(store.vel[:996], vel)
    assert torch.equal(store.masses[:996], masses)
    assert int(store.escaped) == 0 and store.live_count == 996


@needs_parking
def test_keep_drops_the_parked_too():
    store = _store(100)
    _park(store, torch.tensor([3, 4], device=DEVICE))
    keep = torch.ones(100, dtype=torch.bool, device=DEVICE)
    keep[50] = False                                            # the mask says to keep the parked rows
    assert store.keep(keep) and store.num_active == 97
    assert bool((store.pos[:97, 0] >= ALIVE_MIN).all()) and int(store.escaped) == 0


def _begin_slowly(store, queries):
    """begin_sort(), but the GPU does not seem to be done before finish_sort() has asked `queries` times."""
    store.begin_sort()
    torch.cuda.synchronize()
    event = SlowEvent(queries)
    store._sort = store._sort._replace(event=event)
    return event


needs_events = pytest.mark.skipif(not FUSED or DEVICE.type != "cuda", reason="sorts are not split here")


@needs_events
def test_a_split_sort_equals_a_whole_one():
    whole, split = _store(3000), _store(3000)
    for store in (whole, split):
        _park(store, torch.arange(0, 3000, 7, device=DEVICE))
    whole.sort()
    event, before = _begin_slowly(split, 2), split.pos
    assert not split.finish_sort() and not split.finish_sort()
    assert split.sorting and split.pos is before and split.num_active == 3000       # the old order stays in use
    assert split.finish_sort() and not split.sorting and not event.waited
    assert not split.finish_sort()                              # nothing left to do
    n = whole.num_active
    assert split.num_active == n and int(split.escaped) == split._escaped_seen.value == 0
    assert all(torch.equal(getattr(whole, name)[:n], getattr(split, name)[:n]) for name in ("pos", "vel", "masses"))


@needs_events
@pytest.mark.parametrize("parks", [False, True])
@pytest.mark.parametrize("appends", [False, True])
def test_what_happens_during_a_split_sort_is_kept(appends, parks):
    store = _store(3000)
    early, late = torch.arange(0, 3000, 7, device=DEVICE), torch.arange(1, 3000, 11, device=DEVICE)
    late = late[late % 7 != 0]
    _park(store, early)
    store.tick()
    torch.cuda.synchronize()
    store.tick()
    assert store.live_count == 3000 - len(early)
    _begin_slowly(store, 0)
    if appends:
        extra = torch.rand(50, 2, device=DEVICE) * SIZE
        store.append(extra, extra * 2.0, torch.full((50,), 7, dtype=torch.int8, device=DEVICE))
    if parks:
        _park(store, late)
        if appends:
            _park(store, torch.tensor([3001, 3049], device=DEVICE))
    store.vel[:store.num_active] += 1.0                         # and they all move on
    live = store.pos[:store.num_active, 0] >= ALIVE_MIN
    expected, still_parked = _rows(store, live), int(store.escaped) - len(early)
    assert store.finish_sort()
    assert store.num_active == int(live.sum()) + still_parked and int(store.escaped) == still_parked
    live = store.pos[:store.num_active, 0] >= ALIVE_MIN
    assert torch.equal(_rows(store, live), expected)
    keys = store.kernels.sort_keys(store.pos, store.num_active, 32.0, 256, 256).int()
    keys = keys[:3000 - len(early)][live[:3000 - len(early)]]
    assert bool((keys[1:] >= keys[:-1]).all())
    store.tick()
    torch.cuda.synchronize()
    store.tick()
    assert store.live_count == len(expected)
    store.drop_parked()
    assert store.num_active == store.live_count == len(expected)


@needs_events
def test_reordering_cancels_a_split_sort():
    def keep(store):
        store.keep(torch.arange(store.num_active, device=DEVICE) != 4)

    changes = {"keep": keep, "drop_parked": lambda store: store.drop_parked(),
               "regrid": lambda store: store.regrid(GridSpec(4096, 4096, 2.0)), "another sort": lambda store: store.sort()}
    for name, change in changes.items():
        store = _store(500)
        _park(store, torch.arange(10, 20, device=DEVICE))
        _begin_slowly(store, 0)
        change(store)
        expected = _rows(store)
        assert not store.sorting and not store.finish_sort() and torch.equal(_rows(store), expected), name


@needs_events
def test_a_split_sort_waits_in_the_end():
    store = _store(500)
    event = _begin_slowly(store, 1000)
    tries = 1
    while not store.finish_sort():
        tries += 1
    assert event.waited and tries == SORT_PATIENCE + 1


def test_drop_outside():
    store = _store(100)
    assert not store.drop_outside()
    store.pos[7] = torch.tensor([-0.1, 5.0])
    store.pos[8] = torch.tensor([5.0, SIZE])
    store.pos[9, 1] = float('nan')
    expected = _rows(store, torch.tensor([i not in (7, 8, 9) for i in range(100)], device=DEVICE))
    assert store.drop_outside() and store.num_active == 97
    assert torch.equal(_rows(store), expected)


@pytest.mark.parametrize("queries", [0, 2])
def test_drop_outside_soon(monkeypatch, queries):
    """One call counts, a later one deletes, as soon as the count has arrived."""
    events = []
    monkeypatch.setattr(device, "record_event", lambda _: (_wait(), events.append(SlowEvent(queries)), events[-1])[2])
    store = _store(1000)
    for _ in range(4):
        assert not store.drop_outside_soon()
    store.pos[[3, 4]] = torch.tensor([[-1.0, 5.0], [5.0, SIZE]], device=DEVICE)
    calls = 0
    while not store.drop_outside_soon():
        calls += 1
        assert store.num_active == 1000
    assert store.num_active == 998 and calls <= 2 * (queries + 1)
    assert not any(event.waited for event in events)
    assert not store.drop_outside_soon() and bool(store.inside(store.pos[:998]).all())


def _wait():
    if DEVICE.type != "cpu":
        getattr(torch, DEVICE.type).synchronize()


def test_append_and_free_slots():
    store = _store(10, capacity=20)
    assert store.free_slots(20, 99) == 10 and store.free_slots(15, 6) == 5 and store.free_slots(5, 1) == 0
    assert store.free_slots(20, 3) == 3 and store.free_slots(20, 0) == 0
    p = torch.full((4, 2), 3.0, device=DEVICE)
    assert store.append(p, p + 1, torch.ones(4, dtype=torch.int8, device=DEVICE)) == (10, 14)
    assert store.num_active == 14 and bool((store.pos[10:14] == 3.0).all()) and bool((store.vel[10:14] == 4.0).all())


@needs_parking
def test_parked_particles_make_room():
    store = _store(20, capacity=20)
    assert store.free_slots(20, 1) == 0
    _park(store, torch.arange(6, device=DEVICE))
    assert store.free_slots(20, 9) == 6 and store.num_active == 14
    # Also when the arrays are not quite full but the request does not fit; not when it does
    store = _store(18, capacity=20)
    _park(store, torch.arange(6, device=DEVICE))
    assert store.free_slots(20, 2) == 2 and store.num_active == 18
    assert store.free_slots(20, 7) == 7 and store.num_active == 12


@needs_parking
def test_park_disk():
    store = _store(3000)
    _park(store, torch.tensor([3, 4], device=DEVICE))
    x, y, radius = 3000.0, 5000.0, 1500.0
    distance = (store.pos[:3000].double() - torch.tensor([x, y], device=DEVICE)).norm(dim=1)
    distance[3:5] = float('inf')
    assert (distance - radius).abs().min() > 1e-2               # nobody is within rounding of the edge
    stays = distance > radius
    stays[3:5] = False
    expected, key, gone = _rows(store, stays), store.key(), int((~stays).sum())
    store.park_disk(x, y, radius)
    assert gone > 100 and store.num_active == 3000 and int(store.escaped) == gone
    assert bool((store.pos[:3000][~stays] == PARKED).all()) and not store.vel[:3000][~stays].any()
    assert store.key() != key                                   # or the next solve would use the old density
    store.park_disk(x, y, radius)                               # nobody is counted twice
    store.park_disk(PARKED, PARKED, 1.0)
    assert int(store.escaped) == gone
    store.drop_parked()
    assert torch.equal(_rows(store), expected)


def test_key_changes_with_every_torch_write_and_only_then():
    store = _store(100)
    key = store.key()
    float(store.pos[:50, 0].sum()), int(store.masses.sum()), store.pos.clone(), store.pos[3].tolist()
    store.vel[:5] = 0.0                                         # the density does not depend on velocities
    assert store.key() == key

    def set_count():
        store.num_active = 99

    writes = {
        "row": lambda: store.pos.__setitem__(0, 1.0),
        "one component through a view": lambda: store.pos[:10][:, 1].add_(0.5),
        "out=": lambda: torch.mul(store.pos[:3], 0.5, out=store.pos[:3]),
        "mask": lambda: store.pos.masked_fill_(store.pos > 8000.0, 1.0),
        "charge": lambda: store.masses.__setitem__(2, -1),
        "count": set_count,
        "sort": store.sort,
        "append": lambda: store.append(store.pos[:1] * 0, store.vel[:1] * 0, store.masses[:1]),
        "removal": lambda: store.keep(torch.arange(store.num_active, device=DEVICE) != 4),
    }
    for name, write in writes.items():
        key = store.key()
        write()
        assert store.key() != key, name
    # Two sorts bring the first arrays back, but not the first key
    key = store.key()
    store.sort()
    store.sort()
    assert store.key() != key
    assert _store(100).key() != _store(100).key()


def test_live_count_catches_up_without_a_sync():
    store = _store(100)
    assert store.live_count == 100
    store.escaped += 3
    store.tick()
    for _ in range(200):                                        # a few steps; generous for a busy GPU
        if store.live_count == 97:
            break
        time.sleep(0.005)
        store.tick()
    assert store.live_count == 97 and store.num_active == 100


def test_contains_disk():
    """The host-side check that spares painting a wait: true only if no point of the disk can be off the mesh."""
    store = _store()
    assert store.contains_disk(SIZE / 2, SIZE / 2, 1000.0) and store.contains_disk(202.0, 5000.0, 200.0)
    for x, y in ((SIZE / 2, 199.0), (SIZE / 2, SIZE - 199.0), (199.0, SIZE / 2), (SIZE - 199.0, SIZE / 2),
                 (-500.0, SIZE / 2), (float('nan'), SIZE / 2)):
        assert not store.contains_disk(x, y, 200.0), (x, y)
    assert not store.contains_disk(SIZE / 2, SIZE / 2, SIZE)


def test_remove_particles_keeps_survivors_in_order(make_engine):
    eng = make_engine(0)
    cx, cy = WORLD_W / 2, WORLD_H / 2
    clumps = [(cx - 300, cy), (cx, cy), (cx + 300, cy)]
    per = 100
    for k, (x, y) in enumerate(clumps):
        sl = slice(k * per, (k + 1) * per)
        eng.pos[sl] = torch.tensor([x, y]) + torch.randn(per, 2) * 5
        eng.vel[sl] = torch.tensor([float(k), -float(k)])
        eng.masses[sl] = 1
    eng.num_active = 3 * per
    expected_pos = torch.cat((eng.pos[:per], eng.pos[2 * per:3 * per])).clone()
    expected_vel = torch.cat((eng.vel[:per], eng.vel[2 * per:3 * per])).clone()
    eng.editor.remove_particles(cx, cy, 60.0)
    eng.settle()                                    # fused kernels park the erased ones first
    assert eng.num_active == 2 * per
    assert torch.equal(eng.pos[:2 * per], expected_pos)
    assert torch.equal(eng.vel[:2 * per], expected_vel)
