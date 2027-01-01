"""Which particles are neighbours (ParticleStore.ties): that goes along with each of them wherever it goes."""
import numpy as np
import pytest
import torch

from particle_mesh import kernels as K
from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.interface import PARKED
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.state_io import StateError, read, write
from support import DEVICE
from test_state_io import forged, state

N = 5000


def tied_store(n=N, capacity=8000, **options):
    """Whose masses and ties say which particle it was."""
    store = ParticleStore(capacity, GridSpec(8192, 8192, 1.0), DEVICE, K.make_backend(DEVICE), **options)
    store.tie(True)
    pos = torch.rand(n, 2, device=DEVICE, generator=torch.Generator(DEVICE).manual_seed(0)) * 8192.0
    add = store.append(pos, pos * 2.0, torch.ones(n, dtype=torch.int8, device=DEVICE), tie_of(pos))
    assert add == (0, n)
    return store


def tie_of(pos):
    return (pos * 1000.0).int()


def check(store, count):
    n = store.num_active
    there = store.pos[:n, 0] > PARKED / 2
    assert int(there.sum()) == count
    assert torch.equal(store.ties[:n][there], tie_of(store.pos[:n][there]))


@pytest.mark.parametrize("sorts", [False, True])
def test_they_stay_with_their_particle(sorts):
    store = tied_store(sorts=sorts)
    store.sort()
    check(store, N)
    gone = store.delete_disk(4000.0, 4000.0, 2000.0)
    assert 500 < gone
    check(store, N - gone)
    saved = store.save()
    assert saved.nbytes == 25 * (N - gone) == store.nbytes
    store.keep(store.pos[:store.num_active, 0] > 3000.0)
    store.sort()
    check(store, store.num_active)
    store.restore(saved)
    check(store, N - gone)
    store.tie(False)
    assert store.nbytes == 17 * (N - gone)
    store.sort()
    store.restore(saved)            # it has some again
    store.sort()
    check(store, N - gone)


@pytest.mark.parametrize("park", [False, True])
def test_some_of_many_new_ones(park):
    store = tied_store()
    pos = torch.rand(1000, 2, device=DEVICE) * 8192.0
    wanted = pos[:, 0] > 4000.0
    store.append_some(pos, pos, torch.ones(1000, dtype=torch.int8, device=DEVICE), wanted, park, tie_of(pos))
    check(store, N + int(wanted.sum()))
    start, end = store.append(pos, pos, torch.ones(1000, dtype=torch.int8, device=DEVICE))
    assert not store.ties[start:end].any(), "joined to nobody"


def test_only_some_can_have_them():
    store = tied_store(n=100, capacity=100_000, sorts=True, most_tied=1000)
    assert store.ties.shape == (1000, 2)
    store.sort()
    check(store, 100)


def test_a_file_has_them(tmp_path):
    path, ties = str(tmp_path / "a.npz"), np.array([[3, 5], [3, -6], [0, 0], [2 ** 31 - 1, 7], [8, 9]], np.int32)
    write(state(ties=ties), path)
    assert np.array_equal(read(path).ties, ties)
    write(state(), path)
    assert read(path).ties is None


@pytest.mark.parametrize("ties,words", [
    (np.zeros((4, 2), np.int32), "more positions"), (np.zeros((5, 2), np.int64), "ties"), (np.zeros(5, np.int32), "ties"),
    (np.full((5, 2), -1, np.int32), "springs")])
def test_a_damaged_file(tmp_path, ties, words):
    with pytest.raises(StateError, match=words):
        read(forged(str(tmp_path / "a.npz"), ties=ties))
