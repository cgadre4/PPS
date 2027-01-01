"""Saving and opening: nothing changes on the way, and a file that is not right does no harm."""
import dataclasses
import json
import math
import os
import pickle
import zipfile

import numpy as np
import pytest
import torch

from particle_mesh.physics import state_io
from particle_mesh.physics.state_io import SavedState, StateError, collect, read, restore, write
from support import DEVICE, TEST_SETTINGS, WORLD_H, WORLD_W, add_disk

DT = 1.0 / 120.0
CX, CY = WORLD_W / 2, WORLD_H / 2
VIEW = {"zoom": 2.5, "cam_x": -3.0, "palette": "Ice", "color_by": "speed", "show_potential": True}


def state(n=5, **values):
    """A small valid one."""
    rng = np.random.default_rng(0)
    return SavedState(**{
        "version": 1, "potential": "gravity", "gas": "none", "params": {"gravity": 2.0}, "solver": "pm",
        "world": (float(WORLD_W), float(WORLD_H)), "sim_time": 1.5, "crowding": None,
        "pos": (rng.random((n, 2)) * 1000.0 + 3000.0).astype(np.float32), "vel": rng.random((n, 2)).astype(np.float32),
        "masses": np.ones(n, np.int8), "view": {}, **values})


@pytest.fixture
def path(tmp_path):
    return str(tmp_path / "scene.npz")


@pytest.mark.parametrize("potential", ["gravity", "coulomb", "lennard_jones"])
def test_a_round_trip(make_engine, path, potential):
    """Particles, force, parameters, gas and time are the same, and so is what happens next."""
    engine = make_engine(5000)
    engine.set_potential(potential)
    engine.set_pressure_model("polytropic")
    for key, value in (("gravity", 1.25), ("sigma", 33.0), ("polytropic_gamma", 1.4), ("gravity_range", 700.0),
                       ("softening_length", 3.0), ("friction", 0.2)):
        engine.set_param(key, value)
    engine.precompute_kernel()
    engine.pos[7, 0], engine.vel[7, 0] = 1.0, -1e5          # one that leaves
    for _ in range(5):
        engine.step(DT)
    write(collect(engine, VIEW), path)
    assert os.listdir(os.path.dirname(path)) == ["scene.npz"]
    saved = read(path)
    assert saved.view == VIEW and saved.solver == "pm" and saved.world == (WORLD_W, WORLD_H)
    assert len(saved.pos) == engine.num_active == 4999

    other = make_engine(300)
    version = other.scene_version
    assert restore(other, saved) == (4999, 4999, "", None)
    assert other.scene_version > version and other.num_active == 4999 and other.sim_time == engine.sim_time
    assert other.potential_type == potential and other.pressure == engine.pressure
    assert other.force_params == engine.force_params and other.friction == engine.friction
    for name in ("pos", "vel", "masses"):
        assert torch.equal(getattr(other, name)[:4999], getattr(engine, name)[:4999])
    for _ in range(10):
        engine.step(DT)
        other.step(DT)
    assert float((other.pos[:4999] - engine.pos[:4999]).abs().max()) < 0.05
    assert float((engine.pos[:4999] - torch.from_numpy(saved.pos).to(DEVICE)).norm(dim=1).max()) > 0.1


def test_the_kernel_is_the_right_one_at_once(make_engine):
    """Although the one for a slider that was moved and moved back is still being built."""
    engine = make_engine(500)
    saved = collect(engine, {})
    engine.set_param("gravity_range", 500.0)
    engine.step(DT)
    engine.set_param("gravity_range", 1e9)
    restore(engine, saved)
    for _ in range(6):
        engine.step(DT)
        assert engine.solver.kernel_params == engine.potential.shape(engine.force_params)


def test_it_comes_back_in_pieces(make_engine, monkeypatch):
    monkeypatch.setattr(state_io, "CHUNK", 7)
    engine, saved = make_engine(3), state(30)
    assert restore(engine, saved).done == engine.num_active == 30
    assert np.array_equal(engine.pos[:30].cpu().numpy(), saved.pos)
    assert np.array_equal(engine.vel[:30].cpu().numpy(), saved.vel)


def test_a_copy_does_not_follow_the_engine(make_engine):
    engine = make_engine(100)
    saved = collect(engine, {})
    before = saved.pos.copy()
    engine.pos[:100] += 5.0
    assert np.array_equal(saved.pos, before)


def test_disks_that_wait_for_their_speeds_get_them(make_engine):
    engine = make_engine(0)
    add_disk(engine, CX, CY, 200.0, 5000, vel_mult=1.0)
    assert (np.linalg.norm(collect(engine, {}).vel, axis=1) > 1.0).mean() > 0.99


def test_nothing_can_be_saved_as_well(make_engine, path):
    write(collect(make_engine(0), {}), path)
    engine = make_engine(50)
    assert restore(engine, read(path)).done == 0 and engine.num_active == 0
    engine.step(DT)


def test_parameters_that_are_missing_or_out_of_range(make_engine, path):
    write(state(params={"gravity": 1e9, "spring_k": 2.0, "of_the_future": 3.0, "exposure": 2.0}), path)
    saved, engine = read(path), make_engine(10)
    assert dict(saved.params) == {"gravity": 1e9, "spring_k": 2.0}
    engine.set_param("friction", 3.0)
    outcome = restore(engine, saved)
    params = TEST_SETTINGS.params
    assert engine.G == params["gravity"].high and engine.spring_k == 2.0 and engine.friction == params["friction"].default
    assert outcome.done == 5 and outcome.reason == "Gravity 1 G is beyond the range here"


def test_another_world(make_engine, path):
    """The middle stays the middle, and what does not fit is left out."""
    small = dataclasses.replace(TEST_SETTINGS, grid_w=1024, grid_h=1024)
    pos = np.array([[CX, CY], [CX + 100.0, CY - 50.0], [10.0, CY]], dtype=np.float32)
    write(state(3, pos=pos), path)
    engine = make_engine(0, settings=small)
    outcome = restore(engine, read(path))
    assert outcome[:3] == (3, 2, "1 of 3 particles are outside this world")
    middle = small.grid.world_w / 2
    assert engine.pos[:2].tolist() == [[middle, middle], [middle + 100.0, middle - 50.0]]
    engine = make_engine(0, settings=small)
    assert restore(engine, state(2, pos=pos[[2, 2]]))[1:3] == (0, "Outside the mesh")


def test_more_than_fit(make_engine):
    """A random choice, in the old order."""
    engine = make_engine(0, "nbody", nbody_max_particles=1000)
    saved = state(3000)
    outcome = restore(engine, saved)
    assert outcome[:3] == (3000, 1000, "1000 of 3000 particles, thinned out to fit") and engine.num_active == 1000
    rows = [np.flatnonzero((saved.pos == row).all(axis=1))[0] for row in engine.pos[:1000].cpu().numpy()]
    assert rows == sorted(rows) and 1300 < np.mean(rows) < 1700
    assert np.array_equal(engine.vel[:1000].cpu().numpy(), saved.vel[rows])


# ---- broken files

def forged(path, changes=None, **arrays):
    """A file with other contents than write() would let through."""
    valid = state()
    fields = {name: value for name, value in valid._asdict().items() if name not in ("pos", "vel", "masses")}
    text = json.dumps({**fields, **(changes or {})})
    contents = {"meta": np.frombuffer(text.encode(), np.uint8), "pos": valid.pos, "vel": valid.vel, "masses": valid.masses}
    contents = {name: value for name, value in {**contents, **arrays}.items() if value is not None}
    np.savez(path, **contents)
    return path


def bad_array(array, index, value):
    array = array.copy()
    array[index] = value
    return array


FORGERIES = {
    "version": ({"version": 2}, "newer version"),
    "no version": ({"version": None}, "which version"),
    "potential": ({"potential": "magic"}, "unknown potential"),
    "gas": ({"gas": ["none"]}, "unknown gas"),
    "solver": ({"solver": "fast"}, "unknown solver"),
    "text as a parameter": ({"params": {"gravity": "2"}}, "not numbers"),
    "NaN as a parameter": ({"params": {"gravity": math.nan}}, "not numbers"),
    "no parameters": ({"params": None}, "not numbers"),
    "world": ({"world": [0.0, 100.0]}, "without a size"),
    "half a world": ({"world": [100.0]}, "without a size"),
    "time": ({"sim_time": math.inf}, "time"),
    "view": ({"view": {"zoom": [1]}}, "view"),
    "crowding": ({"crowding": [40.0, 0.0]}, "crowding"),
    "more atoms than there can be": ({"crowding": [40.0, 1e11]}, "crowding"),
    "a world beyond float32": ({"world": [1e39, 1e39]}, "without a size"),
    "a number of 400 digits": ({"params": {"gravity": 10 ** 400}}, "not numbers"),
}


@pytest.mark.parametrize("name", FORGERIES)
def test_a_wrong_description(path, name):
    changes, words = FORGERIES[name]
    with pytest.raises(StateError, match=words):
        read(forged(path, changes))


@pytest.mark.parametrize("name,array,words", [
    ("pos", state().pos[:, :1], "pos"), ("pos", state().pos.astype(np.float64), "pos"), ("pos", state().pos.ravel(), "pos"),
    ("vel", state().vel[:3], "more positions"), ("masses", state().masses.astype(np.int32), "masses"),
    ("pos", bad_array(state().pos, 3, np.nan), "not a number"), ("vel", bad_array(state().vel, 0, np.inf), "not a number"),
    ("masses", bad_array(state().masses, 1, 0), "impossible mass"), ("masses", -state().masses, "impossible mass"),
    ("pos", None, "no \"pos\""), ("meta", None, "no \"meta\""), ("meta", np.zeros(3, np.uint8), "description"),
    ("meta", np.frombuffer(b"[1, 2]", np.uint8), "version")])
def test_wrong_arrays(path, name, array, words):
    with pytest.raises(StateError, match=words):
        read(forged(path, **{name: array}))


def test_files_of_another_kind(path, tmp_path):
    with pytest.raises(StateError, match="cannot be opened"):
        read(str(tmp_path / "nothing.npz"))
    write(state(1000), path)
    whole = open(path, "rb").read()
    middle = len(whole) // 2
    for contents in (b"", b"hello", whole[:middle], whole[:middle] + b"xxxx" + whole[middle + 4:]):
        with open(path, "wb") as file:
            file.write(contents)
        with pytest.raises(StateError):
            read(path)


def test_a_name_that_is_no_text(path):
    """zipfile decodes the names of what is in the file before anybody asks for one."""
    write(state(), path)
    contents = bytearray(open(path, "rb").read())
    entry = contents.index(b"PK\x01\x02")                               # of the list of contents
    contents[entry + 9] |= 0x08                                         # its name is UTF-8 ...
    contents[entry + 46] = 0xFF                                         # ... which this is not
    with open(path, "wb") as file:
        file.write(contents)
    with pytest.raises(StateError, match="damaged"):
        read(path)


def _member(name, shape, data=b"", dtype="<f4"):
    header = f"{{'descr': '{dtype}', 'fortran_order': False, 'shape': {shape}, }}".encode()
    header += b" " * (-(len(header) + 11) % 64) + b"\n"
    return name + ".npy", b"\x93NUMPY\x01\x00" + len(header).to_bytes(2, "little") + header + data


def test_a_header_that_promises_too_much(path):
    """A few bytes that claim to be terabytes: no memory is taken for them."""
    forged(path)
    with zipfile.ZipFile(path) as archive:
        contents = {name: archive.read(name) for name in archive.namelist()}
    for shape in ((10 ** 12, 2), (10 ** 30, 2), (-1, 2), ("a", 2)):
        with zipfile.ZipFile(path, "w") as archive:
            for name, data in {**contents, **dict([_member("pos", shape, bytes(40))])}.items():
                archive.writestr(name, data)
        with pytest.raises(StateError, match="pos"):
            read(path)
    with zipfile.ZipFile(path, "w") as archive:                             # and one that never ends
        for name, data in {**contents, "pos.npy": contents["pos.npy"].replace(b"}", b" ")}.items():
            archive.writestr(name, data)
    with pytest.raises(StateError, match="pos"):
        read(path)
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as archive:       # the same in a compressed one
        for name, data in {**contents, **dict([_member("pos", (10 ** 6, 2), bytes(8 * 10 ** 6))])}.items():
            archive.writestr(name, data)
    with pytest.raises(StateError):
        read(path)


class _Trap:
    def __reduce__(self):
        return os.mkdir, (os.environ["STATE_IO_TRAP"],)


def test_a_pickle_is_not_opened(path, tmp_path, monkeypatch):
    trap = str(tmp_path / "sprung")
    monkeypatch.setenv("STATE_IO_TRAP", trap)
    trapped = np.empty(5, dtype=object)
    trapped[:] = _Trap()
    np.savez(path, **{name: trapped for name in ("meta", "pos", "vel", "masses")})
    with pytest.raises(StateError):
        read(path)
    with open(path, "wb") as file:
        pickle.dump(_Trap(), file)
    with pytest.raises(StateError):
        read(path)
    assert not os.path.exists(trap)


def test_a_failing_write_leaves_the_old_file_alone(path, monkeypatch):
    write(state(5), path)

    def full(*args, **kwargs):
        args[0].open("half of it", "w").write(b"half of it")
        raise OSError(28, "No space left on device")
    monkeypatch.setattr(state_io, "_write_array", full)
    with pytest.raises(StateError, match="No space left on device"):
        write(state(7), path)
    monkeypatch.undo()
    assert len(read(path).pos) == 5 and os.listdir(os.path.dirname(path)) == ["scene.npz"]
    for view in ({"zoom": math.nan}, {"zoom": torch.ones(1)}, {"zoom": [1.0]}):      # nor does one that could not be read
        with pytest.raises(StateError):
            write(state(7, view=view), path)
    assert len(read(path).pos) == 5
    with pytest.raises(StateError, match="cannot be saved"):
        write(state(5), os.path.join(os.path.dirname(path), "no such folder", "scene.npz"))
