"""
Saving the simulation to a file and bringing it back: the particles, the force with all its parameters, the gas and the time,
and whatever else the caller wants to find again (camera, colours).

The file is an .npz without compression, which any NumPy can open: "pos", "vel" and "masses" with 17 bytes per particle in
all, "ties" with 8 more if they are springs, and "meta", the rest as JSON text. describe(), collect() and restore() work on an
engine. write() and read() know neither the engine nor the GPU, so they may run in a thread. A file may come from anywhere, so
read() trusts nothing in it: no pickles, and no memory is taken before the file has been found to be as large as it says.
"""
import json
import math
import os
import tokenize
import zipfile
import zlib
from collections.abc import Mapping
from typing import Any, NamedTuple

import numpy as np
import torch

from particle_mesh.number_text import format_number
from particle_mesh.params import PARAMS
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.lattice import lay
from particle_mesh.physics.orbits import CHUNK
from particle_mesh.physics.outcome import OUTSIDE, Outcome
from particle_mesh.physics.pins import Pin, Pins
from particle_mesh.physics.registry import GAS_MODELS, POTENTIALS
from particle_mesh.physics.scene_table import set_force
from particle_mesh.physics.solver_switch import hold_together, some
from particle_mesh.settings import SOLVERS, Settings

VERSION = 1
SUFFIX = ".npz"
MAX_META = 1 << 20              # bytes of the JSON text
LARGEST = 1e12                  # number in it: anything beyond makes no sense, and would overflow float32 further on
MOST_CROWDED = 2 ** 31 - 1      # potentials.Crowding rounds to int32
PIN_SHARE = 0.1                 # of the particles that the solver has room for: no pin is heavier
BLOCK = 1 << 22                 # bytes that are written in one go
NO_GAS_WITH_SPRINGS = "Gas pressure is off: there is none with springs"
RENAMED = {"harmonic": "springs"}       # forces of older files, and what has taken their place
_ARRAYS = {"pos": (np.dtype("<f4"), 2), "vel": (np.dtype("<f4"), 2), "masses": (np.dtype("int8"), 1)}     # (dtype, axes)
_TIES = np.dtype("<i4"), 2      # of "ties", which only a scene of springs has: ParticleStore.ties


class StateError(Exception):
    """A file cannot be read or written. Its text is one sentence for the user."""


class SavedState(NamedTuple):
    version: int
    potential: str                      # a key of registry.POTENTIALS
    gas: str                            # a key of registry.GAS_MODELS
    params: Mapping[str, float]         # by ParamSpec.key, those that belong to the engine
    solver: str                         # "pm" or "nbody". restore() takes the one that the engine has
    world: tuple[float, float]          # its width and height
    sim_time: float
    crowding: tuple[float, float] | None        # potentials.Crowding: the side of its tiles and what it held
    pos: np.ndarray                     # (n, 2) float32
    vel: np.ndarray
    masses: np.ndarray                  # (n,) int8, +1 or -1
    view: Mapping[str, float | str]     # the caller's, only stored. True and False are fine, too
    pins: tuple[tuple[float, float, float], ...] = ()       # x, y, mass: physics.pins.Pin. Files from before have none
    walls: float = 0.0                  # the side of the box that they are in now: physics.box.Box. 0: they are in none
    ties: np.ndarray | None = None      # (n, 2) int32. None: nobody is joined to anybody, or it is not known who


# ---------------------------------------------------------------------- the engine's side

def describe(engine: SimulationEngine, view: Mapping[str, float | str]) -> SavedState:
    """Everything but the particles and how crowded they are, which only the GPU knows exactly. Waits for nothing."""
    params = {key: float(getattr(engine, spec.attribute)) for key, spec in engine.settings.params.items()
              if spec.owner == "engine"}
    nothing = (np.zeros((0, 2)[:axes], dtype) for dtype, axes in _ARRAYS.values())
    return SavedState(VERSION, engine.potential_type, engine.pressure_model, params, engine.solver.key,
                      (float(engine.universe_w), float(engine.universe_h)), float(engine.sim_time), None, *nothing, dict(view),
                      tuple(tuple(map(float, pin)) for pin in engine.pins.items),
                      float(engine.box.side or max(engine.particles.size)) if engine.walls else 0.0)


def crowded(tile: float | None, held: float) -> tuple[float, float] | None:
    """SavedState.crowding, from what potentials.Crowding.save() gives."""
    return None if tile is None else (float(tile), float(held))


def collect(engine: SimulationEngine, view: Mapping[str, float | str]) -> SavedState:
    """A copy of everything, on the host. Waits for the GPU, and drops the particles that have left the mesh. ui.store does it
    without either."""
    engine.settle()
    n = engine.num_active
    pos, vel, masses, *ties = (t[:n].to("cpu", copy=True).numpy() for t in engine.particles.arrays)
    tile, held, _ = engine.crowding.save()
    return describe(engine, view)._replace(crowding=crowded(tile, held), pos=pos, vel=vel, masses=masses,
                                           ties=ties[0] if ties else None)


def refusal(state: SavedState, settings: Settings) -> str:
    """Why an engine with these settings cannot go on with this. "": it can."""
    count, near = len(state.pos), POTENTIALS[state.potential].near
    capacity, what = (settings.springs_capacity, "particles with springs") if near else (settings.capacity, "atoms")
    if count <= capacity or not POTENTIALS[state.potential].lattice or _has_to_be_laid(state):
        return ""
    return f"It has {format_number(count)} {what}, and there is room for {format_number(capacity)}. A part of " + (
        "a blob is not the same" if near else "a crystal is none")


def _has_to_be_laid(state):
    """Springs from a file that does not say who is joined to whom: one from before, when every pair was."""
    return POTENTIALS[state.potential].near and state.ties is None


def restore(engine: SimulationEngine, state: SavedState) -> Outcome:
    """
    Replace everything by a saved state. One edit: the caller records it for undo. In a world of another size the middle
    stays the middle, and what lies outside is left out. If the rest do not all fit, a random choice of them is taken, and the
    force is made stronger so that they move as all of them would. The outcome's reason says so, and which parameters are beyond
    the configured range. Nothing changes if refusal() has something to say. Springs without ties become one body (lattice.lay).
    """
    room, laid = engine.capacity(state.potential), _has_to_be_laid(state)
    if reason := refusal(state, engine.settings):
        return Outcome(len(state.pos), 0, reason)
    pos, keep = torch.from_numpy(state.pos), None
    shift = [(now - then) / 2.0 for now, then in zip((engine.universe_w, engine.universe_h), state.world, strict=True)]
    if any(shift):
        pos = pos + torch.tensor(shift, dtype=pos.dtype)
    inside = engine.particles.on_mesh(pos)
    reasons, wanted, there = [], len(pos), int(inside.sum())
    if there < wanted:
        keep = inside.nonzero().squeeze(1)
        reasons.append(OUTSIDE if there == 0 else
                       f"{format_number(wanted - there)} of {format_number(wanted)} particles are outside this world")
    room = there if laid else min(there, room)
    if room < there:
        chosen = some(there, room, pos.device)
        keep = chosen if keep is None else keep[chosen]
        reasons.append(f"{format_number(room)} of {format_number(there)} particles, thinned out to fit")
    rows = (pos, torch.from_numpy(state.vel), torch.from_numpy(state.masses))
    if state.ties is not None:
        rows += (torch.from_numpy(state.ties),)
    if keep is not None:
        rows = tuple(t[keep] for t in rows)

    engine.clear()
    specs = engine.settings.params
    reasons += [f"{specs[key].label} {specs[key].text(state.params[key])} is beyond the range here"
                for key in set_force(engine, state.potential, state.gas, state.params)]
    if state.gas != engine.pressure_model:
        reasons.append(NO_GAS_WITH_SPRINGS if engine.potential.near else "Gas pressure is off: only the mesh has it")
    engine.pins.items = _pins(engine, state.pins, shift)
    if room < there:
        reasons += hold_together(engine, there, room, rows[1])
        engine.pins.scale(room / there)
        engine.precompute_kernel()
    if laid:
        room = lay(engine, rows[0])
        reasons.append("Its springs were of an older kind: all of it is one blob now, at rest")
    else:
        for piece in zip(*(t.split(CHUNK) for t in rows), strict=True):     # at once, they would be on the device twice
            engine.particles.append(*(t.to(engine.device) for t in piece))
    if state.ties is not None and len(state.ties):
        engine.editor.new_body(known=int(state.ties[:, 0].max()) // 2)
    engine.sim_time = state.sim_time
    engine.walls = state.walls > 0.0
    engine.box.place(engine, max(state.walls, engine.box.goal(engine)) if engine.walls else 0.0)
    if state.crowding is not None:
        tile, held = state.crowding
        engine.crowding.restore((tile, torch.tensor(held, device=engine.device), round(held)))
    return Outcome(wanted, room, ". ".join(reasons))


def _pins(engine, saved, shift):
    """Those that are in this world and can act under this force."""
    if engine.potential.lattice:
        return ()
    most, charged = PIN_SHARE * engine.capacity(), engine.potential.uses_charge
    there = [Pin(x + shift[0], y + shift[1], min(max(mass, -most), most) if charged else min(abs(mass), most))
             for x, y, mass in saved]
    return tuple(pin for pin in there if 0.0 <= pin.x < engine.universe_w and 0.0 <= pin.y < engine.universe_h and pin.mass)


# ---------------------------------------------------------------------- the file

def write(state: SavedState, path: str) -> None:
    """Under another name first, so that nothing that goes wrong can harm an older file. StateError if it cannot be
    written, or if read() would not take it back."""
    meta = {name: value for name, value in state._asdict().items() if name not in _ARRAYS and name != "ties"}
    try:
        text = json.dumps({**meta, "params": dict(state.params), "view": dict(state.view)})
    except TypeError as error:
        raise StateError(f"It cannot be saved: {error}") from error
    _read_meta(text.encode())
    part = path + ".part"
    try:
        with open(part, "wb") as file:
            with zipfile.ZipFile(file, "w", zipfile.ZIP_STORED) as archive:
                _write_array(archive, "meta", np.frombuffer(text.encode(), dtype=np.uint8))
                for name, (dtype, _) in _ARRAYS.items():
                    _write_array(archive, name, np.ascontiguousarray(getattr(state, name), dtype))
                if state.ties is not None:
                    _write_array(archive, "ties", np.ascontiguousarray(state.ties, _TIES[0]))
            file.flush()
            os.fsync(file.fileno())             # on the disk before it takes the place of the older one
        os.replace(part, path)
    except OSError as error:
        raise StateError(f"It cannot be saved: {error.strerror or error}") from error
    finally:
        if os.path.exists(part):
            _try_remove(part)


def _write_array(archive, name, array):
    """As np.savez does, but in small blocks and without a copy of each, for which Python would stand still: this runs beside the
    frames."""
    with archive.open(name + ".npy", "w", force_zip64=True) as stream:
        np.lib.format.write_array_header_1_0(stream, np.lib.format.header_data_from_array_1_0(array))
        data = memoryview(array).cast("B") if array.size else b""
        for start in range(0, len(data), BLOCK):
            stream.write(data[start:start + BLOCK])


def _try_remove(path):
    try:
        os.remove(path)
    except OSError:
        pass


def read(path: str) -> SavedState:
    """StateError if it is not a state of this program that is complete and makes sense."""
    try:
        with zipfile.ZipFile(path) as archive:
            size = os.path.getsize(path)
            meta = _read_meta(_read_array(archive, "meta", np.dtype(np.uint8), 1, size).tobytes())
            arrays = {name: _read_array(archive, name, *form, size) for name, form in _ARRAYS.items()}
            if "ties.npy" in archive.namelist():
                arrays["ties"] = _read_array(archive, "ties", *_TIES, size)
    except OSError as error:
        raise StateError(f"The file cannot be opened: {error.strerror or error}") from error
    except (zipfile.BadZipFile, zlib.error, EOFError, ValueError, RuntimeError) as error:       # all that zipfile raises
        raise StateError("This is not a saved simulation, or the file is damaged") from error
    except MemoryError as error:
        raise StateError("There is not enough memory for this file") from error
    _check_particles(arrays, POTENTIALS[meta["potential"]].uses_charge)
    return SavedState(**meta, **arrays)


def _read_array(archive, name, dtype, axes, file_size):
    """One array. Its size is known to be right before any memory is taken: a few bytes can claim to be terabytes."""
    damaged = StateError(f"The file is damaged: \"{name}\" is not what it should be")
    try:
        info = archive.getinfo(name + ".npy")
    except KeyError:
        raise StateError(f"The file is not a saved simulation: it has no \"{name}\"") from None
    if info.compress_type != zipfile.ZIP_STORED or info.file_size != info.compress_size or info.file_size > file_size \
            or (name == "meta" and info.file_size > MAX_META):
        raise damaged
    try:
        with archive.open(info) as stream:
            version = np.lib.format.read_magic(stream)
            header = {(1, 0): np.lib.format.read_array_header_1_0, (2, 0): np.lib.format.read_array_header_2_0}[version]
            shape, _, found = header(stream)
            taken = stream.tell() + math.prod(shape) * found.itemsize
            if found != dtype or len(shape) != axes or shape[1:] != (2,) * (axes - 1) or taken != info.file_size:
                raise damaged
        with archive.open(info) as stream:
            return np.lib.format.read_array(stream, allow_pickle=False)
    except (ValueError, KeyError, TypeError, SyntaxError, tokenize.TokenError) as error:        # of the header or the array
        raise damaged from error


def _read_meta(text: bytes) -> dict[str, Any]:
    """The checked fields of a SavedState but the arrays."""
    try:
        meta = json.loads(text.decode())
    except ValueError as error:
        raise StateError("The file is damaged: its description cannot be read") from error
    if not isinstance(meta, dict) or not isinstance(meta.get("version"), int):
        raise StateError("The file does not say which version it is")
    if meta["version"] != VERSION:
        newer = "a newer" if meta["version"] > VERSION else "an unknown"
        raise StateError(f"The file was saved by {newer} version of this program")
    meta["potential"] = RENAMED.get(str(meta.get("potential")), meta.get("potential"))
    for name, table in (("potential", POTENTIALS), ("gas", GAS_MODELS), ("solver", SOLVERS)):
        if not isinstance(meta.get(name), str) or meta[name] not in table:
            raise StateError(f"The file has an unknown {name}: {str(meta.get(name))[:40]!r}")
    params, view, world, crowding = (meta.get(name) for name in ("params", "view", "world", "crowding"))
    if not isinstance(params, dict) or not all(map(_is_number, params.values())):
        raise StateError("The file has parameters that are not numbers")
    if not isinstance(view, dict) or not all(isinstance(value, (str, bool)) or _is_number(value) for value in view.values()):
        raise StateError("The file has view settings that make no sense")
    if not _is_pair(world) or min(world) <= 0.0:
        raise StateError("The file has a world without a size")
    if not _is_number(meta.get("sim_time")):
        raise StateError("The file has no valid time")
    if crowding is not None and not (_is_pair(crowding) and crowding[0] > 0.0 and 1.0 <= crowding[1] <= MOST_CROWDED):
        raise StateError("The file has a crowding that makes no sense")
    pins = meta.get("pins", [])
    if not isinstance(pins, list) or len(pins) > Pins.MOST or not all(map(_is_pin, pins)):
        raise StateError("The file has pinned masses that make no sense")
    walls = meta.get("walls", 0.0)
    if not _is_number(walls) or walls < 0.0:
        raise StateError("The file has walls that make no sense")
    known = {key: float(value) for key, value in params.items() if key in PARAMS and PARAMS[key].owner == "engine"}
    return {"version": VERSION, "potential": meta["potential"], "gas": meta["gas"], "params": known, "solver": meta["solver"],
            "world": tuple(map(float, world)), "sim_time": float(meta["sim_time"]),
            "crowding": crowding and tuple(map(float, crowding)), "view": view,
            "pins": tuple(tuple(map(float, pin)) for pin in pins), "walls": float(walls)}


def _is_number(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and abs(value) <= LARGEST      # false for NaN


def _is_pair(value):
    return isinstance(value, list) and len(value) == 2 and all(map(_is_number, value))


def _is_pin(value):
    return isinstance(value, list) and len(value) == 3 and all(map(_is_number, value))


def _check_particles(arrays, charged):
    if len({len(array) for array in arrays.values()}) != 1:
        raise StateError("The file is damaged: it has more positions than velocities or masses, or fewer")
    if "ties" in arrays and (arrays["ties"][:, 0] < 0).any():
        raise StateError("The file has springs that make no sense")
    if not all(np.isfinite(arrays[name]).all() for name in ("pos", "vel")):
        raise StateError("The file has particles whose place or speed is not a number")
    if not (np.abs(arrays["masses"]) == 1).all() or (not charged and (arrays["masses"] < 0).any()):
        raise StateError("The file has particles with an impossible mass")
