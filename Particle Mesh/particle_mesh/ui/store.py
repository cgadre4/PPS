"""
Saving the scene to a file, opening one again, and pictures of the window. Part of the ui.session.Session.

No frame waits for any of it. A save copies the particles on the device first, which takes a few milliseconds at most, so the
simulation goes on meanwhile. The copy then comes to the host in pieces, one per frame, and a thread puts them together and
writes the file (physics.state_io). The same thread asks for the name of the file, reads, and packs pictures.
"""
import contextlib
import math
import mmap
import os
import shutil
import threading
import time
from collections.abc import Callable
from queue import Empty, SimpleQueue
from typing import TYPE_CHECKING, Any, NamedTuple

import numpy as np
import torch

from particle_mesh.number_text import format_number
from particle_mesh.physics import state_io
from particle_mesh.physics.particles import SavedParticles
from particle_mesh.physics.solver import settings_for
from particle_mesh.physics.state_io import SavedState, StateError
from particle_mesh.render.screenshot import Shot, write_png
from particle_mesh.runtime.device import copy_stream, host_buffer, record_event
from particle_mesh.ui.dialogs import NO_DIALOGS, Dialogs
from particle_mesh.ui.pending import take_state

if TYPE_CHECKING:
    from particle_mesh.ui.session import Session

KIND, PATTERNS = "Scenes", ("*" + state_io.SUFFIX,)
ROW = 17                        # bytes of a particle in a file
PIECE = (16 << 20) // ROW       # particles that come to the host in one frame. Fewer if they have ties as well
SAY_SIZE = 20_000_000           # from so many particles on the user is told how large the file will be
SPARE = 1.2                     # so much more than the file needs has to be free
PATIENCE = 0.5                  # seconds after which the user is told what goes on
ASKS = "A window asks for the file"


class SceneFile:
    """Where a scene is kept. Every scene has one of its own, and undo and redo change it together with the scene (ui.edits),
    so that no scene is ever saved over another one without a question."""

    def __init__(self, path: str | None = None):
        self.path = path                        # None: it has neither been saved nor opened


class _Save(NamedTuple):
    """What a save is about, as it was when it began."""
    path: str
    file: SceneFile             # of the scene
    state: SavedState           # without the particles
    copy: SavedParticles        # on the device
    crowding: tuple             # of potentials.Crowding.save()


class _Gathered:
    """The particles of a save on the host. Only the thread writes to it."""

    def __init__(self, count: int, world: tuple[float, float], tied: bool = False):
        pair = count, 2
        self.arrays = tuple(_mapped(shape, dtype) for shape, dtype in
                            ((pair, np.float32), (pair, np.float32), ((count,), np.int8), (pair, np.int32))[:3 + tied])
        self.count = self.seen = 0          # of the particles so far: those that are on the mesh, and all
        self._world = np.array(world, np.float32)

    def add(self, buffer: torch.Tensor, rows: int) -> None:
        """A piece as _Pieces has laid it out. Those that have left the mesh have no place in a file."""
        data, start = buffer.numpy(), 0
        parts = []
        for array in self.arrays:
            size = rows * array[:1].nbytes
            parts.append(data[start:start + size].view(array.dtype).reshape(rows, *array.shape[1:]))
            start += size
        there = ((parts[0] >= 0.0) & (parts[0] < self._world)).all(axis=1)
        kept = int(np.count_nonzero(there))
        for array, part in zip(self.arrays, parts, strict=True):
            place = array[self.count:self.count + kept]
            if kept == rows:
                np.copyto(place, part)
            else:
                np.compress(there, part, axis=0, out=place)
        self.count, self.seen = self.count + kept, self.seen + rows


def _mapped(shape, dtype):
    """An array with memory of its own from the system. NumPy gives up gigabytes of its own kind with Python's lock held, and
    a frame waits for as long as that takes."""
    size = math.prod(shape)
    memory = mmap.mmap(-1, max(size * np.dtype(dtype).itemsize, 1))
    return np.frombuffer(memory, dtype, size).reshape(shape)


class _Pieces:
    """Brings the copy of a save to the host through two buffers, without waiting for the device."""

    def __init__(self, save: _Save, buffers: list[torch.Tensor], hand_over: Callable[[torch.Tensor, int], None]):
        self._save, self._hand_over = save, hand_over
        self.count, self.begun, self.arrived = len(save.copy.pos), 0, 0
        self._device = save.copy.pos.device
        self._ready = record_event(self._device)            # once the copies on the device are made
        self._under_way: list[tuple[torch.Tensor, int, Any]] = []
        self.free: SimpleQueue[torch.Tensor] = SimpleQueue()
        for buffer in buffers:
            self.free.put(buffer)

    def go_on(self, wait: bool = False) -> bool:
        """Once per frame. Returns whether all of them have been handed over."""
        while self._under_way and (wait or self._under_way[0][2] is None or self._under_way[0][2].query()):
            buffer, rows, event = self._under_way.pop(0)
            if event is not None:
                event.synchronize()
            self.arrived += rows
            self._hand_over(buffer, rows)
        if self.begun < self.count:
            try:
                buffer = self.free.get(block=wait)
            except Empty:
                return False
            self._under_way.append(self._begin(buffer))
        if self.arrived < self.count:
            return False
        self._hand_over = None              # with that the thread alone has the arrays. It takes a while to give them up
        return True

    def _begin(self, buffer):
        arrays, stream = self._save.copy.arrays, copy_stream(self._device)
        rows = min(PIECE * ROW // sum(t[:1].nbytes for t in arrays), self.count - self.begun)
        part = slice(self.begun, self.begun + rows)
        self.begun += rows
        with torch.cuda.stream(stream) if stream is not None else contextlib.nullcontext():
            if stream is not None:
                stream.wait_event(self._ready)
            start = 0
            for tensor in arrays:
                data = tensor[part].contiguous().view(torch.uint8).view(-1)
                buffer[start:start + len(data)].copy_(data, non_blocking=buffer.is_pinned())
                start += len(data)
            return buffer, rows, record_event(self._device)


class Store:
    def __init__(self, dialogs: Dialogs = NO_DIALOGS, pictures_folder: str | None = None):
        """pictures_folder: where pictures of the window go. None: nowhere. Only app.main() knows that of the user."""
        self.owner: int | None = None           # the handle of our window, for the dialogs. ui.win32 has it
        self.dialogs = dialogs
        self.pictures_folder = pictures_folder
        self.file = SceneFile()                 # of the present scene
        self._lost = False                      # a save has failed since finish() began
        self._what = ""                         # it is doing, in a sentence without its end
        self._since = 0.0                       # when that began
        self._said = ""                         # the message about it
        self._next: Callable[[Session], None] | None = None     # what poll() tries in every frame
        self._pieces: _Pieces | None = None
        self._buffers: list[torch.Tensor] = []
        self._jobs: SimpleQueue[tuple[Callable[[], Any], Callable[..., None]]] = SimpleQueue()
        self._done: SimpleQueue[tuple[Callable[..., None], Any]] = SimpleQueue()
        self._thread: threading.Thread | None = None
        self._waits = 0                         # pictures and settings that are not written yet

    # ------------------------------------------------------------------ what the user asks for

    @property
    def busy(self) -> str:
        """What it is doing, with per cent if that is known. "": nothing. Pictures do not count."""
        pieces = self._pieces
        return f"{self._what}, {pieces.arrived / max(pieces.count, 1):.0%}" if self._what and pieces else self._what

    @property
    def path(self) -> str | None:
        """Where the present scene is saved, if it is."""
        return self.file.path

    def save(self, session: "Session", path: str | None = None) -> None:
        """Save the scene as it is in the first frame in which every particle has its speed. None: the user says where."""
        if self._is_free(session):
            name = os.path.basename(self.path or "") or "Scene" + state_io.SUFFIX
            bytes_needed = session.engine.particles.nbytes
            self._begins(f"Saving {os.path.basename(path)}" if path else ASKS)
            self._start(lambda: self._prepare(path, name, bytes_needed), self._prepared)

    def open(self, session: "Session", path: str | None = None) -> None:
        """Open a scene, as one edit. None: the user says which."""
        if self._is_free(session):
            self._begins(f"Opening {os.path.basename(path)}" if path else ASKS)
            self._start(lambda: self._read(path), self._has_read)

    def picture(self, session: "Session", panels: bool) -> None:
        """A picture of the window, with the cards or without, as it is in the next frame."""
        folder = self.pictures_folder
        if folder is None:
            raise ValueError("there is no folder for pictures")

        def write(shot: Shot):
            self._waits += 1
            self._start(lambda: write_png(shot, _free_name(folder)), self._has_drawn)
        session.renderer.take_shot(panels, write)

    def write(self, work: Callable[[], None]) -> None:
        """Have the thread write something small that nobody has asked for: only a mistake is said."""
        self._waits += 1
        self._start(work, self._has_written)

    def _is_free(self, session):
        if self._what:
            session.notices.say(f"Still busy: {self.busy[0].lower()}{self.busy[1:]}", "warning")
        return not self._what

    # ------------------------------------------------------------------ once per frame

    def poll(self, session: "Session") -> None:
        """Go on with what there is to do. Before the step of the frame."""
        while True:
            try:
                then, result = self._done.get_nowait()
            except Empty:
                break
            then(session, result)
        if self._next is not None:
            self._next(session)
        if self._what and self._what != ASKS and not self._said and time.perf_counter() - self._since > PATIENCE:
            self._say(session, f"{self._what}...", seconds=60.0)

    def _begins(self, what):
        self._what, self._said, self._since = what, "", time.perf_counter()

    def finish(self, session: "Session") -> bool:
        """Wait until nothing is left to do: the program ends. A window that asks the user something is not waited for. Returns
        False if a save has failed meanwhile."""
        self._lost = False
        while self._waits or self._what.startswith("Saving"):
            session.engine.flush_orbits()           # no step will do it
            self.poll(session)
            time.sleep(0.001)
        return not self._lost

    def _start(self, work, then):
        """work() in the thread, then(session, what it returns) in a frame. A StateError is the result then."""
        self._jobs.put((work, then))
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="store", daemon=True)
            self._thread.start()

    def _run(self):
        while True:
            work, then = self._jobs.get()
            try:
                result = work()
            except StateError as error:
                result = error
            except Exception as error:                      # whatever it is, the program goes on
                result = StateError(f"It did not work: {type(error).__name__}: {error}")
            self._done.put((then, result))
            del work, then, result                          # or it would keep the last scene

    def _say(self, session, text, level="info", seconds=4.0):
        """Takes the place of what was said about it before."""
        session.notices.withdraw(self._said)
        self._said = text
        session.notices.say(text, level, seconds)

    def _over(self, session, text, level="info", seconds=5.0):
        self._what, self._next, self._pieces = "", None, None
        self._say(session, text, level, seconds)

    # ------------------------------------------------------------------ save

    def _prepare(self, path, name, needed):
        """In the thread: (where to, how many bytes are free there), or None: the user has changed his mind."""
        if not self._buffers:                               # the first pinned memory takes a while
            self._buffers = [host_buffer((PIECE * ROW,), torch.uint8) for _ in range(2)]
        if path is None:
            try:
                path = self.dialogs.save(self.owner, "Save the scene", KIND, PATTERNS, name)
            except (OSError, AttributeError) as error:
                raise StateError(f"There is no window to ask for a name: {error}") from None
            if path is None:
                return None
            path = path if os.path.splitext(path)[1] else path + state_io.SUFFIX
        try:
            free = shutil.disk_usage(os.path.dirname(os.path.abspath(path))).free
        except OSError as error:
            raise StateError(f"It cannot be saved there: {error.strerror or error}") from error
        if free < SPARE * needed:
            raise StateError(f"Not saved: the file needs {format_number(needed, 2)}B, and {format_number(free, 2)}B are free "
                             "there")
        return path, free

    def _prepared(self, session, result):
        if result is None:
            self._what = ""
        elif isinstance(result, StateError):
            self._fails(session, str(result))
        else:
            if self._what == ASKS:
                self._begins(f"Saving {os.path.basename(result[0])}")
            self._next = lambda session: self._begin(session, *result)

    def _begin(self, session, path, free):
        """As soon as no particle waits for its speed: a file has no place for that."""
        engine = session.engine
        if engine.orbits.due:
            return
        if engine.hand.holds(engine):
            session.end_drag()                              # what it holds keeps its speed where no file looks for it
        self._next, count = None, engine.num_active
        if count >= SAY_SIZE:
            self._say(session, f"{self._what}: {format_number(ROW * count, 2)}B. {format_number(free, 2)}B are free there",
                      seconds=60.0)
        state, crowding = state_io.describe(engine, session.edits.view()), engine.crowding.save()
        try:
            copy, wait = engine.particles.save(), False
        except torch.OutOfMemoryError:                      # no room for another: this frame lasts until it is on the host
            particles = engine.particles
            pos, vel, masses, *ties = (t[:count] for t in particles.arrays)
            copy, wait = SavedParticles(pos, vel, masses, particles.escaped, 0, *ties), True
        try:
            save, gathered = _Save(path, self.file, state, copy, crowding), _Gathered(count, state.world, copy.ties is not None)
        except (MemoryError, OSError):
            self._fails(session, "Not saved: there is not enough memory for a copy of the scene")
            return
        pieces = self._pieces = _Pieces(save, self._buffers, lambda buffer, rows: self._gather(gathered, buffer, rows))
        was_edited, session.edited = session.edited, False

        def go_on(session):
            if pieces.go_on(wait):
                self._next = None
                self._start(lambda: self._write(save, gathered),
                            lambda session, result: self._saved(session, save.file, result, was_edited))
        self._next = go_on
        while wait and self._next:
            go_on(session)

    def _gather(self, gathered, buffer, rows):
        """Has the thread take the piece, and give the buffer back."""
        pieces = self._pieces

        def work():
            gathered.add(buffer, rows)
            pieces.free.put(buffer)
        self._start(work, lambda session, result: None)

    def _write(self, save, gathered):
        if gathered.seen != len(save.copy.pos):             # what has gone wrong with a piece has been said nowhere
            raise StateError("Not saved: the particles could not be copied")
        tile, held, _ = save.crowding
        pos, vel, masses, *ties = (array[:gathered.count] for array in gathered.arrays)
        crowding = state_io.crowded(tile, held)
        state_io.write(save.state._replace(pos=pos, vel=vel, masses=masses, crowding=crowding, ties=ties[0] if ties else None),
                       save.path)
        return save.path

    def _saved(self, session, file, result, was_edited):
        if isinstance(result, StateError):
            session.edited |= was_edited
            self._fails(session, str(result))
            return
        file.path = result                      # of the scene that it was: there may be another one by now
        self._over(session, f"Saved as {os.path.basename(result)}")

    def _fails(self, session, text):
        self._lost = True
        self._over(session, text, "error", 8.0)

    # ------------------------------------------------------------------ open

    def _read(self, path):
        """In the thread: (path, what is in it), or None: the user has changed his mind."""
        if path is None:
            try:
                path = self.dialogs.open(self.owner, "Open a scene", KIND, PATTERNS)
            except (OSError, AttributeError) as error:
                raise StateError(f"There is no window to ask for a file: {error}") from None
            if path is None:
                return None
            self._begins(f"Opening {os.path.basename(path)}")
        return path, state_io.read(path)

    def _has_read(self, session, result):
        if result is None:
            self._what = ""
        elif isinstance(result, StateError):
            self._over(session, str(result), "error", 8.0)
        else:
            path, state = result
            name = os.path.basename(path)
            if reason := state_io.refusal(state, settings_for(session.settings, state.solver).capacity):
                self._over(session, f"{name} is not opened. {reason}", "warning", 8.0)
                return
            self._over(session, f"{self._what}...")             # the next frame says so, and the one after does it
            session.pending.later(state.solver, lambda: take_state(session, state, SceneFile(path)), self._said)

    # ------------------------------------------------------------------ settings and pictures

    def _has_written(self, session, result):
        self._waits -= 1
        if isinstance(result, StateError):
            session.notices.say(f"The settings are not kept for the next time. {result}", "warning", seconds=8.0)

    def _has_drawn(self, session, result):
        self._waits -= 1
        if isinstance(result, StateError):
            session.notices.say(f"No picture: {result}", "error", seconds=8.0)
        else:                                               # the whole path would take three lines over the scene
            folder = os.path.dirname(os.path.abspath(result)).split(os.sep)[-2:]
            session.notices.say(f"Picture saved in {'/'.join(folder)}", seconds=5.0)


def _free_name(folder):
    """A path in the folder, which is made if it is not there, that no file has yet."""
    os.makedirs(folder, exist_ok=True)
    name = time.strftime("Particle Mesh %Y-%m-%d %H.%M.%S")
    for number in range(1, 10_000):
        path = os.path.join(folder, f"{name}{f' ({number})' if number > 1 else ''}.png")
        if not os.path.exists(path):
            return path
    raise StateError("there is no free name in the folder")
