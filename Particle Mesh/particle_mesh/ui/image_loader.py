"""
Turning pictures into particles, beside the frames: a thread asks for the file, reads it, and makes the points of the
particles. It uses the file dialog, PIL and NumPy, never torch or Taichi. Most of what they do lets go of Python's lock; the
rest comes in small pieces, because the frames have to wait for those.
"""
import contextlib
import glob
import math
import os
import threading
import time
from collections.abc import Callable
from queue import Empty, SimpleQueue
from typing import NamedTuple

import numpy as np
from PIL import Image, ImageOps, UnidentifiedImageError

from particle_mesh.physics.spawner import Lattice
from particle_mesh.ui.dialogs import NO_DIALOGS, Dialogs

IMAGE_PATTERNS = ("*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff", "*.bmp")
LONGEST = 4096                  # pixels that a side of a picture keeps
BAND = 100                      # rows that are worked on in one go
BLOCKS = 64                     # of 16 MB: in such parts PIL takes the memory for its pictures


class SourceImage(NamedTuple):
    """A picture that can be placed."""
    name: str
    path: str
    brightness: np.ndarray      # (rows, columns) float32, 0 to 1, the longest side at most LONGEST
    mean: float                 # of the brightness


class Placement(NamedTuple):
    """Everything about a press that the points depend on."""
    centre: tuple[float, float]     # world units
    size: tuple[int, int]           # width and height in screen pixels
    zoom: float
    density: float                  # particles per screen pixel where the picture is white
    bounds: tuple[float, float, float, float]       # where particles may be: ParticleStore.bounds
    seed: int
    turning: bool = False           # it gets orbit speeds about its centre, if the potential has orbits
    lattice: Lattice | None = None  # for atoms, which must not lie on each other: they take places of it, whatever the density


class Points(NamedTuple):
    """What a placement has become, in random order: (n, 2) float32 world positions, or the (row, column) of n places of its
    lattice."""
    positions: np.ndarray


class Failed(NamedTuple):
    name: str                   # of the picture. "": it has not come that far
    reason: str


class ImageError(Exception):
    """A picture that cannot be had. The message says why."""


def scan_images(folder: str) -> list[str]:
    """The names of the pictures in a folder."""
    return sorted({name for pattern in IMAGE_PATTERNS for name in glob.glob(pattern, root_dir=folder)})


def ask_for_image(dialogs: Dialogs, owner: int | None) -> str | None:
    """The path of a picture that the user picks. None: no picture. owner: the handle of the window that asks."""
    try:
        return dialogs.open(owner, "Choose a picture", "Pictures", IMAGE_PATTERNS)
    except (OSError, AttributeError) as error:
        raise ImageError(f"there is no file dialog ({error}). The list has the pictures of the working folder") from None


@contextlib.contextmanager
def _memory_goes_slowly():
    """The memory of the pictures that are dropped inside is given back afterwards in parts, because Python stands still
    meanwhile: 4 ms for 24 megapixels."""
    core = Image.core
    core.set_blocks_max(BLOCKS)
    try:
        yield
    finally:
        for left in reversed(range(core.get_stats()["blocks_cached"])):
            core.clear_cache(left)
            time.sleep(0.001)               # not 0: the frame that waits would not wake up in time
        core.set_blocks_max(0)


def read_image(path: str) -> SourceImage:
    """ImageError if it cannot be read."""
    with _memory_goes_slowly():
        brightness = _brightness(path)
    return SourceImage(os.path.basename(path), path, brightness, float(brightness.mean()))


def _brightness(path):
    """For SourceImage."""
    try:
        with Image.open(path) as file:
            file.draft("RGB", (LONGEST, LONGEST))           # a JPEG that is much larger is read in half its size
            file.load()
            ImageOps.exif_transpose(file, in_place=True)
            deep = file.mode[0] in "IF"                     # I, I;16, F: grey, with more than 8 bits
            clear = not deep and file.has_transparency_data
            picture = file if deep or clear or file.mode == "RGB" else file.convert("RGB")
    except UnidentifiedImageError:
        raise ImageError("not a picture, or of an unknown kind") from None
    except (OSError, Image.DecompressionBombError) as error:        # missing, cut off, far too large
        # Without its number and the path, which only the texts of the system have
        raise ImageError(getattr(error, "strerror", None) or str(error)) from None
    scale = min(LONGEST / max(picture.size), 1.0)
    width, height = (max(1, round(side * scale)) for side in picture.size)
    brightness = np.empty((height, width), np.float32)
    prepare = _to_8_bits(picture) if deep else _over_black if clear else lambda rows: rows
    for first, rows in _bands(lambda y0, y1: prepare(_rows(picture, y0, y1)), *picture.size, width, height):
        np.mean(np.atleast_3d(rows)[..., :3], axis=2, dtype=np.float32, out=brightness[first:first + BAND])
    brightness /= 255.0
    # The resampling of numbers with a fraction overshoots at sharp edges
    return np.clip(brightness, 0.0, 1.0, out=brightness) if deep else brightness


def _rows(picture, top, bottom):
    return picture.crop((0, top, picture.width, bottom))


def _over_black(rows):
    """What one cannot see is no particles, whatever colour the file has there. "RGBa" has the colours times the opacity;
    Image.alpha_composite would keep Python's lock for milliseconds."""
    return rows.convert("RGBA").convert("RGBa")


def _to_8_bits(picture):
    """A function that brings some rows of a grey picture to 0 to 255, with their fractions: PIL itself would cut off all that
    is brighter. 16 bits have a white of their own. For other numbers it is the largest in the picture, and the smallest is
    black."""
    low, high = 0.0, 65535.0
    if not picture.mode.startswith("I;16"):
        low, high = math.inf, -math.inf
        for top in range(0, picture.height, BAND):
            values = np.asarray(_rows(picture, top, min(top + BAND, picture.height)), np.float32)
            values = values[np.isfinite(values)]
            low, high = min(low, float(values.min(initial=math.inf))), max(high, float(values.max(initial=-math.inf)))
        if not high > low:                      # all of it is the same
            low, high = 0.0, math.inf

    def prepare(rows):
        values = np.nan_to_num((np.asarray(rows, np.float32) - low) * (255.0 / (high - low)), copy=False, nan=0.0)
        return Image.fromarray(np.clip(values, 0.0, 255.0, out=values).astype(np.float32, copy=False))
    return prepare


def _bands(part, width, height, columns, rows):
    """(first row, array) of one band after the other of a picture that is resized from width x height to columns x rows.
    part(top, bottom): some rows of it, as an image. All of it at once would be so much memory to fill and to copy that a
    frame could see it."""
    step = height / rows
    reach = math.ceil(2.0 * max(step, 1.0)) + 1             # so far around it bicubic resampling looks
    for first in range(0, rows, BAND):
        end = min(first + BAND, rows)
        above, below = max(int(first * step) - reach, 0), min(math.ceil(end * step) + reach, height)
        box = 0, first * step - above, width, min(end * step, height) - above
        yield first, np.asarray(part(above, below).resize((columns, end - first), Image.Resampling.BICUBIC, box))


def places_of(image: SourceImage, placement: Placement) -> np.ndarray:
    """Like points_of() for a placement with a lattice: the (n, 2) rows and columns of the places that get an atom. Where the
    picture is white that is every one, and fewer where it is darker."""
    lattice = placement.lattice
    width, height = (side / placement.zoom for side in placement.size)
    left, top = placement.centre[0] - width / 2, placement.centre[1] + height / 2
    low_x, low_y, high_x, high_y = placement.bounds
    sites = lattice.within(max(left, low_x), max(top - height, low_y), min(left + width, high_x), min(top, high_y))
    # About one pixel for each place, or fine lines would come and go
    columns, rows = (max(1, min(round(side / lattice.spacing), LONGEST)) for side in (width, height))
    whole, brightness = image.brightness.shape[::-1], np.empty((rows, columns), np.float32)
    for first, band in _bands(lambda y0, y1: Image.fromarray(image.brightness[y0:y1]), *whole, columns, rows):
        brightness[first:first + len(band)] = band
    x, y = lattice.middles(sites)
    column, row = ((along * count).astype(np.int64).clip(0, count - 1)
                   for along, count in (((x - left) / width, columns), ((top - y) / height, rows)))
    random = np.random.default_rng(placement.seed)
    return random.permutation(sites.T[random.random(len(x)) < brightness[row, column]])


def points_of(image: SourceImage, placement: Placement, wanted: Callable[[], bool] = lambda: True) -> np.ndarray:
    """
    The particles that a picture stands for: at random, `density` per screen pixel on average where it is white and fewer
    where it is darker. Only those within the bounds. They are in random order, so that any first part of them shows the whole
    picture. (n, 2) float32 world positions. wanted: asked again and again; once it says no, there are none.
    """
    if placement.lattice:
        return places_of(image, placement)
    (columns, rows), pixel = placement.size, 1.0 / placement.zoom
    low, high = placement.bounds[:2], placement.bounds[2:]
    left, top = placement.centre[0] - columns / 2 * pixel, placement.centre[1] + rows / 2 * pixel
    x, y = left + (np.arange(columns) + 0.5) * pixel, top - (np.arange(rows) + 0.5) * pixel
    within, most = (x >= low[0]) & (x < high[0]), np.subtract(high, 0.001, dtype=np.float32)
    random, parts = np.random.default_rng(placement.seed), [np.empty((0, 2), np.float32)]
    whole = image.brightness.shape[::-1]
    for first, brightness in _bands(lambda y0, y1: Image.fromarray(image.brightness[y0:y1]), *whole, columns, rows):
        if not wanted():
            return parts[0]
        # The resampling overshoots at sharp edges
        amount = np.clip(brightness, 0.0, 1.0) * np.float32(placement.density)
        amount *= within
        below = y[first:first + BAND]
        amount[(below < low[1]) | (below >= high[1])] = 0.0
        # 2.3 particles per pixel are 2, and in three out of ten pixels a third one
        amount += random.random(amount.shape, np.float32)
        counts = amount.astype(np.int32).ravel()
        filled = np.flatnonzero(counts)
        row, column = np.divmod(np.repeat(filled, counts[filled]), columns)
        points = np.empty((len(row), 2), np.float32)
        points[:, 0] = left + (column + random.random(len(row))) * pixel
        points[:, 1] = top - (first + row + random.random(len(row))) * pixel
        parts.append(np.clip(points, np.float32(low), most, out=points))
    points = np.concatenate(parts)
    # NumPy sorts numbers of 16 bits by counting them, which is much quicker than shuffling the points
    order = np.argsort(random.integers(0, 1 << 16, len(points), np.uint16), kind="stable")
    return np.take(points, order, axis=0)


class _Job:
    """What the thread is asked for. Whoever has asked can take it back: `wanted`."""

    def __init__(self, name, work=None):
        self.name, self.work, self.wanted = name, work, True


class ImageLoader:
    """Does one job after the other. Nothing here waits for the thread."""

    def __init__(self, dialogs: Dialogs = NO_DIALOGS, read: Callable[[str], SourceImage] = read_image,
                 make: Callable[..., np.ndarray] = points_of):
        """read, make: what comes of a file and of a placement (for tests to replace)."""
        self.owner: int | None = None           # the handle of our window, for the dialog. ui.win32 has it
        self.dialogs = dialogs
        self._read, self._make = read, make
        Image.preinit()                         # imports what reads the usual kinds, or the first picture would
        self._image: SourceImage | None = None                  # the last one that poll() has returned
        self._opening: _Job | None = None                       # under way
        self._placing: _Job | None = None
        self._jobs: SimpleQueue[_Job] = SimpleQueue()
        self._done: SimpleQueue[tuple[_Job, SourceImage | Points | Failed | None]] = SimpleQueue()
        self._thread: threading.Thread | None = None

    @property
    def opening(self) -> str | None:
        """The name of the picture that is being read. "": the user is choosing one. None: neither."""
        return self._opening.name if self._opening else None

    @property
    def placing(self) -> bool:
        return self._placing is not None

    def open(self, path: str | None) -> None:
        """Read a picture, which poll() will return, in the place of one that is still being read. None: ask with the file
        dialog first."""
        if path is None and self.opening == "":
            return                                              # it is open already
        if self._opening:
            self._opening.wanted = False
        self._opening = job = _Job(os.path.basename(path or ""))
        job.work = lambda: self._open(job, path)
        self._start(job)

    def place(self, placement: Placement) -> bool:
        """Make the points of the picture that poll() has returned last. False: others are still under way."""
        if self.placing or self._image is None:
            return False
        image = self._image
        self._placing = job = _Job(image.name)
        job.work = lambda: Points(self._make(image, placement, lambda: job.wanted))
        self._start(job)
        return True

    def cancel(self) -> None:
        """Forget the placement that is under way."""
        if self._placing:
            self._placing.wanted = False
            self._placing = None

    def poll(self) -> SourceImage | Points | Failed | None:
        """What has become ready, in the order in which it was asked for. Call it once per frame."""
        while True:
            try:
                job, result = self._done.get_nowait()
            except Empty:
                return None
            if job is self._opening:
                self._opening = None
                if isinstance(result, SourceImage):
                    self._image = result
            elif job is self._placing:
                self._placing = None
            else:
                continue                                        # nobody wants it any more
            if result is not None:
                return result

    def _start(self, job):
        self._jobs.put(job)
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, name="pictures", daemon=True)
            self._thread.start()

    # ---- in the thread

    def _run(self):
        while True:
            job = self._jobs.get()
            if not job.wanted:
                continue
            try:
                result = job.work()
            except Exception as error:          # a broken file can make PIL raise anything
                known = isinstance(error, ImageError)
                result = Failed(job.name, str(error) if known else f"{type(error).__name__}: {error}")
            self._done.put((job, result))
            del job, result                     # or it would keep the last picture until the next job

    def _open(self, job, path):
        if path is None:
            path = ask_for_image(self.dialogs, self.owner)
            if path is None:
                return None
            job.name = os.path.basename(path)
        return self._read(path)
