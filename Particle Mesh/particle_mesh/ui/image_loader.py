"""
Turning pictures into particles: which ones there are, the file dialog, and the particles that one stands for.
"""
import glob
import os
from collections.abc import Callable

import numpy as np

IMAGE_PATTERNS = ('*.png', '*.jpg', '*.jpeg', '*.tif', '*.tiff')


def scan_images() -> list[str]:
    """The pictures in the working folder."""
    return sorted({name for pattern in IMAGE_PATTERNS for name in glob.glob(pattern)})


def browse_custom_image() -> tuple[str | None, str | None]:
    """
    Opens a file dialog to browse for a custom astro-image.
    Returns the absolute file path and the base filename, or (None, None).
    """
    try:
        import tkinter as tk
        from tkinter import filedialog

        root = tk.Tk()
        root.withdraw()
        root.attributes("-topmost", True)

        file_path = filedialog.askopenfilename(
            title="Select Astro-Image",
            filetypes=[("Image Files", "*.png;*.jpg;*.jpeg;*.tif;*.tiff;*.bmp")]
        )
        root.destroy()

        if file_path:
            return file_path, os.path.basename(file_path)
    except Exception as e:
        print(f"Error browsing image: {e}")
    return None, None


class ImageError(Exception):
    """A picture that cannot be read. The message says why."""


def _brightness(path, width, height):
    """The picture as large as it fits into the window, as a (rows, columns) array of brightness, 0 to 1."""
    from PIL import Image, ImageOps, UnidentifiedImageError
    try:
        with Image.open(path) as file:
            picture = ImageOps.exif_transpose(file).convert("RGB")
    except UnidentifiedImageError:
        raise ImageError("not a picture, or of an unknown kind") from None
    except (OSError, Image.DecompressionBombError) as error:        # missing, cut off, far too large
        raise ImageError(str(error)) from None
    scale = min(width / picture.width, height / picture.height)
    size = max(1, int(picture.width * scale)), max(1, int(picture.height * scale))
    return np.asarray(picture.resize(size, Image.Resampling.BICUBIC), dtype=np.float32).mean(axis=2) / 255.0


def load_image_particles(file_path: str, cam_x: float, cam_y: float, zoom: float, spawn_density: float, width: int,
                         height: int, universe_w: float, universe_h: float) -> np.ndarray:
    """
    The particles that a picture stands for when it fills the window (width x height screen pixels, whatever the size of a
    render cell): at random, spawn_density per screen pixel on average where it is white and fewer where it is darker. Only
    those on the mesh. An (n, 2) float32 array of world coordinates. ImageError if the picture cannot be read.
    """
    brightness = _brightness(file_path, width, height)
    rows, columns = brightness.shape
    pixel = 1.0 / zoom                  # in world units
    left = cam_x + (width - columns) // 2 * pixel
    top = cam_y + (height - (height - rows) // 2) * pixel
    x, y = left + (np.arange(columns) + 0.5) * pixel, top - (np.arange(rows) + 0.5) * pixel
    wanted = brightness * spawn_density
    wanted[:, (x < 0.0) | (x >= universe_w)] = 0.0
    wanted[(y < 0.0) | (y >= universe_h)] = 0.0
    # 2.3 particles per pixel are 2, and in three out of ten pixels a third one
    counts = np.floor(wanted + np.random.rand(rows, columns)).astype(np.int32)
    row, column = np.nonzero(counts)
    row, column = (np.repeat(index, counts[row, column]) for index in (row, column))
    points = np.empty((len(row), 2), dtype=np.float32)
    points[:, 0] = np.clip(left + (column + np.random.rand(len(row))) * pixel, 0.0, universe_w - 0.001)
    points[:, 1] = np.clip(top - (row + np.random.rand(len(row))) * pixel, 0.0, universe_h - 0.001)
    return points


class Images:
    """The pictures on offer: those in the working folder, and one from the file dialog."""

    def __init__(self, browse: Callable = browse_custom_image, load: Callable = load_image_particles,
                 scan: Callable[[], list[str]] = scan_images):
        """browse / load / scan: the file dialog, the loader and the folder scan (for tests to replace)."""
        self.load = load
        self._browse = browse
        self._scan = scan
        self.picked: tuple[str, str] | None = None      # (path, name) from the dialog
        self.rescan()

    def rescan(self) -> None:
        """Look into the folder again: once at the start and on demand, not in every frame."""
        self.files = self._scan()

    def browse(self) -> str | None:
        """Open the dialog. Returns the name of the picture, or None if the user did not take one."""
        path, name = self._browse()
        if path:
            self.picked = path, name
        return name if path else None

    @property
    def offered(self) -> list[tuple[str, str]]:
        """(path, name) of each, the picked one first."""
        picked = [self.picked] if self.picked else []
        return picked + [(name, name) for name in self.files if not picked or name != picked[0][1]]
