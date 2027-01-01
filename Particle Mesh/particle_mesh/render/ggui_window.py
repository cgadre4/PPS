"""
The window, with a fragment shader of our own for images (render/window_shader.py). It draws the user interface over the
picture, and it also shows pictures of numbers (colormap.Indexed), three of 10 bits or two of 16 per texel with their colours
after them. At 4K that is 11 or 17 MB instead of the 33 of a picture in colour, and GGUI copies every image twice on the CPU.

GGUI reads its shaders from the package folder that Python gives it, so the window gets a copy of that folder with one other
shader. All this is only for the version of Taichi that it was made for: with another shader than the known one the window
is an ordinary ti.ui.Window.
"""
import atexit
import functools
import hashlib
import os
import shutil
import tempfile
from typing import NamedTuple

import taichi as ti
import torch
from taichi._lib import core as ti_core
from taichi.lang.impl import default_cfg, get_runtime
from taichi.ui.utils import check_ggui_availability

from particle_mesh.render import window_shader
from particle_mesh.render.colormap import MAX_COLORS, SHORT_COLORS, SHORT_MARK, Indexed

SHADER = os.path.join("shaders", "SetImage_vk_frag.spv")
FONT = os.path.join("assets", "Go-Regular.ttf")
# The SHA-256 of Taichi 1.7.4's shader, which ours takes the place of: it has the same inputs
KNOWN = "21c1524893e01545c56f1d3bc49f2a23777e1720ad4f9ee0dfc899f936194243"


class Window(ti.ui.Window):
    """ti.ui.Window, and has_shader: whether it shows images with our shader."""

    def __init__(self, name: str, res: tuple[int, int], vsync: bool = False, show_window: bool = True,
                 fps_limit: int = 1000, pos: tuple[int, int] = (100, 100)):
        package = _package()
        self.has_shader = package is not None
        if package is None:
            super().__init__(name, res, vsync, show_window, fps_limit, pos)
            return
        # What ti.ui.Window does, with another folder
        check_ggui_availability()
        self.window = ti_core.PyWindow(get_runtime().prog, name, res, pos, vsync, show_window, fps_limit, package,
                                       default_cfg().arch)


@functools.cache
def _package():
    """A folder like Taichi's own, with our shader. None: not possible here."""
    taichi = os.path.dirname(ti.__file__)
    try:
        with open(os.path.join(taichi, SHADER), "rb") as file:
            if hashlib.sha256(file.read()).hexdigest() != KNOWN:
                return None
        folder = tempfile.mkdtemp(prefix="particle_mesh_")
        atexit.register(shutil.rmtree, folder, ignore_errors=True)
        shutil.copytree(os.path.join(taichi, "shaders"), os.path.join(folder, "shaders"))
        os.mkdir(os.path.join(folder, "assets"))
        shutil.copy(os.path.join(taichi, FONT), os.path.join(folder, FONT))
        with open(os.path.join(folder, SHADER), "wb") as file:
            file.write(window_shader.program())
    except OSError:
        return None
    return folder


# ---------------------------------------------------------------------- the image
COLORS = {2: 1 << 16, 3: SHORT_COLORS}      # how many colours a picture with so many numbers per texel can have


class Joined(NamedTuple):
    """The part of the window's image that comes from the simulation device (window_shader)."""
    texels: torch.Tensor        # (rows, half) int32
    rows: int                   # of the picture alone
    numbers: int                # how many of them are in a texel. 0: colours
    height: int                 # of the picture alone, in pixels
    glass_at: int               # the first texel of the glass picture, 0 if there is none


def join(picture: Indexed | torch.Tensor, glass: torch.Tensor | None = None) -> Joined:
    """picture: numbers, or packed colours, [x, y]. With two numbers per texel its height is even. glass: render.glass's
    picture, packed."""
    numbers = picture.per_texel if isinstance(picture, Indexed) else 0
    image = picture.index if numbers else picture
    w, half = image.shape[0], -(-image.shape[1] // max(numbers, 1))
    if half < window_shader.MIN_HALF:
        raise ValueError(f"a picture of {w} x {image.shape[1]} is too small for this window")
    colors_end = w + window_shader.color_rows(half, COLORS[numbers]) if numbers else w
    glass_rows = 0 if glass is None else -(-glass.numel() // half)
    texels = torch.empty((colors_end + glass_rows, half), dtype=torch.int32, device=image.device)
    if numbers:
        table, mark = picture.colors, MAX_COLORS
        if numbers == 2:
            texels[:w].view(torch.int16).copy_(image)       # keeps the lower 16 bits
        else:
            _pack(image, picture.compact.rank, texels[:w])
            table, mark = picture.compact.colors, SHORT_MARK
        colors = texels[w:colors_end].view(-1)
        colors[:len(table)] = table
        if picture.marks is not None:
            colors[mark:mark + 1] = picture.marks
    else:
        texels[:w].copy_(image)
    if glass is not None:
        texels[colors_end:].view(-1)[:glass.numel()] = glass.reshape(-1)
    return Joined(texels, w, numbers, image.shape[1], colors_end * half if glass_rows else 0)


def _pack(image, rank, texels):
    """What the table `rank` says for the numbers of the image, three in each texel. Beyond the image it is 0."""
    w, h = image.shape
    short = rank.index_select(0, image.reshape(-1)).view(w, h)
    if h % 3:
        short = torch.nn.functional.pad(short, (0, -h % 3))
    short = short.view(w, -1, 3)
    torch.add(short[..., 0], short[..., 1], alpha=1 << 10, out=texels).add_(short[..., 2], alpha=1 << 20)
