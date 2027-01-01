"""
A picture of the window as a file. MeshRenderer.take_shot makes a Shot of the next frame on the device, at the full size of the
screen. write_png() brings it to the host and packs it, which takes some tenths of a second: call it in a thread.
"""
from collections.abc import Callable, Sequence
from typing import NamedTuple

import numpy as np
import torch
from PIL import Image, ImageDraw

from particle_mesh.render.colormap import Indexed
from particle_mesh.render.compose import UiPlane, blend
from particle_mesh.render.frame_presenter import Stroke
from particle_mesh.render.ggui_present import VERTEX_POSITION
from particle_mesh.render.ui_tiles import UiTiles


class Shot(NamedTuple):
    picture: torch.Tensor               # (width, height) packed RGBA8 as GGUI has it: [x, y], y up
    lines: torch.Tensor | None          # vertices, which GGUI draws over the picture, two for each line
    strokes: Sequence[Stroke]           # how it does


class Wanted(NamedTuple):
    """A picture of the next frame."""
    panels: bool                        # with everything that the user interface shows but the ring around the pointer
    then: Callable[[Shot], None]


def screen(image: Indexed | torch.Tensor, glass: torch.Tensor | None, ui: UiTiles | UiPlane | None, panels: bool,
           size: tuple[int, int]) -> torch.Tensor:
    """What the window shows but for the lines. image: a picture of cells. ui: the user interface, if panels."""
    packed = _colors(image)
    plane = UiPlane(*size, packed.device)
    if isinstance(ui, UiPlane) and panels:
        ring, ui.brush = ui.brush, None
        packed = blend(packed, ui, glass)
        ui.brush = ring
        return packed
    if ui is None or not panels:
        plane.place("cards", 0.0)
    else:
        ui.copy_to(plane)
    return blend(packed, plane, glass if panels else None)


def _colors(image):
    """A picture of numbers in packed colours, with its marks."""
    if not isinstance(image, Indexed):
        return image
    packed = image.colors[image.index.long().clamp(max=len(image.colors) - 1)]
    return packed if image.marks is None else torch.where(image.index == image.mark, image.marks[0], packed)


def write_png(shot: Shot, path: str) -> str:
    """Returns the path."""
    width, height = shot.picture.shape
    pixels = shot.picture.cpu().numpy().view(np.uint8).reshape(width, height, 4)
    image = Image.fromarray(np.ascontiguousarray(pixels[:, ::-1, :3].swapaxes(0, 1)))
    if shot.lines is not None:
        draw = ImageDraw.Draw(image)
        ends = (shot.lines[:, VERTEX_POSITION].cpu().numpy() * (width, height)).reshape(-1, 4)
        ends[:, 1::2] = height - ends[:, 1::2]
        lengths = np.hypot(ends[:, 2] - ends[:, 0], ends[:, 3] - ends[:, 1])
        for stroke in shot.strokes:
            color = tuple(round(255 * part) for part in stroke.color)
            for line in ends[lengths > 0.0].tolist():
                draw.line(line, fill=color, width=max(round(stroke.width * height), 1))
    image.save(path, "PNG", compress_level=3)
    return path
