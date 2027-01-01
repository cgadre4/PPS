"""
The user interface over the picture, put together with torch: what the shader of our window does (render/window_shader.py), for
windows without it, and for the tests to compare it with. At 4K it takes the GPU about a millisecond more than the shader,
and with overlapped frames the interface is one frame late, like the picture.
"""
import math
from typing import NamedTuple

import numpy as np
import torch
import torch.nn.functional as F

from particle_mesh.render import window_shader as W
from particle_mesh.render.ring import ARROW, PIECE, RING_REACH, TURNED, Ring, numbers
from particle_mesh.render.ui_tiles import Dirty
from particle_mesh.runtime.device import host_buffer


class _Layer(NamedTuple):
    image: torch.Tensor         # (w, h, 4) as in UiPlane.cards
    x: int                      # its lower left corner in the picture
    y: int
    box: tuple[int, int, int, int]              # on the screen, y down


class UiPlane:
    """The same calls as ui_tiles.UiTiles, for images on the device."""

    def __init__(self, width: int, height: int, device: torch.device):
        self.width, self.height, self.device = width, height, device
        self.cards = torch.zeros((width, height, 4), dtype=torch.uint8, device=device)      # as a picture: [x, y], y up
        self.opacity = 1.0                      # of all cards together
        self._prepared: list[tuple[torch.Tensor, int, int]] = []        # parts of the cards that are not shown yet
        self.before: _Layer | None = None       # a part of the cards as it was before the last switch()
        self.before_opacity = 0.0
        self._layers: dict[str, _Layer] = {}
        self._opacity: dict[str, float] = {}
        self.dimmed = 0.0
        self.brush: Ring | None = None

    def put(self, dirty: Dirty) -> None:
        """A part of the cards."""
        if dirty.pixels.size:
            image, x, y = self._uploaded(dirty)
            self.cards[x:x + image.shape[0], y:y + image.shape[1]] = image

    def prepare(self, dirty: Dirty) -> None:
        """See UiTiles.prepare()."""
        self._prepared.append(self._uploaded(dirty))

    def switch(self, eases: bool) -> None:
        """See UiTiles.switch()."""
        places = [(x, y, x + image.shape[0], y + image.shape[1]) for image, x, y in self._prepared]
        self.before = None
        if eases and places:
            x0, y0, x1, y1 = (pick(ends) for pick, ends in zip((min, min, max, max), zip(*places, strict=True), strict=True))
            self.before = _Layer(self.cards[x0:x1, y0:y1].clone(), x0, y0, (x0, self.height - y1, x1, self.height - y0))
            self.before_opacity = 1.0
        for (image, *_), (x0, y0, x1, y1) in zip(self._prepared, places, strict=True):
            self.cards[x0:x1, y0:y1] = image
        self._prepared = []

    def show(self, layer: str, dirty: Dirty) -> None:
        """A part of one of window_shader.LAYERS or of BARE, as in UiTiles.show()."""
        if not dirty.pixels.size:
            self._layers.pop(layer, None)
            self._opacity.pop(layer, None)
            return
        shown = self._layers.get(layer)
        if shown is None or shown.box != dirty.of:
            x0, y0, x1, y1 = dirty.of
            image = torch.zeros((x1 - x0, y1 - y0, 4), dtype=torch.uint8, device=self.device)
            shown = self._layers[layer] = _Layer(image, x0, self.height - y1, dirty.of)
            self._opacity.setdefault(layer, 1.0)
        image, x, y = self._uploaded(dirty)
        shown.image[x - shown.x:, y - shown.y:][:image.shape[0], :image.shape[1]] = image

    def make_room(self) -> None:
        """It has all the room there is."""

    def place(self, layer: str, opacity: float) -> None:
        if layer == "cards":
            self.opacity = opacity
        elif layer == W.BEFORE:
            self.before, self.before_opacity = self.before if opacity else None, opacity
        elif layer in self._layers:
            self._opacity[layer] = opacity

    def dim(self, amount: float) -> None:
        self.dimmed = amount

    def ring(self, ring: Ring | None) -> None:
        self.brush = ring

    def shown(self) -> list[tuple[_Layer, float]]:
        """The layers and how visible they are, from the lowest up."""
        return [(self._layers[name], self._opacity[name]) for name in W.LAYERS if name in self._layers]

    @property
    def bare(self) -> tuple[_Layer, float] | None:
        """The cards that stand in the place of all others, and how much they cover of what those leave."""
        share = W.bare_share(self.opacity, self._opacity.get(W.BARE, 0.0))
        return (self._layers[W.BARE], share) if share else None

    def _uploaded(self, dirty):
        """(the image as a part of a picture, x and y of its lower left corner). Does not wait for the device: torch keeps
        the pinned memory until the copy is done."""
        h, w = dirty.pixels.shape[:2]
        host = host_buffer((h, w, 4), torch.uint8)
        np.copyto(host.numpy(), dirty.pixels)
        image = host.to(self.device, non_blocking=True).flip(0).transpose(0, 1)
        return image, dirty.x, self.height - dirty.y - h


def blend(picture: torch.Tensor, ui: UiPlane, glass: torch.Tensor | None = None) -> torch.Tensor:
    """
    The interface over a picture: (width, height) packed RGBA8 of the size of the screen. In this order, as in the shader:
    picture, brush, cards and the bare ones in their place, dim, layers. picture: packed RGBA8, [x, y], of the screen or of
    coarser cells. glass: the picture that the cards show instead (render.glass). None: they are flat.
    """
    exact = torch.float16 if picture.device.type == "cuda" else torch.float32       # eight times as fine as the result
    color = _pixels(picture)
    if picture.shape != (ui.width, ui.height):
        color = _larger(color, (ui.width, ui.height))
    color = color.to(exact)
    if ui.brush is not None:
        _draw_ring(color, ui.brush, ui.height)
    if ui.opacity:
        behind = None
        if glass is not None:
            size = tuple(side * W.GLASS for side in glass.shape)
            behind = _larger(_pixels(glass), size)[:ui.width, :ui.height].to(exact)
        full = _on_the_picture(ui.cards.to(exact), color, behind)
        if ui.before is not None:
            image, x, y, _ = ui.before
            part = slice(x, x + image.shape[0]), slice(y, y + image.shape[1])
            old = _on_the_picture(image.to(exact), color[part], None if behind is None else behind[part])
            full[part] = torch.lerp(full[part], old, round(255 * ui.before_opacity) / 255.0)
    for layer, opacity in filter(None, [ui.bare]):
        _lay_over(color, layer, opacity, exact)
    if ui.opacity:
        color = torch.lerp(color, full, round(255 * ui.opacity) / 255.0) if ui.opacity < 1.0 else full
    if ui.dimmed:
        color.mul_(1.0 - round(255 * ui.dimmed) / 255.0)
    for layer, opacity in ui.shown():
        _lay_over(color, layer, opacity, exact)
    color[..., 3] = 255.0
    return color.add_(0.5).to(torch.uint8).view(torch.int32).view(ui.width, ui.height)


def _pixels(packed):
    """(..., 4) uint8."""
    return packed.contiguous().view(torch.uint8).view(*packed.shape, 4)


def _larger(image, size):
    """The image in another size, with a gradient from one of its pixels to the next, as a texture is drawn."""
    image = image.permute(2, 0, 1)[None].float()
    return F.interpolate(image, size, mode="bilinear", align_corners=False)[0].permute(1, 2, 0).contiguous()


def _on_the_picture(cards, color, behind):
    """The cards over the picture, or over the glass where they are opaque."""
    if behind is not None:
        color = torch.where(cards[..., 3:] > W.FROSTED * 255.0, behind, color)
    return color * (1.0 - cards[..., 3:] / 255.0) + cards


def _lay_over(color, layer, opacity, exact):
    w, h = layer.image.shape[:2]
    _over(color[layer.x:layer.x + w, layer.y:layer.y + h], layer.image.to(exact).mul_(round(255 * opacity) / 255.0))


def _over(color, image):
    """image: premultiplied. In the place of what is there."""
    color.mul_(1.0 - image[..., 3:] / 255.0).add_(image)


def _draw_ring(color, ring, height):
    """A light line on a darker, wider one: see render/ring.py."""
    given = numbers(ring, height)
    x, y, radius, up, hole = (getattr(given, name) / 16 for name in ("x", "y", "radius", "height", "hole"))
    piece, arrow = ([getattr(given, name) / 16 for name in names] for names in (PIECE, ARROW))
    halves = (math.hypot(radius, up),) * 2 if up else (radius, radius)
    reach, rim = RING_REACH if given.copies else 0.0, W.HALO_WIDTH / 2 + 1.0
    spans = []
    for at, half, points, size in zip((x, y), halves, (arrow[::2], arrow[1::2]), color.shape[:2], strict=True):
        first, last = min(-half - reach, *points) - rim, max(half + reach, *points) + rim
        spans.append(slice(max(int(at + first), 0), max(min(int(at + last) + 1, size), 0)))
    dx, dy = (torch.arange(span.start, max(span.stop, span.start), device=color.device) + 0.5 - at
              for span, at in zip(spans, (x, y), strict=True))
    dx, length = dx[:, None], torch.hypot(dx[:, None], dy)
    right, higher = given.turn_x / TURNED, given.turn_y / TURNED
    away = (torch.maximum((dx * right + dy * higher).abs() - radius, (dy * right - dx * higher).abs() - up)
            if up else length - radius).abs()
    if hole:
        away = torch.minimum(away, (length - hole).abs())
    if given.copies:
        step = 2.0 * math.pi / given.copies
        angle = torch.atan2(dy, dx + W.NO_ANGLE)
        angle = angle - torch.round(angle / step) * step
        out, on = length * torch.cos(angle) - radius, length * torch.sin(angle)
        away = torch.minimum(away, _to_piece(out.abs() if given.both else out, on, *piece))
    if given.arrow:
        for start in (0.0, 0.0), arrow[2:4], arrow[4:6]:
            away = torch.minimum(away, _to_piece(dx, dy, *start, *arrow[:2]))
    line, halo = ((width / 2 - away).clamp_(0.0, 1.0)[..., None].to(color.dtype) for width in (W.RING_WIDTH, W.HALO_WIDTH))
    part = color[spans[0], spans[1]]
    part.mul_(1.0 - W.HALO * halo).mul_(1.0 - line)
    for channel, value in enumerate(ring.color):
        part[..., channel].add_(line[..., 0] * value)


def _to_piece(x, y, x0, y0, x1, y1):
    """How far each (x, y) is from the straight line between two points."""
    x, y, across, up = x - x0, y - y0, x1 - x0, y1 - y0
    part = ((x * across + y * up) / (across * across + up * up)).clamp_(0.0, 1.0)
    return torch.hypot(x - across * part, y - up * part)
