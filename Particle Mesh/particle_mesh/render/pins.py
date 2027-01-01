"""
Where masses are pinned: a small ring with a cross, or with a dash for a negative charge. Lines like those of the arrows, drawn
with the same strokes, so that they show on every picture.
"""
import math
from collections.abc import Sequence

import numpy as np
import torch

from particle_mesh.geometry import ViewSpec
from particle_mesh.physics.pins import Pin
from particle_mesh.render.arrows import screen_pixels
from particle_mesh.render.ggui_present import VERTEX_POSITION, VERTEX_STRIDE
from particle_mesh.runtime.device import host_buffer
from particle_mesh.view_state import ViewWindow

# In screen pixels on a 4K screen, less on smaller ones in proportion to their height, but at least the second number
RADIUS = 20.0, 11.0
MARGIN = 4.0, 3.0               # between a line and a card
CORNERS = 24                    # of the ring
ARM = 0.5                       # of the cross, a share of the radius


def mark_radius(screen_h: int) -> float:
    """Of the ring around a pin, in screen pixels."""
    return screen_pixels(RADIUS, screen_h)


def _shape(negative):
    """(lines, 2, 2): the ends of each, x and y in radii from the middle."""
    angle = 2.0 * math.pi * np.arange(CORNERS + 1) / CORNERS
    corners = np.stack((np.cos(angle), np.sin(angle)), axis=1)
    arms = [[(-ARM, 0.0), (ARM, 0.0)], [(0.0, -ARM), (0.0, ARM)]][:1 if negative else 2]
    return np.concatenate((np.stack((corners[:-1], corners[1:]), axis=1), arms)).astype(np.float32)


class PinMarks:
    """The vertices of the marks. They only change with the pins, the camera and the cards."""

    def __init__(self, view: ViewSpec):
        self.view = view
        self._shapes = _shape(False), _shape(True)
        self._made = None, None         # what for, and the vertices

    def vertices(self, pins: Sequence[Pin], window: ViewWindow, covered: Sequence[tuple[float, float, float, float]],
                 device: torch.device) -> torch.Tensor | None:
        """(n, VERTEX_STRIDE) float32 line vertices in GGUI's layout, or None if no pin is on the screen. covered: what lies over
        the picture, as for ForceArrows.set_covered: no line may reach into it."""
        if not pins:
            return None
        key = tuple(pins), window, tuple(map(tuple, covered))
        if self._made[0] != key:
            self._made = key, self._build(pins, window, covered, device)
        return self._made[1]

    def _build(self, pins, window, covered, device):
        width, height = self.view.screen_w, self.view.screen_h
        scale, radius = window.scale * self.view.cell, mark_radius(height)
        lines = np.concatenate([radius * self._shapes[pin.mass < 0.0] + np.array(
            ((pin.x - window.cam_x) * scale, (pin.y - window.cam_y) * scale), np.float32) for pin in pins])
        low, high = lines.min(axis=1), lines.max(axis=1)
        seen = ((high > 0.0) & (low < (width, height))).all(axis=1)
        margin = screen_pixels(MARGIN, height)
        for left, top, w, h in covered:
            corner = np.array((left, height - top - h)) - margin
            seen &= ~((high > corner) & (low < corner + (w + 2.0 * margin, h + 2.0 * margin))).all(axis=1)
        lines = lines[seen]
        if not len(lines):
            return None
        host = host_buffer((2 * len(lines), VERTEX_STRIDE), torch.float32)      # anything else would wait for the GPU
        out = host.numpy()
        out[:] = 0.0
        out[:, VERTEX_POSITION] = lines.reshape(-1, 2) / (width, height)
        return host.to(device, non_blocking=host.is_pinned())
