"""
Screen-space overlays drawn on top of the frame: the brush ring and the "show panel" arrow.

Vertices live in persistent host buffers handed straight to GGUI (render/ggui_present), so drawing launches no Taichi
kernel. Canvas.circles/triangles on a field run a copy kernel into a fresh NumPy buffer on every call, and on Vulkan
each one waits for the queue (~1.3 ms of the windowed frame at 1M particles on the B390).
"""
import math

import numpy as np
import taichi as ti

from particle_mesh.render import ggui_present

ARROW_VERTS = [(0.016, 0.985), (0.016, 0.965), (0.006, 0.975),
               (0.028, 0.985), (0.028, 0.965), (0.018, 0.975)]
RING_COLOR = (0.2, 0.8, 0.6)
ERASE_COLOR = (1.0, 0.2, 0.2)
ARROW_COLOR = (0.8, 0.8, 0.8)


class BrushOverlay:
    """The overlays' persistent host vertex buffers."""

    RING_SEGMENTS = 128
    RING_WIDTH = 0.002      # line width, relative to the window height

    def __init__(self):
        # Solid outline: segment i joins points i and i + 1 (vertices 2i and 2i + 1), closing back on point 0
        self.ring_vbo = ggui_present.host_vertex_buffer(2 * self.RING_SEGMENTS)
        self.arrow_vbo = ggui_present.host_vertex_buffer(len(ARROW_VERTS))
        self.arrow_vbo[:, :2] = ARROW_VERTS
        k = np.arange(self.RING_SEGMENTS, dtype=np.float32)
        k = np.stack((k, k + 1), axis=1).reshape(-1)              # 0, 1, 1, 2, ..., n-1, n (= 0)
        angle = k / self.RING_SEGMENTS * np.float32(2.0 * math.pi)
        self._cos, self._sin = np.cos(angle), np.sin(angle)
        self._ring_key = None
        self._fallback = ggui_present.FallbackFields()

    def draw_ring(self, canvas: ti.ui.Canvas, centre_norm: tuple[float, float], radius_px: float, width: int,
                  height: int, erasing: bool) -> None:
        """Brush outline (a closed line loop) around centre_norm: red while erasing, green otherwise. radius_px is in
        screen pixels."""
        key = (centre_norm[0], centre_norm[1], radius_px / float(width), radius_px / float(height))
        if key != self._ring_key:  # vertices change only when the centre or brush size does
            cx, cy, rx, ry = key
            self.ring_vbo[:, 0] = cx + self._cos * rx
            self.ring_vbo[:, 1] = cy + self._sin * ry
            self._ring_key = key
        color = ERASE_COLOR if erasing else RING_COLOR
        if not ggui_present.draw_host_lines(canvas, self.ring_vbo, self.RING_WIDTH, color):
            canvas.lines(self._fallback.get("ring", self.ring_vbo[:, ggui_present.VERTEX_POSITION]), self.RING_WIDTH,
                         color=color)

    def draw_arrow(self, canvas: ti.ui.Canvas) -> None:
        """Top-left marker shown while the panel is hidden (clicking it reopens the panel)."""
        if not ggui_present.draw_host_triangles(canvas, self.arrow_vbo, ARROW_COLOR):
            canvas.triangles(self._fallback.get("arrow", self.arrow_vbo[:, ggui_present.VERTEX_POSITION]),
                             color=ARROW_COLOR)
