"""
Brings finished frames from the simulation device to the window.

A frame is an image plus, optionally, line vertices (the force arrows). submit() copies it into a host slot and present()
hands a slot to GGUI.

Overlapping: up to ~16M particles, GGUI's hand-off of a 4K image takes longer than the whole simulation step (AUDIT §12).
With two slots, submit() only queues the copy and present() draws the previous frame, so the GPU computes one frame while
the CPU hands over the one before. That costs one frame of latency. Without overlap there is one slot, a blocking copy
and no added latency.
"""
import numpy as np
import torch

from particle_mesh.render import ggui_present
from particle_mesh.runtime.device import record_event


def _host_buffer(shape, dtype):
    """Uninitialised host tensor, pinned if the torch accelerator supports it (faster readback, and the only kind it
    fills without blocking)."""
    try:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    except RuntimeError:
        return torch.empty(shape, dtype=dtype)


class _Slot:
    """Host memory for one frame, and the event that completes with the copies into it."""

    def __init__(self, view_w, view_h):
        self.image = _host_buffer((view_w, view_h), torch.int32)
        self.image_array = self.image.numpy().view(np.uint32)
        self.lines = None               # allocated by the first frame that has lines
        self.has_lines = False
        self.event = None

    def fill(self, image, lines, blocking):
        self.image.copy_(image, non_blocking=not blocking)
        self.has_lines = lines is not None
        if self.has_lines:
            if self.lines is None or self.lines.shape != lines.shape:
                self.lines = _host_buffer(lines.shape, torch.float32)
            self.lines.copy_(lines, non_blocking=not blocking)
        self.event = None if blocking else record_event(image.device)

    def wait(self):
        if self.event is not None:
            self.event.synchronize()
            self.event = None


class FramePresenter:
    def __init__(self, view_w, view_h, overlap=False, line_width=0.001):
        """line_width: relative to the window height."""
        self.view_w = view_w
        self.view_h = view_h
        self.overlap = overlap
        self.line_width = line_width
        self._slots = []                # allocated by the first frame: 33 MB each at 4K, and N-body needs none
        self._submitted = 0             # frames since the last reset
        self._fallback = ggui_present.FallbackFields()

    def submit(self, image, lines=None):
        """
        Queue a frame. image: (view_w, view_h) packed RGBA8 int32 on the sim device, GGUI [x, y] layout, y = 0 at the
        bottom. lines: None, or (n, VERTEX_STRIDE) float32 vertices on the sim device, two per line. Both may be dropped
        right away: whatever reuses their memory is queued behind the copy.
        """
        if not self._slots:
            self._slots = [_Slot(self.view_w, self.view_h) for _ in range(2 if self.overlap else 1)]
        self._slots[self._submitted % len(self._slots)].fill(image, lines, blocking=not self.overlap)
        self._submitted += 1

    def present(self, canvas):
        """Draw the newest frame or, when overlapping, the one before it (the first frame after a reset draws itself).
        Needs a submitted frame."""
        age = min(self._submitted, len(self._slots))
        slot = self._slots[(self._submitted - age) % len(self._slots)]
        slot.wait()
        ggui_present.draw_host_image(canvas, slot.image_array)
        if slot.has_lines:
            self._draw_lines(canvas, slot.lines.numpy())

    def _draw_lines(self, canvas, vertices):
        if not ggui_present.draw_host_lines(canvas, vertices, self.line_width, per_vertex_color=True):
            position = self._fallback.get("position", vertices[:, ggui_present.VERTEX_POSITION])
            color = self._fallback.get("color", vertices[:, ggui_present.VERTEX_RGBA])
            canvas.lines(position, self.line_width, per_vertex_color=color)

    def reset(self):
        """Forget the queued frames, because nothing was drawn for a while: an outdated one must not flash up."""
        self._submitted = 0
