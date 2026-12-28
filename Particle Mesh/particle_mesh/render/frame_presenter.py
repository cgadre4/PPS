"""
Brings finished frames from the simulation device to the window.

A frame is an image plus, optionally, line vertices (the force arrows). submit() copies it into a host slot and present()
hands a slot to GGUI.

Overlapping: with two slots, submit() only queues the copy and present() draws the previous frame, so the GPU computes one
frame while the CPU hands over the one before. On an RTX 5090 that saves 0.3 to 1.6 ms of a frame with 4K images and about
0.3 ms with 1080p ones (AUDIT §13), and costs one frame of latency. Without overlap there is one slot, a blocking copy and
no added latency.

On CUDA the queued copies have a stream of their own. A 4K image takes over a millisecond to copy, and on the stream of the
kernels the next step would have to wait for it.

An image can also be one of numbers (colormap.Indexed) for a window that takes those (ggui_window): half as many bytes.
"""
from collections.abc import Callable
from typing import NamedTuple

import numpy as np
import taichi as ti
import torch

from particle_mesh.render import ggui_present, ggui_window
from particle_mesh.render.colormap import Indexed
from particle_mesh.runtime.device import copy_stream, host_buffer, record_event


class Stroke(NamedTuple):
    """One of the ways in which the lines of a frame are drawn, over the ones before."""
    width: float            # relative to the window height
    color: ggui_present.Color


class _Slot:
    """Host memory for one frame, and the event that completes with the copies into it."""

    def __init__(self, view_w, view_h):
        self._memory = host_buffer((view_w * view_h,), torch.int32)
        self.image = None               # what GGUI gets: a uint32 array
        self.pixels = None              # the picture in it, [x, y]: the same, or uint16 numbers
        self.lines = None               # allocated by the first frame that has lines
        self.has_lines = False
        self.event = None
        self._sources = None            # the device tensors that a copy on another stream still reads

    def fill(self, image, lines, blocking, stream=None):
        """stream: queue the copies there, behind what the current stream has been given so far. None: on the current
        stream."""
        self.wait()                     # only after a reset: otherwise a slot is presented before its next turn
        if indexed := isinstance(image, Indexed):
            height = image.index.shape[1]
            image = ggui_window.join(image)
        if image.numel() > self._memory.numel():
            self._memory = host_buffer((image.numel(),), torch.int32)       # a tiny picture: its colours take more
        self._host = self._memory[:image.numel()].view(image.shape)
        self.image = self._host.numpy().view(np.uint32)
        self.pixels = ggui_window.numbers(self.image, height) if indexed else self.image
        if stream is None:
            self._copy(image, lines, blocking)
            return
        ready = record_event(image.device)
        with torch.cuda.stream(stream):
            stream.wait_event(ready)
            self._copy(image, lines, blocking)
        # The allocator gives freed memory to the next work of the current stream at once, and that does not wait for
        # the copy. So keep the tensors until wait() has seen it done
        self._sources = image, lines

    def _copy(self, image, lines, blocking):
        self._host.copy_(image, non_blocking=not blocking)
        self.has_lines = lines is not None
        if self.has_lines:
            if self.lines is None or self.lines.shape != lines.shape:
                self.lines = host_buffer(lines.shape, torch.float32)
            self.lines.copy_(lines, non_blocking=not blocking)
        self.event = None if blocking else record_event(image.device)

    def wait(self):
        if self.event is not None:
            self.event.synchronize()
            self.event = self._sources = None


class FramePresenter:
    def __init__(self, view_w: int, view_h: int, overlap: bool = False, strokes: tuple[Stroke, ...] = ()):
        """strokes: how the lines are drawn: once with each of them, in this order."""
        self.view_w = view_w
        self.view_h = view_h
        self.overlap = overlap
        self.strokes = strokes
        self._slots = []                # allocated by the first frame: 33 MB each at 4K
        self._submitted = 0             # frames since the last reset
        self._fallback = ggui_present.FallbackFields()

    def warm_up(self, device: torch.device, indexed: bool) -> None:
        """Join a small picture of numbers, if they are to come: see MeshRenderer.warm_up."""
        if indexed:
            blank = torch.zeros((8, 8), dtype=torch.int32, device=device)
            ggui_window.join(Indexed(blank, blank[0], blank[0]))

    def submit(self, image: torch.Tensor | Indexed, lines: torch.Tensor | None = None) -> None:
        """
        Queue a frame. image: (view_w, view_h) packed RGBA8 int32 on the sim device, GGUI [x, y] layout, y = 0 at the
        bottom, or Indexed for a window that takes it. lines: None, or (n, VERTEX_STRIDE) float32 vertices on the sim device,
        two per line; their colours are not used. Both may be dropped right away, but not written to: with overlap the copy
        may not have started.
        """
        if not self._slots:
            self._slots = [_Slot(self.view_w, self.view_h) for _ in range(2 if self.overlap else 1)]
        device = (image.index if isinstance(image, Indexed) else image).device
        self._slots[self._submitted % len(self._slots)].fill(
            image, lines, blocking=not self.overlap, stream=copy_stream(device) if self.overlap else None)
        self._submitted += 1

    def present(self, canvas: ti.ui.Canvas, paint: Callable[[np.ndarray], Callable[[], None]] | None = None) -> None:
        """Draw the newest frame or, when overlapping, the one before it (the first frame after a reset draws itself).
        Needs a submitted frame. paint: may still change its picture, [x, y], uint32 packed RGBA8 or uint16 numbers,
        and returns what undoes that: the first frame is drawn twice."""
        age = min(self._submitted, len(self._slots))
        slot = self._slots[(self._submitted - age) % len(self._slots)]
        slot.wait()
        undo = paint(slot.pixels) if paint is not None else None
        ggui_present.draw_host_image(canvas, slot.image)        # GGUI has copied it when this returns
        if undo is not None:
            undo()
        if slot.has_lines:
            self._draw_lines(canvas, slot.lines.numpy())

    def _draw_lines(self, canvas, vertices):
        for width, color in self.strokes:
            if not ggui_present.draw_host_lines(canvas, vertices, width, color):
                position = self._fallback.get("position", vertices[:, ggui_present.VERTEX_POSITION])
                canvas.lines(position, width, color=color)

    def reset(self) -> None:
        """Forget the queued frames, because nothing was drawn for a while: an outdated one must not flash up."""
        self._submitted = 0
