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

For a window with our shader (ggui_window) the image also holds the user interface (ui_tiles). The device writes the picture
into the first rows of a slot. The CPU writes the interface into the others, and only when the slot is presented: so the
interface is always the newest, although the picture may be a frame old. Such a picture can also be one of numbers
(colormap.Indexed), which are a half or a third as many bytes.
"""
from typing import NamedTuple

import numpy as np
import taichi as ti
import torch

from particle_mesh.render import ggui_present, ggui_window
from particle_mesh.render import window_shader as W
from particle_mesh.render.colormap import Indexed, compact
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.runtime.device import copy_stream, host_buffer, record_event


class Stroke(NamedTuple):
    """One of the ways in which the lines of a frame are drawn, over the ones before."""
    width: float            # relative to the window height
    color: ggui_present.Color


class _Slot:
    """Host memory for one frame, and the event that completes with the copies into it."""

    def __init__(self, texels):
        """texels: how many an image is likely to have at most."""
        self._memory = host_buffer((texels,), torch.int32)
        self.image = None               # what GGUI gets: a uint32 array
        self.lines = None               # allocated by the first frame that has lines
        self.has_lines = False
        self.event = None
        self._host = None               # the rows of the image that the device writes
        self._sources = None            # the device tensors that a copy on another stream still reads
        self._joined = None             # ggui_window.Joined of the picture, without its texels
        self._interface = None          # the UiTiles in the other rows...
        self._seen = 0                  # ...and which version of them

    def fill(self, image, lines, blocking, stream=None, joined=None, ui=None):
        """stream: queue the copies there, behind what the current stream has been given so far. None: on the current
        stream. joined: the ggui_window.Joined that the image is from; None: it is all that the window gets. ui: the
        interface that dress() will be given."""
        self.wait()                     # in case it has not been presented
        self._joined = joined and joined._replace(texels=None)
        self._lay_out(image.shape, ui)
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

    def _lay_out(self, shape, ui, keep=False):
        """Divides the memory: the rows for the device, then those for the interface and the header, if there are any. keep:
        what the device has written so far."""
        rows, half = shape
        more = -(-((ui.size if ui else 0) + W.SIZE + 1) // half) if self._joined else 0
        texels = (rows + more) * half
        same = self.image is not None and self.image.shape == (rows + more, half) and self._host.shape == (rows, half)
        if texels > self._memory.numel():
            memory = host_buffer((texels,), torch.int32)
            if keep:
                memory[:rows * half] = self._memory[:rows * half]
            self._memory = memory
        if not same:
            self._host = self._memory[:rows * half].view(rows, half)
            self.image = self._memory[:texels].numpy().view(np.uint32).reshape(rows + more, half)
            self._interface, self._seen = None, 0

    def dress(self, ui):
        """Puts the interface as it is now into the image, and the header for the shader. ui: None, there is none."""
        if self._joined is None:
            return
        first = self._host.numel()
        if ui is not None and first + ui.size + W.SIZE + 1 > self.image.size:       # it has grown since fill()
            self._lay_out(self._host.shape, ui, keep=True)
        texels = self.image.reshape(-1)
        texels[-1] = 0
        header = texels[-2:-2 - W.SIZE:-1]
        header[:] = 0
        header[W.ROWS], header[W.NUMBERS], header[W.CELLS_UP], header[W.GLASS_AT] = self._joined[1:]
        if ui is None:
            return
        if self._interface is not ui:
            self._interface, self._seen = ui, 0
        self._seen, changes = ui.changes_since(self._seen)
        for at, data in changes:
            texels[first + at:first + at + len(data)] = data
        ui.write_header(header, first)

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
    def __init__(self, view_w: int, view_h: int, overlap: bool = False, strokes: tuple[Stroke, ...] = (),
                 shader: bool = False):
        """view_w, view_h: the size of the pictures. strokes: how the lines are drawn: once with each of them, in this order.
        shader: whether the window has our shader."""
        self.view_w = view_w
        self.view_h = view_h
        self.overlap = overlap
        self.strokes = strokes
        self.shader = shader
        self._slots = []                # allocated by the first frame: 36 MB each at 4K
        self._submitted = 0
        self._fallback = ggui_present.FallbackFields()

    def warm_up(self, device: torch.device) -> None:
        """Join a small picture of each kind: see MeshRenderer.warm_up."""
        if self.shader:
            blank = torch.zeros((2, 3 * W.MIN_HALF), dtype=torch.int32, device=device)
            for few in None, compact(blank[0]):
                ggui_window.join(Indexed(blank, blank[0], blank[0, :1], few), blank)
            ggui_window.join(blank)

    def submit(self, image: torch.Tensor | Indexed, lines: torch.Tensor | None = None, glass: torch.Tensor | None = None,
               ui: UiTiles | None = None) -> None:
        """
        Queue a frame. image: (view_w, view_h) packed RGBA8 int32 on the sim device, GGUI [x, y] layout, y = 0 at the
        bottom. lines: None, or (n, VERTEX_STRIDE) float32 vertices on the sim device, two per line; their colours are not
        used. Both may be dropped right away, but not written to: with overlap the copy may not have started.
        For our shader the image may also be Indexed. glass: what shows through the cards (window_shader). ui: the interface
        that present() will be given.
        """
        joined = None
        if self.shader:
            joined = ggui_window.join(image, glass)
            image = joined.texels
        if not self._slots:
            # Enough for a picture in colours: when the first of these comes there is no time to make room
            texels = self.view_w * self.view_h
            if self.shader:
                texels += (0 if glass is None else glass.numel()) + (ui.size if ui else 0) + 4 * self.view_h
            self._slots = [_Slot(max(texels, image.numel())) for _ in range(2 if self.overlap else 1)]
        self._slots[self._submitted % len(self._slots)].fill(
            image, lines, blocking=not self.overlap, stream=copy_stream(image.device) if self.overlap else None,
            joined=joined, ui=ui)
        self._submitted += 1

    def present(self, canvas: ti.ui.Canvas, ui: UiTiles | None = None) -> None:
        """Draw the newest frame or, when overlapping, the one before it (the first frame draws itself). Needs a submitted
        frame. ui: the interface over it, as it is now. Only for our shader."""
        age = min(self._submitted, len(self._slots))
        slot = self._slots[(self._submitted - age) % len(self._slots)]
        slot.wait()
        slot.dress(ui)
        ggui_present.draw_host_image(canvas, slot.image)        # GGUI has copied it when this returns
        if slot.has_lines:
            self._draw_lines(canvas, slot.lines.numpy())

    def _draw_lines(self, canvas, vertices):
        for width, color in self.strokes:
            if not ggui_present.draw_host_lines(canvas, vertices, width, color):
                position = self._fallback.get("position", vertices[:, ggui_present.VERTEX_POSITION])
                canvas.lines(position, width, color=color)
