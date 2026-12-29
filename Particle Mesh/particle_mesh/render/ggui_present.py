"""
Hands finished frames and the vertices of lines to GGUI. The only module that touches Taichi's private canvas API
(PyCanvas.set_image / lines with host-mapped buffers); where that attribute is missing (for example
in a future Taichi), the public Canvas API is used instead.
"""
import numpy as np
import taichi as ti
from taichi.ui.utils import get_field_info

# GGUI vertex layout (taichi.ui.staging_buffer): position 3, normal 3, texcoord 2, colour 4, all float32
VERTEX_STRIDE = 12
VERTEX_POSITION = slice(0, 2)       # x, y of a 2D vertex
# Once per session, after 210 to 250 submissions to the graphics queue, the driver holds up a call of GGUI for 5 to 10 ms
# (measured on Windows with an RTX 5090, also in an empty window). An image is one submission: see pass_the_stall
SUBMISSIONS = 256

Color = tuple[float, float, float]


def _py_canvas(canvas, method):
    """The PyCanvas behind a ti.ui.Canvas if it has `method`, else None."""
    py_canvas = getattr(canvas, "canvas", None)
    return py_canvas if py_canvas is not None and hasattr(py_canvas, method) else None


def draw_host_image(canvas: ti.ui.Canvas, image: np.ndarray) -> None:
    """
    Fill the canvas with an image: a (w, h) uint32 array of packed RGBA8 in GGUI's [x, y] layout, y = 0 at the bottom.

    It goes to GGUI as host-mapped memory: exactly what Taichi's own Canvas.set_image does after its to_rgba8
    conversion, minus that conversion and the field.from_torch upload (two Taichi kernel launches and two Vulkan waits
    per frame; AUDIT §8 F01).
    """
    py_canvas = _py_canvas(canvas, "set_image")
    if py_canvas is not None:
        py_canvas.set_image(get_field_info(image))
    else:
        canvas.set_image(np.ascontiguousarray(image.view(np.uint8).reshape(*image.shape, 4)[..., :3]))


def pass_the_stall(canvas: ti.ui.Canvas) -> None:
    """Submit so many tiny images that the driver's one stall is over before the first frame that anybody waits for. Whatever
    is drawn next covers them. Takes 40 ms. Does nothing with the public API, where images are expensive."""
    if _py_canvas(canvas, "set_image") is not None:
        image = np.full((16, 16), 0xFF000000, dtype=np.uint32)
        for _ in range(SUBMISSIONS):
            draw_host_image(canvas, image)


def draw_host_lines(canvas: ti.ui.Canvas, vbo: np.ndarray, width: float, color: Color = (0.0, 0.0, 0.0)) -> bool:
    """
    Line segments (consecutive pairs of vertices, (n, VERTEX_STRIDE) float32) in one colour; width is relative to the window
    height. The vertices go to PyCanvas.lines as host-mapped memory: what Canvas.lines does after
    copying a field into such a buffer, minus that Taichi kernel and its Vulkan wait. Returns False when the PyCanvas
    attribute is missing (the caller then uses the public API).
    """
    py_canvas = _py_canvas(canvas, "lines")
    if py_canvas is None:
        return False
    py_canvas.lines(get_field_info(vbo), get_field_info(None), False, color, width)
    return True


class FallbackFields:
    """Taichi fields holding columns of host vertex buffers, for canvases without the PyCanvas attribute. Each is
    created on first use (after ti.init), so normally there are none."""

    def __init__(self):
        self._fields = {}

    def get(self, name: str, values: np.ndarray) -> ti.MatrixField:
        """The field called `name`, filled with the (n, m) float32 array `values`."""
        field = self._fields.get(name)
        if field is None:
            field = self._fields[name] = ti.Vector.field(values.shape[1], dtype=ti.f32, shape=values.shape[0])
        field.from_numpy(np.ascontiguousarray(values))
        return field
