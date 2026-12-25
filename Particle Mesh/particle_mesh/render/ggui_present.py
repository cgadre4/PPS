"""
Hands finished frames and overlay vertices to GGUI. The only module that touches Taichi's private canvas API
(PyCanvas.set_image / circles / lines / triangles with host-mapped buffers); where that attribute is missing (for example
in a future Taichi), the public Canvas API is used instead.
"""
import numpy as np
import taichi as ti
from taichi.ui.utils import get_field_info

# GGUI vertex layout (taichi.ui.staging_buffer): position 3, normal 3, texcoord 2, colour 4, all float32
VERTEX_STRIDE = 12
VERTEX_POSITION = slice(0, 2)       # x, y of a 2D vertex
VERTEX_RGBA = slice(8, 12)


def _py_canvas(canvas, method):
    """The PyCanvas behind a ti.ui.Canvas if it has `method`, else None."""
    py_canvas = getattr(canvas, "canvas", None)
    return py_canvas if py_canvas is not None and hasattr(py_canvas, method) else None


def host_vertex_buffer(n):
    """Persistent zeroed host vertex buffer for n vertices in GGUI's layout."""
    return np.zeros((n, VERTEX_STRIDE), dtype=np.float32)


def draw_host_image(canvas, image):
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


def draw_host_circles(canvas, vbo, radius, color):
    """
    One-colour circles at the positions in a host_vertex_buffer, handed to PyCanvas.circles as host-mapped memory:
    what Canvas.circles does after its copy_all_to_vbo_particle kernel, minus that kernel and its Vulkan wait.
    Returns False when the PyCanvas attribute is missing (the caller then uses the public API).
    """
    py_canvas = _py_canvas(canvas, "circles")
    if py_canvas is None:
        return False
    py_canvas.circles(get_field_info(vbo), False, False, color, radius)
    return True


def draw_host_lines(canvas, vbo, width, color=(0.0, 0.0, 0.0), per_vertex_color=False):
    """Line segments (consecutive vertex pairs of a host_vertex_buffer), in one colour or in each vertex's own; width is
    relative to the window height. See draw_host_circles."""
    py_canvas = _py_canvas(canvas, "lines")
    if py_canvas is None:
        return False
    py_canvas.lines(get_field_info(vbo), get_field_info(None), per_vertex_color, color, width)
    return True


def draw_host_triangles(canvas, vbo, color):
    """One-colour triangles (consecutive vertex triples of a host_vertex_buffer); see draw_host_circles."""
    py_canvas = _py_canvas(canvas, "triangles")
    if py_canvas is None:
        return False
    py_canvas.triangles(get_field_info(vbo), get_field_info(None), False, color)
    return True


class FallbackFields:
    """Taichi fields holding columns of host vertex buffers, for canvases without the PyCanvas attribute. Each is
    created on first use (after ti.init), so normally there are none."""

    def __init__(self):
        self._fields = {}

    def get(self, name, values):
        """The field called `name`, filled with the (n, m) float32 array `values`."""
        field = self._fields.get(name)
        if field is None:
            field = self._fields[name] = ti.Vector.field(values.shape[1], dtype=ti.f32, shape=values.shape[0])
        field.from_numpy(np.ascontiguousarray(values))
        return field
