"""The first frame. It stands while the kernels are compiled: Taichi does that on the thread of the window."""
import taichi as ti
import torch

from particle_mesh.render import ggui_present
from particle_mesh.render.colormap import ALPHA
from particle_mesh.render.compose import UiPlane, blend
from particle_mesh.render.frame_presenter import FramePresenter
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.layout import Column, Rect
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.kit.widgets.readouts import Glyph
from particle_mesh.ui.kit.widgets.text import Text

TITLE = "Particle Mesh"
LINES = "Preparing the GPU kernels.", "This takes about 20 s, but only the first time."
WIDTH, HEIGHT = 380, 150


def _card(window: Rect) -> Panel:
    column = Column(Rect(T.XL, 22, WIDTH - 2 * T.XL, 0))
    widgets = [Glyph("logo", Rect(WIDTH / 2 - 14, column.take(28, gap=8).y, 28, 28), "logo", T.ACCENT),
               Text("title", column.take(26, gap=4), TITLE, "heading", align="c"),
               *(Text(f"line{i}", column.take(20), line, "body", T.TEXT_2, "c") for i, line in enumerate(LINES))]
    place = Rect(round((window.w - WIDTH) / 2), round((window.h - HEIGHT) / 2), WIDTH, HEIGHT)
    return Panel("start", place, widgets, color=T.SURFACE_SOLID)


def show_start(window: ti.ui.Window, width: int, height: int, scale: float, shader: bool, device: torch.device) -> None:
    """One frame that says what the window is waiting for. scale: device pixels per logical pixel. shader: whether the window
    draws the user interface."""
    ui = Ui(width, height, scale)
    ui.panels.append(_card(ui.window))
    ui.refresh(0.0)
    interface = UiTiles(width, height, scale) if shader else UiPlane(width, height, device)
    for dirty in ui.take_dirty():
        interface.put(dirty)
    image = torch.full((width, height), ALPHA, dtype=torch.int32, device=device)
    presenter, canvas = FramePresenter(width, height, shader=shader), window.get_canvas()
    ggui_present.pass_the_stall(canvas)         # now, rather than in frame 80
    presenter.submit(image if shader else blend(image, interface), ui=interface if shader else None)
    presenter.present(canvas, interface if shader else None)
    window.show()
