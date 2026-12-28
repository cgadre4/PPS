"""
The picture of the world, for both solvers: the particle density or the potential, with optional force arrows.
"""
import dataclasses
from typing import NamedTuple

import taichi as ti
import torch

from particle_mesh.geometry import RENDER_MULTIPLIERS, ViewSpec
from particle_mesh.kernels.interface import ParticleKernels
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.render import color_modes, footprint
from particle_mesh.render.arrows import ForceArrows, strokes
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.colormap import ALPHA, MAX_COLORS, Indexed
from particle_mesh.render.compose import UiPlane, blend
from particle_mesh.render.density import DensityPicture, Picture
from particle_mesh.render.frame_presenter import FramePresenter
from particle_mesh.render.glass import Glass
from particle_mesh.render.legend import EDGE_COLOR, Legend, LegendBar
from particle_mesh.render.potential import BLACK, PotentialPicture
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.render.viewport import EDGE, build_view_grid, cells_on_mesh, draw_mesh_edge, sample_view
from particle_mesh.runtime.device import const_tensor
from particle_mesh.settings import Settings
from particle_mesh.view_state import ViewState, ViewWindow

EDGE_WIDTH = 2          # screen pixels of the outline of the mesh, on a screen of 2160 lines
# Of particles that repel each other: the standard deviation of a dot relative to sigma, in scenes of at most so many
ATOM, FEW_ATOMS = 0.15, 100_000


class _Marks(NamedTuple):
    """What is drawn over a picture: packed colours, or in an Indexed one the numbers of these."""
    outline: int
    legend: int


MARK_COLORS = _Marks(EDGE, EDGE_COLOR)
MARK_NUMBERS = _Marks(*range(MAX_COLORS, MAX_COLORS + len(_Marks._fields)))     # the bar of the legend has those after them
BAR = MAX_COLORS + len(_Marks._fields)


class MeshRenderer:
    def __init__(self, kernels: ParticleKernels, settings: Settings, overlap: bool = False, shader: bool = False,
                 indexed: bool = False, glass: bool = False):
        """kernels: the particle backend (its splat_view draws the frames whose step did not). overlap: show each frame
        one frame late, so that the GPU computes the next one meanwhile (see FramePresenter). shader: the window has our
        shader (ggui_window), which draws the user interface. Only with that: indexed: hand it the picture as numbers. glass:
        the picture shows through the cards, blurred."""
        self.kernels = kernels
        self.settings = settings
        self.overlap = overlap
        self.shader = shader
        self.indexed = shader and indexed
        self.frosted = shader and glass
        self._density = DensityPicture()
        self._potential = PotentialPicture()
        self.legend: Legend | None = None       # what the colours of the last picture stand for, if that is known
        self._use_picture(settings.view)

    def _use_picture(self, picture):
        """Make everything that depends on the picture's size (a geometry.ViewSpec). Frames that are still queued are
        dropped, so the next one shows itself."""
        self.picture = picture              # its size in render cells
        self._view_grid = self._view_grid_key = None
        self._bar = LegendBar(picture)
        # Only where a cell is a pixel: GGUI would have to mix the colours of cells, and numbers cannot be mixed
        self._numbers = self.indexed and picture.cell == 1 and picture.height % 2 == 0 and BAR + self._bar.length < 0xFFFF
        self._bar_numbers = None
        self._glass = Glass(picture) if self.frosted else None
        self._arrows = ForceArrows(picture, self.settings, avoid=self._bar.around)
        self._presenter = FramePresenter(picture.width, picture.height, self.overlap, strokes(picture.screen_h),
                                          self.shader)

    @property
    def render_multiplier(self) -> int:
        """How many screen pixels wide a render cell is."""
        return self.picture.cell

    def set_render_multiplier(self, multiplier: int) -> None:
        """Make the render cells `multiplier` screen pixels wide (one of geometry.RENDER_MULTIPLIERS, else ValueError), from
        the next frame on. What the step before has already counted no longer fits: call it before engine.step."""
        if multiplier not in RENDER_MULTIPLIERS:
            raise ValueError(f"render multiplier {multiplier!r}: use one of {RENDER_MULTIPLIERS}")
        if multiplier != self.render_multiplier:
            self._use_picture(dataclasses.replace(self.picture, cell=multiplier))
            self._density.jump()

    def window(self, camera: SimulationCamera) -> ViewWindow:
        """The visible part of the world in this renderer's render cells. Pass it to engine.step, so that the step's own
        particle pass draws the particles."""
        return camera.window(self.picture.width, self.picture.height, self.picture.cell)

    def warm_up(self, engine: SimulationEngine, camera: SimulationCamera, color_map: torch.Tensor,
                view: ViewState) -> None:
        """Compute every kind of picture once, without drawing it: torch loads the code of each operation when it is first
        used, which would hold up the first frame that shows it."""
        self._density.warm_up(color_map, view)
        self._presenter.warm_up(engine.device)
        if self._glass is not None:
            blank = torch.zeros((8, 8), dtype=torch.int32, device=engine.device)
            for image in blank, Indexed(blank, blank[0]):
                Glass(ViewSpec(8, 8)).picture(image, None)
        if not engine.solver.has_field:
            return
        self._potential_image(engine, camera, color_map, view)
        PotentialPicture().warm_up(color_map)
        self._arrows.warm_up(engine, self.window(camera))
        # What they have just seen is not a picture to follow
        self._potential, self._arrows = PotentialPicture(), ForceArrows(self.picture, self.settings, avoid=self._bar.around)
        self._view_grid = self._view_grid_key = None        # 66 MB at 4K, for a view that may never be opened

    # ------------------------------------------------------------------ caches

    def _view_grid_for(self, camera, engine):
        """build_view_grid, cached while the camera and universe are unchanged."""
        key = (camera.cam_x, camera.cam_y, camera.zoom, engine.universe_w, engine.universe_h)
        if self._view_grid_key != key:
            self._view_grid = build_view_grid(self.picture, camera, engine.universe_w, engine.universe_h, engine.device)
            self._view_grid_key = key
        return self._view_grid

    # ------------------------------------------------------------------ frames

    def render_particles(self, canvas: ti.ui.Canvas, engine: SimulationEngine, camera: SimulationCamera,
                         color_map: torch.Tensor, view: ViewState, counts: torch.Tensor | None = None,
                         ui: UiTiles | UiPlane | None = None) -> None:
        """
        Draws a whole frame: the particle density (or the potential view) and the optional force arrows. counts: the
        particles per render cell, if engine.step(dt, window) returned them (they are used up); otherwise they are
        counted here. ui: the user interface over it: UiTiles for our shader, UiPlane without.
        """
        image = self._image(engine, camera, color_map, view, counts)
        lines = None
        if view.show_field:
            lines = self._arrows.vertices(engine, self.window(camera), view.auto_exposure)
        self._show(canvas, image, lines, ui, self.window(camera), self._look(engine, color_map, view))

    @staticmethod
    def _look(engine, color_map, view):
        """For Glass.picture."""
        return (engine.scene_version, id(color_map), view.color_by, view.show_potential, view.auto_exposure, view.exposure,
                view.contrast)

    def render_empty(self, canvas: ti.ui.Canvas, device: torch.device, ui: UiTiles | UiPlane | None = None) -> None:
        """Draws a frame without particles. It has the kind of picture that the others have, or GGUI would need time for
        another texture."""
        self.legend = None
        size = self.picture.width, self.picture.height
        if self._numbers:
            image = Indexed(torch.zeros(size, dtype=torch.int32, device=device),
                            const_tensor((ALPHA,), device, torch.int32))
        else:
            image = torch.full(size, ALPHA, dtype=torch.int32, device=device)
        self._show(canvas, image, None, ui)

    def _show(self, canvas, image, lines, ui, window=None, look=None):
        self._submit(image, lines, ui, window, look)
        self._presenter.present(canvas, ui if self.shader else None)

    def _submit(self, image, lines, ui, window=None, look=None):
        """Everything up to the window, which has to wait for the frame before."""
        if isinstance(ui, UiPlane):
            image, ui = blend(image, ui), None
        glass = None if self._glass is None else self._glass.picture(image, window, look)
        self._presenter.submit(image, lines, glass, ui)

    # Pictures are (picture.width, picture.height) on the sim device: GGUI's [x, y] layout

    def _image(self, engine, camera, color_map, view, counts=None):
        """All but the arrows and the user interface: the particles or the potential, the edge of the mesh and the legend. In
        packed RGBA8, or as numbers if the window takes them and the colours are not too many."""
        if view.show_potential:
            picture, scale = self._potential_image(engine, camera, color_map, view), self._potential.scale
        else:
            picture, scale = self._density_image(counts, engine, camera, color_map, view), self._density.scale
        self.legend = scale and scale.legend
        bar = self._bar.colors(scale) if scale is not None else None
        numbers = self._numbers and len(picture.colors) <= MAX_COLORS
        image, marks = (picture.index, MARK_NUMBERS) if numbers else (picture.image(), MARK_COLORS)
        width = max(round(EDGE_WIDTH * self.picture.screen_h / 2160 / self.picture.cell), 1)
        draw_mesh_edge(image, self.window(camera), engine.universe_w, engine.universe_h, width, marks.outline)
        colors = const_tensor(tuple(MARK_COLORS), engine.device, torch.int32) if numbers else None
        if bar is not None:
            if numbers:
                if self._bar_numbers is None:
                    self._bar_numbers = torch.arange(BAR, BAR + len(bar), dtype=torch.int32, device=bar.device)
                colors = torch.cat((colors, bar))
            self._bar.draw(image, self._bar_numbers if numbers else bar, marks.legend)
        return picture._replace(marks=colors) if numbers else image

    def _density_image(self, counts, engine, camera, color_map, view):
        """The particles in colour. Overwrites counts; None: they are counted here."""
        point, size = self.settings.point_size, footprint.SPREAD
        if point == "auto":
            point = footprint.point_size(engine.live_count)
            if engine.potential.crowded and engine.live_count <= FEW_ATOMS:         # atoms that fill some of their place
                size = max(size, ATOM * engine.sigma)
        window, sums, counted, crowd_cell = self.window(camera), None, False, 0
        mode = color_modes.in_use(view.color_by, engine.potential, engine.solver.has_field)
        if mode.sums:
            # As if they were spread over a window, like those of the start scenes
            area, dot = self.settings.width * self.settings.height, footprint.dot(camera.zoom, point, size)[0]
            crowd_cell = color_modes.crowd_cell(mode, window, engine.live_count, area, dot, self.picture.cell)
            stride = color_modes.stride(engine.num_active)
            seen = color_modes.crowd_window(window, crowd_cell) if crowd_cell else window
            sums = self.kernels.splat_sums(engine.particles, seen, mode.sums, stride)
            counted = stride == 1 and not crowd_cell        # the last of the sums is what counts would be
        if counted:
            counts = None           # or they would be blurred twice, as counts and among the sums
        elif counts is None:
            counts = self.kernels.splat_view(engine.pos, engine.num_active, window)
        picture = Picture(counts, window.scale, self.picture.cell, point, size,
                          engine.live_count / (self.picture.screen_w * self.picture.screen_h),
                          engine.scene_version, mode, sums, crowd_cell)
        return self._density.draw(picture, color_map, view)

    def _potential_image(self, engine, camera, color_map, view):
        """The potential as a landscape, black beyond the mesh. The solver keeps phi per unit strength; rescaling the
        (small) viewport is cheaper than rescaling the whole grid."""
        solver = engine.pm_solver
        phi = sample_view(solver.phi_scaled, self._view_grid_for(camera, engine))
        phi.mul_(solver.phi_unit * solver.strength)
        x, y = cells_on_mesh(self.window(camera), engine.universe_w, engine.universe_h)
        # Coloured through the transposed view, so the packed image comes out in GGUI's [x, y] layout
        inside = self._potential.draw(phi[y, x].t(), color_map, engine.potential.signed, view.auto_exposure,
                                      engine.scene_version, self.picture.cell)
        if inside.index.shape == (self.picture.width, self.picture.height):
            return inside
        index = torch.full((self.picture.width, self.picture.height), BLACK, dtype=torch.int32, device=engine.device)
        index[x, y] = inside.index
        return inside._replace(index=index)
