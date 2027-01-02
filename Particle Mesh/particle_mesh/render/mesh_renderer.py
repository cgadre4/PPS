"""
The picture of the world, for both solvers: the particle density or the potential, the pinned masses and, if wanted, arrows
for the forces.
"""
import dataclasses
from collections.abc import Callable, Iterator, Sequence

import taichi as ti
import torch

from particle_mesh.geometry import RENDER_MULTIPLIERS, ViewSpec
from particle_mesh.kernels.interface import ParticleKernels
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.render import color_modes, footprint
from particle_mesh.render.arrows import ForceArrows, strokes
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.colormap import ALPHA, MAX_COLORS, Indexed, compact
from particle_mesh.render.compose import UiPlane, blend
from particle_mesh.render.density import DensityPicture, Picture
from particle_mesh.render.frame_presenter import FramePresenter
from particle_mesh.render.glass import Glass
from particle_mesh.render.legend import ColorScale, Legend
from particle_mesh.render.pins import PinMarks
from particle_mesh.render.potential import BLACK, PotentialPicture
from particle_mesh.render.screenshot import Shot, Wanted, screen
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.render.viewport import EDGE, FLASH, WALL, build_view_grid, cells_within, draw_outline, sample_view
from particle_mesh.runtime.device import const_tensor
from particle_mesh.settings import Settings
from particle_mesh.view_state import ViewState, ViewWindow

EDGE_WIDTH = 2          # screen pixels of the outline of the mesh or of the walls, on a screen of 2160 lines
# The standard deviation of a dot relative to the size of the particles, if the force gives them one (Potential.grain), in scenes
# of at most so many: in a crystal the gaps are then about half as wide as the atoms. With more they shrink fast, but not at once:
# somebody may be painting them
ATOM, FEW_ATOMS = 0.22, 100_000
# Springs and atoms come to rest, and then their last trembling would have all the colours of speed: the scale ends at this part
# of the speed of a short throw or above
CALM = 0.005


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
        self._smallest = footprint.SmallestDot()
        self._potential = PotentialPicture()
        self.scale: ColorScale | None = None    # what the colours of the last picture stand for, if that is known
        self.changing: str | None = None        # the parameter whose slider is held: ui.session.Session.changing
        self.flashing = False                   # the walls have just been put up: ui.sight.Sight.flashing
        self._covered: Sequence[tuple[float, float, float, float]] = ()
        self._shots: list[Wanted] = []          # pictures of the next frame that somebody wants to have
        self._use_picture(settings.view)

    def _use_picture(self, picture):
        """Make everything that depends on the picture's size (a geometry.ViewSpec). Frames that are still queued are
        dropped, so the next one shows itself."""
        self.picture = picture              # its size in render cells
        self._view_grid = self._view_grid_key = None
        # Only where a cell is a pixel: GGUI would have to mix the colours of cells, and numbers cannot be mixed
        self._numbers = self.indexed and picture.cell == 1
        self._glass = Glass(picture) if self.frosted else None
        self._arrows = self._new_arrows()
        self._pins = PinMarks(picture)
        self._presenter = FramePresenter(picture.width, picture.height, self.overlap, strokes(picture.screen_h),
                                          self.shader)

    def set_solver_mode(self, glass: bool) -> None:
        """Call when the engine has another solver. glass: see __init__."""
        self.frosted = self.shader and glass
        self._use_picture(self.picture)
        self._density.jump()

    def _new_arrows(self):
        arrows = ForceArrows(self.picture, self.settings)
        arrows.set_covered(self._covered)
        return arrows

    def set_covered(self, rects: Sequence[tuple[float, float, float, float]]) -> None:
        """See ForceArrows.set_covered: where the cards are."""
        self._covered = rects
        self._arrows.set_covered(rects)

    @property
    def legend(self) -> Legend | None:
        """The scale in words."""
        return self.scale and self.scale.legend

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
                view: ViewState) -> Iterator[str]:
        """Compute every kind of picture once, without drawing it: torch loads the code of each operation when it is first
        used, which would hold up the first frame that shows it. A part for each item, whose name it is. Pictures may be shown
        in between."""
        self._presenter.warm_up(engine.device)
        blank = torch.zeros((8, 8), dtype=torch.int32, device=engine.device)
        blank[:1] = EDGE                    # as draw_outline does
        for color in EDGE, WALL, FLASH:
            const_tensor((color,), engine.device, torch.int32)
        if self._glass is not None:
            for image in blank, Indexed(blank, blank[0]):
                Glass(ViewSpec(8, 8)).picture(image, None)
        yield "the window"
        yield from self._density.warm_up(color_map, view)
        if not engine.shows_field:
            return
        # What they see now is not a picture to follow
        potential, self._potential, unused = self._potential, PotentialPicture(), self._view_grid is None
        try:
            self._potential_image(engine, camera, color_map, view)
        finally:
            self._potential = potential
        if unused:
            self._view_grid = self._view_grid_key = None    # 66 MB at 4K, for a view that may never be opened
        PotentialPicture().warm_up(color_map)
        yield "the potential"
        self._new_arrows().warm_up(engine, self.window(camera))
        yield "the arrows"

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
        Draws a whole frame: the particle density (or the potential view), the pins and the optional force arrows. counts: the
        particles per render cell, if engine.step(dt, window) returned them (they are used up); otherwise they are
        counted here. ui: the user interface over it: UiTiles for our shader, UiPlane without.
        """
        image, window = self._image(engine, camera, color_map, view, counts), self.window(camera)
        self._show(canvas, image, lambda: self._lines(engine, window, view), ui, window, self._look(engine, color_map, view))

    def _lines(self, engine, window, view=None):
        """The arrows and the marks of the pins, where nothing covers them. None: there are none."""
        lines = self._arrows.vertices(engine, window, view.auto_exposure) if view and view.show_field else None
        marks = self._pins.vertices(engine.pins.items, window, self._covered, engine.device)
        return marks if lines is None else lines if marks is None else torch.cat((lines, marks))

    def _look(self, engine, color_map, view):
        """For Glass.picture. While the light is being changed the glass follows in its usual rhythm, not in every frame."""
        light = None if self.changing in ("exposure", "contrast", "dot_size") else (
            view.auto_exposure, view.exposure, view.contrast, view.dot_size)
        return engine.scene_version, id(color_map), view.color_by, view.show_potential, light

    def render_empty(self, canvas: ti.ui.Canvas, engine: SimulationEngine, camera: SimulationCamera,
                     ui: UiTiles | UiPlane | None = None) -> None:
        """Draws a frame without particles, but with the pins. It has the kind of picture that the others have, or GGUI would
        need time for another texture."""
        self.scale = None
        size, device = (self.picture.width, self.picture.height), engine.device
        if self._numbers:
            black = const_tensor((ALPHA,), device, torch.int32)
            image = Indexed(torch.zeros(size, dtype=torch.int32, device=device), black, compact=compact(black))
        else:
            image = torch.full(size, ALPHA, dtype=torch.int32, device=device)
        if engine.particles.box:
            image = self._outlined(image, engine, camera)
        self._show(canvas, image, lambda: self._lines(engine, self.window(camera)), ui)

    def take_shot(self, panels: bool, then: Callable[[Shot], None]) -> None:
        """Call then() with a picture of the next frame, on the device. panels: with the user interface."""
        self._shots.append(Wanted(panels, then))

    def _show(self, canvas, image, lines, ui, window=None, look=None):
        """lines(): the vertices of the lines over the picture."""
        for panels, then in self._shots:
            glass = None if self._glass is None or not panels else self._glass.picture(image, window, look)
            shown, size = self._covered, (self.picture.screen_w, self.picture.screen_h)
            self.set_covered(shown if panels else ())
            then(Shot(screen(image, glass, ui, panels, size), lines(), self._presenter.strokes))
            self.set_covered(shown)
        self._shots = []
        self._submit(image, lines(), ui, window, look)
        self._presenter.present(canvas, ui if self.shader else None)

    def _submit(self, image, lines, ui, window=None, look=None):
        """Everything up to the window, which has to wait for the frame before."""
        if isinstance(ui, UiPlane):
            image, ui = blend(image, ui), None
        glass = None if self._glass is None else self._glass.picture(image, window, look, ui is None or ui.cards_seen)
        self._presenter.submit(image, lines, glass, ui)

    # Pictures are (picture.width, picture.height) on the sim device: GGUI's [x, y] layout

    def _image(self, engine, camera, color_map, view, counts=None):
        """All but the arrows and the user interface: the particles or the potential, and the edge of the mesh. In packed RGBA8,
        or as numbers if the window takes them and the colours are not too many."""
        if view.show_potential:
            picture, self.scale = self._potential_image(engine, camera, color_map, view), self._potential.scale
        else:
            picture, self.scale = self._density_image(counts, engine, camera, color_map, view), self._density.scale
        fits = picture.compact is not None or len(picture.colors) <= MAX_COLORS and self.picture.height % 2 == 0
        numbers = self._numbers and fits
        return self._outlined(picture if numbers else picture.image(), engine, camera)

    def _outlined(self, picture, engine, camera):
        """The same with the walls, and with where they are going if they are on their way. Without walls: with the edge of the
        mesh. Those that flash are twice as wide. picture: packed colours, or an Indexed."""
        box, goal, numbers = engine.particles.box, engine.box.goal(engine), isinstance(picture, Indexed)
        image, color = picture.index if numbers else picture, EDGE if not box else FLASH if self.flashing else WALL
        mark, window = picture.mark if numbers else color, self.window(camera)
        width = max(round(EDGE_WIDTH * self.picture.screen_h / 2160 / self.picture.cell), 1) * (1 + (color == FLASH))
        draw_outline(image, window, box or (0.0, 0.0, *engine.particles.size), width, mark)
        if box and 0.0 < goal < engine.box.side:
            draw_outline(image, window, engine.box.edges(engine, goal), max(width // 2, 1), mark)
        return picture._replace(marks=const_tensor((color,), engine.device, torch.int32)) if numbers else image

    def _density_image(self, counts, engine, camera, color_map, view):
        """The particles in colour. Overwrites counts; None: they are counted here."""
        point, size = view.dot_size / footprint.ACROSS, footprint.SPREAD
        if 0.0 < view.dot_size <= self.settings.param("dot_size").low:
            point = self._smallest.follow(engine.live_count, engine.scene_version)
            crowd = max(engine.live_count / FEW_ATOMS, 1.0)
            size = max(size, ATOM * engine.potential.grain(engine.force_params) / crowd ** 2)
        window, sums, counted, crowd_cell = self.window(camera), None, False, 0
        mode = color_modes.in_use(view.color_by, engine.potential, engine.shows_field)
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
        speeds = engine.potential.lattice and mode.unit == "units/s"
        least = CALM * engine.potential.speed_scale(engine.force_params, 1) if speeds else 0.0
        picture = Picture(counts, window.scale, self.picture.cell, point, size,
                          engine.live_count / (self.picture.screen_w * self.picture.screen_h),
                          engine.scene_version, mode, sums, crowd_cell, least, self._numbers and not engine.shows_field)
        return self._density.draw(picture, color_map, view)

    def _potential_image(self, engine, camera, color_map, view):
        """The potential as a landscape, black beyond the mesh. The solver keeps phi per unit strength; rescaling the
        (small) viewport is cheaper than rescaling the whole grid."""
        solver = engine.field
        phi = sample_view(solver.phi_scaled, self._view_grid_for(camera, engine))
        phi.mul_(solver.phi_unit * solver.strength)
        x, y = cells_within(self.window(camera), 0.0, 0.0, engine.universe_w, engine.universe_h)
        # Coloured through the transposed view, so the packed image comes out in GGUI's [x, y] layout
        inside = self._potential.draw(phi[y, x].t(), color_map, engine.potential.signed, view.auto_exposure,
                                      engine.scene_version, self.picture.cell)
        if inside.index.shape == (self.picture.width, self.picture.height):
            return inside
        index = torch.full((self.picture.width, self.picture.height), BLACK, dtype=torch.int32, device=engine.device)
        index[x, y] = inside.index
        return inside._replace(index=index)
