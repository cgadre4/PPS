"""
Force arrows: a regular screen grid of arrows that show the acceleration (field, uniform field and gas pressure) at their
feet. They are drawn as light lines on wider dark ones, so that they show on every picture.
"""
import math
import time
from collections.abc import Callable, Sequence

import numpy as np
import torch

from particle_mesh.geometry import ViewSpec
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.render.follow import Follower
from particle_mesh.render.frame_presenter import Stroke
from particle_mesh.render.ggui_present import VERTEX_POSITION, VERTEX_STRIDE
from particle_mesh.runtime.device import host_buffer
from particle_mesh.settings import Settings
from particle_mesh.view_state import ViewWindow

VERTICES_PER_ARROW = 6      # three lines: the shaft and the two wings of the head
MIN_FORCE = 1e-5            # weaker ones have no direction worth drawing
# In screen pixels on a 4K screen, less on smaller ones in proportion to their height, but at least the second number
SPACING = 72.0, 40.0        # from arrow to arrow
# GGUI's lines have hard edges: a slanting one covers a little less than its width, and it has to be 2 (1.5) all the same
LIGHT_WIDTH = 2.4, 1.75
DARK_WIDTH = 5.4, 3.75
LIGHT, DARK = (0.86, 0.86, 0.88), (0.06, 0.06, 0.07)        # sRGB
# Their length, as a share of the spacing, for the weakest and the strongest forces: those that SHARE of the arrows do not
# reach or exceed. In between it goes by the logarithm of the force
LENGTHS = 0.25, 0.9
SHARE = 0.05
MIN_OCTAVES = 1.0           # the range covers at least that much: forces that hardly differ get arrows that hardly do
TIME_CONSTANT = 0.3         # seconds, for the range


def screen_pixels(size: tuple[float, float], screen_h: int) -> float:
    """size: on a screen of 2160 lines, and the least on a smaller one."""
    at_4k, least = size
    return max(at_4k * screen_h / 2160.0, least)


def strokes(screen_h: int) -> tuple[Stroke, ...]:
    """How to draw the arrows on a screen of this height: first the dark lines, then the light ones."""
    lines = (DARK_WIDTH, DARK), (LIGHT_WIDTH, LIGHT)
    return tuple(Stroke(screen_pixels(width, screen_h) / screen_h, color) for width, color in lines)


class ForceArrows:
    """
    Builds the arrows' line vertices on the simulation device, in as few operations as possible: launching them is what
    the arrows cost. After the first frame it uploads nothing in the usual way, because even a tiny tensor would wait for the
    GPU and so defeat the overlapped frames.
    """

    def __init__(self, view: ViewSpec, settings: Settings, clock: Callable[[], float] = time.perf_counter):
        """view: the picture's size (geometry.ViewSpec). settings: the arrows' shape. clock: seconds, for the range of
        forces that follows the picture."""
        self.view = view
        # In render cells, but as far apart on the screen whatever their size
        self.spacing = max(1, round(screen_pixels(SPACING, view.screen_h) / view.cell))
        self.length_scale = settings.arrow_length_scale
        self.head_size = settings.arrow_head_size           # wing length relative to the shaft
        self.head_angle = settings.arrow_head_angle         # between wing and shaft, radians
        self.count = (view.width // self.spacing) * (view.height // self.spacing)
        self.range = Follower(clock, time_constant=TIME_CONSTANT)       # of the logarithms to base 2 of the forces
        self._scene = None
        self._feet = None               # (count, 2): the render cells the arrows start in
        self._covered: tuple = ()       # what lies over the picture: see set_covered
        self._free = None               # (count,): there may be an arrow
        self._zero_length = None        # their vertices, (count, VERTICES_PER_ARROW, VERTEX_STRIDE)
        self._shape = None              # (2, 2 * VERTICES_PER_ARROW): shaft (x, y) -> offsets of the vertices
        self._samples = None            # where to sample the forces: see _sample_points
        self._samples_key = None

    def set_covered(self, rects: Sequence[tuple[float, float, float, float]]) -> None:
        """What lies over the picture: x, y, width and height in screen pixels, y down. GGUI draws lines after everything else,
        so none may reach into it. For every frame: it only does something if they are others than before."""
        rects = tuple(map(tuple, rects))
        if rects != self._covered:
            self._covered, self._free = rects, None

    def _free_of(self, rects, device):
        """(count,): whether the foot is so far from all of these that not even the longest arrow gets there."""
        cell, half = self.view.cell, self.spacing // 2
        reach = LENGTHS[1] * self.length_scale * self.spacing + screen_pixels(DARK_WIDTH, self.view.screen_h) / 2.0 / cell
        x, y = (half + self.spacing * np.arange(size // self.spacing) for size in (self.view.width, self.view.height))
        free = np.ones((len(x), len(y)), bool)
        for left, top, width, height in rects:
            low = self.view.screen_h - top - height
            columns, rows = ((at > start / cell - reach) & (at < (start + size) / cell + reach)
                             for at, start, size in ((x, left, width), (y, low, height)))
            free[np.ix_(columns, rows)] = False
        host = host_buffer((self.count,), torch.bool)
        host.numpy()[:] = free.ravel()
        return host.to(device, non_blocking=True)           # torch keeps such memory until it has been copied

    def _build_constants(self, device):
        half = self.spacing // 2
        self._feet = torch.cartesian_prod(*(
            torch.arange(half, half + size // self.spacing * self.spacing, self.spacing, device=device,
                         dtype=torch.float32) for size in (self.view.width, self.view.height)))
        view = torch.tensor([self.view.width, self.view.height], device=device)
        self._zero_length = torch.zeros((self.count, VERTICES_PER_ARROW, VERTEX_STRIDE), device=device)
        self._zero_length[..., VERTEX_POSITION] = (self._feet / view)[:, None]

        # Each vertex lies `along` shafts from the foot and `side` shafts to the shaft's right
        back = 1.0 - self.head_size * math.cos(self.head_angle)
        out = self.head_size * math.sin(self.head_angle)
        along = torch.tensor([0.0, 1.0, 1.0, back, 1.0, back], device=device)
        side = torch.tensor([0.0, 0.0, 0.0, out, 0.0, -out], device=device)
        from_x = torch.stack((along, -side), dim=1) / view
        from_y = torch.stack((side, along), dim=1) / view
        self._shape = torch.stack((from_x.view(-1), from_y.view(-1)))

    def _sample_points(self, engine, window):
        """(solver.corners and gas_corners of the feet, (count,) mask of those with an arrow), cached while the camera,
        the mesh and the grid of the gas stay the same."""
        solver = engine.field
        if self._free is None:
            self._free, self._samples_key = self._free_of(self._covered, engine.device), None
        key = window, engine.grid_version, solver.gas and solver.gas.cell_size
        if self._samples_key != key:
            world = (self._feet + 0.5) / window.scale       # the centre of the foot's render cell
            world[:, 0] += window.cam_x
            world[:, 1] += window.cam_y
            self._samples = (solver.corners(world), solver.gas_corners(world),
                             engine.particles.on_mesh(world).logical_and_(self._free))
            self._samples_key = key
        return self._samples

    def vertices(self, engine: SimulationEngine, window: ViewWindow, automatic: bool = True) -> torch.Tensor | None:
        """
        (count * VERTICES_PER_ARROW, VERTEX_STRIDE) float32 line vertices in GGUI's layout, without colours, or None if
        the view is too small for an arrow or there is no force in it. window: the visible part of the world
        (view_state.ViewWindow). automatic: follow the range of the forces on the screen, otherwise it stays.
        """
        if self.count == 0:
            return None
        if self._feet is None:
            self._build_constants(engine.device)
        if engine.scene_version != self._scene:
            self._scene = engine.scene_version
            self.range.jump()
        corners, gas_corners, inside = self._sample_points(engine, window)
        ax, ay = engine.field.sample_forces(corners, gas_corners)
        uniform_x, uniform_y = engine.uniform_acceleration
        return self._lines(ax.add_(uniform_x).mul_(inside), ay.add_(uniform_y).mul_(inside), automatic)

    def warm_up(self, engine: SimulationEngine, window: ViewWindow) -> None:
        """Build the lines once, so that no frame waits while torch loads the code of an operation. Not only for the real
        forces: there are none before the first step."""
        if self.count:
            self._build_constants(engine.device)
            slope = torch.linspace(0.0, 1.0, self.count, device=engine.device)
            self._lines(slope, slope.clone(), True)
            self.vertices(engine, window)

    def _lines(self, ax, ay, automatic):
        """The vertices for these forces, one for each foot."""
        size = torch.hypot(ax, ay)
        ends = self.range.follow(lambda: (_weakest_and_strongest(size), _range), automatic, wait=True)
        if ends is None:
            return None
        low, high = ends
        shortest, longest = LENGTHS
        fraction = (size.clamp(min=MIN_FORCE).log2() - low).div_(high - low).clamp_(0.0, 1.0)
        length = fraction.mul_(longest - shortest).add_(shortest).mul_(self.length_scale * self.spacing)
        scale = length * (size > MIN_FORCE) / size.clamp(min=MIN_FORCE)

        from_x, from_y = self._shape
        out = self._zero_length.clone()
        out[..., VERTEX_POSITION] += ((ax * scale)[:, None] * from_x).addcmul_((ay * scale)[:, None], from_y).view(
            -1, VERTICES_PER_ARROW, 2)
        return out.view(-1, VERTEX_STRIDE)


def _weakest_and_strongest(size):
    """The forces that SHARE and 1 - SHARE of the arrows do not exceed, those without a force left out."""
    size = size.sort().values
    last = len(size) - 1
    none = (size <= MIN_FORCE).sum()
    places = torch.stack([(none + ((last - none) * share).long()).clamp(max=last) for share in (SHARE, 1.0 - SHARE)])
    return size.gather(0, places)


def _range(forces):
    """The ends of the scale for these forces, as logarithms."""
    low, high = forces
    if high <= MIN_FORCE:
        return None
    low, high = math.log2(max(low, MIN_FORCE)), math.log2(high)
    more = max(MIN_OCTAVES - (high - low), 0.0) / 2.0
    return low - more, high + more
