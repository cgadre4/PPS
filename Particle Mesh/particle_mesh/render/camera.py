"""
The camera: which part of the world the window shows. It moves at once (pan, drags) or glides to a goal within a moment
(wheel, buttons, fit). Pure Python.
"""
import math

from particle_mesh.view_state import ViewWindow

# Zoom-in limit: one world unit spans this many screen pixels
MAX_ZOOM = 1000.0
# Zoom-out limit: the world is this much of the view along the axis that it filled first
SMALLEST_WORLD = 0.5
EASE_SECONDS = 0.12         # a wheel notch, a button
MARGIN = 0.1                # around what fit() shows, on each side
CLOSEST_FIT = 20.0          # world units: fit() shows at least that much, also of a single particle


class SimulationCamera:
    def __init__(self, width: int, height: int, universe_w: float, universe_h: float):
        self.width = width
        self.height = height
        self.universe_w = universe_w
        self.universe_h = universe_h
        # The part of the window that nothing covers, in pixels: left, bottom, right, top. Its middle is where the camera
        # looks: reset() and fit() put things there
        self.free_area = (0.0, 0.0, float(width), float(height))
        fills_one, fills_both = sorted((width / universe_w, height / universe_h), reverse=True)
        # Always far enough to see all of the world
        self.min_zoom = min(MAX_ZOOM, SMALLEST_WORLD * fills_one, 0.95 * fills_both)
        self.max_zoom = MAX_ZOOM
        self.glides = True          # False: it is at every goal at once
        self._goal = None           # (cam_x, cam_y, zoom) that it is gliding to, if it does
        self._start = None          # where from
        self._seconds = self._elapsed = 0.0
        self.reset()

    @property
    def middle(self) -> tuple[float, float]:
        """The pixel in the middle of the free area."""
        left, bottom, right, top = self.free_area
        return (left + right) / 2.0, (bottom + top) / 2.0

    @property
    def gliding(self) -> bool:
        return self._goal is not None

    # ------------------------------------------------------------------ moving

    def reset(self, seconds: float = 0.0, show: tuple[float, float] = (0.0, 0.0)) -> None:
        """Show the middle of the world at zoom 1, or all that there is of a mesh that is smaller than the window. show: so much
        of it, (width, height) in world units, is to be in the free area, even if that takes a smaller zoom."""
        zoom = max(1.0, self.width / self.universe_w, self.height / self.universe_h)
        left, bottom, right, top = self.free_area
        for pixels, size, all_of_it in (right - left, show[0], self.universe_w), (top - bottom, show[1], self.universe_h):
            if size > 0.0:
                zoom = min(zoom, pixels / min(size, all_of_it))
        self.go_to(self.universe_w / 2.0, self.universe_h / 2.0, zoom, seconds)

    def fit(self, bounds: tuple[float, float, float, float], seconds: float = EASE_SECONDS) -> None:
        """Show this part of the world, (left, bottom, right, top), in the free area."""
        x0, y0, x1, y1 = bounds
        left, bottom, right, top = self.free_area
        wanted = (max(size * (1.0 + 2.0 * MARGIN), CLOSEST_FIT) for size in (x1 - x0, y1 - y0))
        zoom = min(pixels / size for pixels, size in zip((right - left, top - bottom), wanted, strict=True))
        self.go_to((x0 + x1) / 2.0, (y0 + y1) / 2.0, zoom, seconds)

    def go_to(self, x: float, y: float, zoom: float, seconds: float = EASE_SECONDS) -> None:
        """Bring the world point (x, y) into the middle of the free area, at this zoom."""
        zoom = self._allowed(zoom)
        middle_x, middle_y = self.middle
        self._move(x - middle_x / zoom, y - middle_y / zoom, zoom, seconds)

    def target(self) -> tuple[float, float, float]:
        """What go_to() would have to get for the view that there is, or that it is gliding to."""
        x, y, zoom = self._goal or (self.cam_x, self.cam_y, self.zoom)
        middle_x, middle_y = self.middle
        return x + middle_x / zoom, y + middle_y / zoom, zoom

    def pan(self, dx_screen: float, dy_screen: float) -> None:
        """Move the picture by so many pixels, at once. A glide goes on: all of its way moves by as many pixels, so the
        point that a wheel notch zooms towards stays under the cursor that drags it."""
        def moved(x, y, zoom):
            return self._on_world(x - dx_screen / zoom, y - dy_screen / zoom, zoom)
        self.cam_x, self.cam_y, self.zoom = moved(self.cam_x, self.cam_y, self.zoom)
        if self._goal is not None:
            self._start, self._goal = moved(*self._start), moved(*self._goal)

    def zoom_around_mouse(self, mouse_x_screen: float, mouse_y_screen: float, zoom_factor: float,
                          seconds: float = 0.0) -> None:
        """Scale the zoom by zoom_factor, clamped to [min_zoom, max_zoom], keeping the world point under the cursor
        fixed (unless the picture would leave the world). With `seconds` it glides there, and factors that come while it
        still does add up. Non-finite or non-positive factors are ignored."""
        if not (math.isfinite(zoom_factor) and zoom_factor > 0.0):
            return
        world_x, world_y = self.screen_to_world(mouse_x_screen, mouse_y_screen)
        zoom = self._allowed((self._goal[2] if self._goal and seconds > 0.0 else self.zoom) * zoom_factor)
        self._move(world_x - mouse_x_screen / zoom, world_y - mouse_y_screen / zoom, zoom, seconds)

    def update(self, real_dt: float) -> None:
        """Glide on. Call once per frame; real_dt: seconds since the last one."""
        if self._goal is None:
            return
        self._elapsed += real_dt
        left = 1.0 - self._elapsed / self._seconds
        if left <= 0.0:
            (self.cam_x, self.cam_y, self.zoom), self._goal = self._goal, None
            return
        way = 1.0 - left ** 3                           # quick at first, so that it answers at once
        x, y, zoom = self._start
        octaves = math.log(self._goal[2] / zoom)
        self.zoom = zoom * math.exp(octaves * way)
        # The corner moves in proportion to 1 / zoom: then the point that is in the same place at both ends stays there
        part = math.expm1(-octaves * way) / math.expm1(-octaves) if abs(octaves) > 1e-9 else way
        self.cam_x = x + (self._goal[0] - x) * part
        self.cam_y = y + (self._goal[1] - y) * part

    def _allowed(self, zoom):
        return max(self.min_zoom, min(self.max_zoom, zoom))

    def _on_world(self, x, y, zoom):
        """(x, y, zoom) with the lower left corner of the view moved so far that the middle of the window is on the world."""
        half_w, half_h = self.width / 2.0 / zoom, self.height / 2.0 / zoom
        return min(max(x, -half_w), self.universe_w - half_w), min(max(y, -half_h), self.universe_h - half_h), zoom

    def _move(self, x, y, zoom, seconds):
        """Put the lower left corner of the view at (x, y), now or in so many seconds."""
        goal = self._on_world(x, y, zoom)
        if seconds <= 0.0 or not self.glides:
            (self.cam_x, self.cam_y, self.zoom), self._goal = goal, None
        else:
            self._goal, self._start = goal, (self.cam_x, self.cam_y, self.zoom)
            self._seconds, self._elapsed = seconds, 0.0

    # ------------------------------------------------------------------ what it shows

    def window(self, view_w: int, view_h: int, render_cell_size: int) -> ViewWindow:
        """The visible part of the world as view_w x view_h render cells of render_cell_size screen pixels."""
        return ViewWindow(self.cam_x, self.cam_y, self.zoom / render_cell_size, view_w, view_h)

    def screen_to_world(self, screen_x: float, screen_y: float) -> tuple[float, float]:
        world_x = (screen_x / self.zoom) + self.cam_x
        world_y = (screen_y / self.zoom) + self.cam_y
        return world_x, world_y
