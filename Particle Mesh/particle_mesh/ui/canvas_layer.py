"""
The scene as the lowest layer of the user interface: what the mouse does on it. Zoom is the mouse wheel (towards the cursor),
Ctrl+left drag, or the up/down arrows; brush size is Ctrl+right drag; the rest pans, paints or erases.
"""
import math
from collections.abc import Sequence
from dataclasses import dataclass

from particle_mesh.render.camera import EASE_SECONDS
from particle_mesh.ui.gestures import Gesture
from particle_mesh.ui.kit.events import KeyPress, PointerState
from particle_mesh.ui.router import Input, Router
from particle_mesh.ui.session import Session

# Drag sensitivity: zoom / brush radius scale by exp(DRAG_RATE * vertical drag in window heights)
DRAG_RATE = 5.0
# Up/Down arrow zoom speed, ln(zoom factor) per second: 1.02x per frame at 120 FPS, now independent of the frame rate
KEY_ZOOM_RATE = 120.0 * math.log(1.02)
# Zoom factor per wheel notch, towards the cursor
WHEEL_ZOOM_STEP = 1.2


@dataclass
class FrameIntent:
    """What the user asked for this frame, after camera and panel handling."""
    # Where the brush ring is drawn: the cursor, or the resize drag's start while resizing. 0 to 1, y up
    ring_norm: tuple[float, float]
    world_x: float
    world_y: float
    world_radius: float
    spawn: bool
    erase: bool
    spawn_count: int
    held: bool              # no button has gone down in this frame: the drag, if there is one, is not new
    seconds: float          # since the previous frame, at most input.MAX_KEY_DT


class CanvasLayer:
    def __init__(self, session: Session):
        self.session = session
        self._state = self._before = PointerState(0.0, 0.0)     # in this frame, and in the one before
        self._started = False                                   # a drag begins in this frame
        self._anchor = (0.0, 0.0)                               # where the last one began

    # ---- as a layer: only what has to happen before the commands of this frame

    def hit(self, x: float, y: float) -> bool:
        return True

    def pointer(self, state: PointerState, active: bool) -> None:
        session = self.session
        self._before, self._state = self._state, state
        before = session.gesture.owner
        self._started = session.gesture.update(state.left, state.right, state.middle, state.ctrl, state.space)
        if self._started:
            self._anchor = state.x, state.y
        if before is Gesture.ERASE and (self._started or session.gesture.owner is not Gesture.ERASE):
            session.engine.end_erasing()        # undo brings back what the engine knew then

    def keys(self, presses: Sequence[KeyPress], text: str) -> Sequence[KeyPress]:
        return presses

    def takes_keys(self) -> bool:
        return False

    def cancel(self) -> bool:
        return self.session.end_drag()

    # ---- once per frame, after the router

    def frame(self, frame: Input, router: Router) -> FrameIntent:
        """Move the camera and size the brush. Returns what is to be painted or erased."""
        session, state = self.session, self._state
        camera, gesture = session.camera, session.gesture.owner         # a command may have cancelled it
        # The camera counts from below. The frame that starts a drag only latches where it did: there is no movement yet
        x, y = state.x, camera.height - state.y
        anchor_x, anchor_y = self._anchor[0], camera.height - self._anchor[1]
        dx, dy = (0.0, 0.0) if self._started else (state.x - self._before.x, self._before.y - state.y)
        growth = math.exp(dy / camera.height * DRAG_RATE)

        # At a fixed rate per second
        direction = router.free("up") - router.free("down")
        if direction:
            camera.zoom_around_mouse(x, y, math.exp(direction * KEY_ZOOM_RATE * frame.seconds))
        if gesture is Gesture.PAN:
            camera.pan(dx, dy)
        elif gesture is Gesture.ZOOM and dy != 0.0:                     # held still it must not end a glide
            camera.zoom_around_mouse(anchor_x, anchor_y, growth)
        elif gesture is Gesture.BRUSH_SIZE:
            session.set_param("brush_radius", session.param("brush_radius") * growth)
        if state.wheel:
            camera.zoom_around_mouse(x, y, WHEEL_ZOOM_STEP ** state.wheel, EASE_SECONDS)
        session.move_camera(frame.seconds)

        # The ring stays where a resize began, so that its size can be judged against the scene instead of chasing the
        # cursor. A stroke that crosses the panel pauses there: the user cannot see what it does
        ring_x, ring_y = (anchor_x, anchor_y) if gesture is Gesture.BRUSH_SIZE else (x, y)
        world_x, world_y = camera.screen_to_world(x, y)                 # of the picture that this frame draws
        controls, here = session.controls, router.over(self)
        return FrameIntent((ring_x / camera.width, ring_y / camera.height), world_x, world_y, controls.radius / camera.zoom,
                           spawn=gesture is Gesture.SPAWN and here, erase=gesture is Gesture.ERASE and here,
                           spawn_count=max(1, int(math.pi * controls.radius ** 2 * controls.spawn_density)),
                           held=not self._started, seconds=frame.seconds)
