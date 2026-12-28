"""
The scene as the lowest layer of the user interface: what the mouse does on it. Zoom is the mouse wheel (towards the cursor),
Ctrl+left drag, or the up/down arrows; the size of the brush is Ctrl+right drag; middle drag and Space+left drag pan. The
left button uses the chosen tool (ui.tools), the right one always erases.
"""
import math
from collections.abc import Mapping, Sequence

from particle_mesh.render.camera import EASE_SECONDS
from particle_mesh.render.mesh_renderer import Ring
from particle_mesh.ui.gestures import RIGHT, Gesture, GestureTracker
from particle_mesh.ui.kit.events import KeyPress, PointerState
from particle_mesh.ui.router import Input, Router
from particle_mesh.ui.session import Session
from particle_mesh.ui.tools import ERASER, TOOLS, Spot, Tool

# Drag sensitivity: zoom / brush radius scale by exp(DRAG_RATE * vertical drag in window heights)
DRAG_RATE = 5.0
# Up/Down arrow zoom speed, ln(zoom factor) per second: 1.02x per frame at 120 FPS, now independent of the frame rate
KEY_ZOOM_RATE = 120.0 * math.log(1.02)
# Zoom factor per wheel notch, towards the cursor
WHEEL_ZOOM_STEP = 1.2


class CanvasLayer:
    def __init__(self, session: Session, tools: Mapping[str, Tool] = TOOLS):
        self.session = session
        self.tools = tools
        self.gesture = GestureTracker()
        self.ring: Ring | None = None                           # where the brush is in this frame, for the picture
        self._state = self._before = PointerState(0.0, 0.0)     # in this frame, and in the one before
        self._started = False                                   # a drag begins in this frame
        self._anchor = (0.0, 0.0)                               # where the last one began
        self._tool = self._chosen                               # of the drag that is going on, or was the last
        self._use = None                                        # tools.ToolUse, once that tool has something to do
        session.cancel_drag = self.cancel

    @property
    def _chosen(self):
        return self.tools[self.session.controls.tool]

    # ---- as a layer: only what has to happen before the commands of this frame

    def hit(self, x: float, y: float) -> bool:
        return True

    def pointer(self, state: PointerState, active: bool) -> None:
        self._before, self._state = self._state, state
        self._started = self.gesture.update(state.left, state.right, state.middle, state.ctrl, state.space,
                                            pans=self._chosen.use is None)
        if self._use is not None and (self._started or self.gesture.owner is not Gesture.TOOL):
            use, self._use = self._use, None
            use.end()                           # before an undo, which brings back what the engine knew then
        if self._started:
            self._anchor = state.x, state.y
            erases = self.gesture.button == RIGHT and self.gesture.owner is Gesture.TOOL
            self._tool = self.tools[ERASER] if erases else self._chosen

    def keys(self, presses: Sequence[KeyPress], text: str) -> Sequence[KeyPress]:
        return presses

    def takes_keys(self) -> bool:
        return False

    def cancel(self) -> bool:
        """End the drag although its button is still down. Returns whether there was one."""
        if self._use is not None:
            use, self._use = self._use, None
            use.cancel()
        return self.gesture.cancel()

    # ---- once per frame, after the router

    def frame(self, frame: Input, router: Router) -> None:
        """Move the camera, size the brush and use the tool."""
        session, state = self.session, self._state
        camera, gesture = session.camera, self.gesture.owner            # a command may have cancelled it
        tool = self._tool if gesture in (Gesture.TOOL, Gesture.SIZE) else self._chosen
        # The camera counts from below. The frame that starts a drag only latches where it did: there is no movement yet
        x, y = state.x, camera.height - state.y
        dx, dy = (0.0, 0.0) if self._started else (state.x - self._before.x, self._before.y - state.y)
        growth = math.exp(dy / camera.height * DRAG_RATE)

        # At a fixed rate per second
        direction = router.free("up") - router.free("down")
        if direction:
            camera.zoom_around_mouse(x, y, math.exp(direction * KEY_ZOOM_RATE * frame.seconds))
        if gesture is Gesture.PAN:
            camera.pan(dx, dy)
        elif gesture is Gesture.ZOOM and dy != 0.0:                     # held still it must not end a glide
            camera.zoom_around_mouse(self._anchor[0], camera.height - self._anchor[1], growth)
        elif gesture is Gesture.SIZE and tool.size is not None:
            session.set_param(tool.size, session.param(tool.size) * growth)
        if state.wheel:
            camera.zoom_around_mouse(x, y, WHEEL_ZOOM_STEP ** state.wheel, EASE_SECONDS)
        session.move_camera(frame.seconds)
        session.look_for_answers()

        size = session.param(tool.size) if tool.size is not None else 0.0
        if gesture is Gesture.TOOL:
            spot = Spot(*camera.screen_to_world(x, y), size / camera.zoom, (state.x, state.y), size)
            self._go_on(spot if router.over(self) else None, frame.seconds)
        # The ring stays where a resize began, so that its size can be judged against the scene instead of chasing the cursor
        ring_x, ring_y = self._anchor if gesture is Gesture.SIZE else (state.x, state.y)
        self.ring = None if tool.ring is None else Ring((ring_x / camera.width, 1.0 - ring_y / camera.height), size,
                                                        tool.ring == "danger")

    def _go_on(self, spot, seconds):
        """The tool at work. It begins as soon as the pointer is over the scene, and rests while it is not."""
        if self._use is not None:
            self._use.move(spot, seconds)
        elif spot is not None:
            self._use = self._tool.use(self.session)
            self._use.begin(spot)
