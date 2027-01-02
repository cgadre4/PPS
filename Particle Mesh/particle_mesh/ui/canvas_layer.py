"""
The scene as the lowest layer of the user interface: what the mouse does on it. Zoom is the mouse wheel (towards the cursor),
Ctrl+left drag, or the up/down arrows; the size of the brush is Shift+wheel or Ctrl+right drag, its density, heat
or strength Ctrl+wheel; middle drag and Space+left drag pan. The left button uses the chosen tool (ui.tools), the right one always
erases.
"""
import enum
import math
from collections.abc import Mapping, Sequence

from particle_mesh.render.camera import EASE_SECONDS
from particle_mesh.render.ring import Ring
from particle_mesh.ui.adapters import HIDDEN, ParamValue
from particle_mesh.ui.kit import tokens
from particle_mesh.ui.kit.events import KeyPress, PointerState
from particle_mesh.ui.router import Input, Router
from particle_mesh.ui.session import FIRST_STEPS, Session
from particle_mesh.ui.tool_uses import Spot
from particle_mesh.ui.tools import ERASER, TOOLS, Tool, amount_of

# Drag sensitivity: zoom / brush radius scale by exp(DRAG_RATE * vertical drag in window heights)
DRAG_RATE = 5.0
# Up/Down arrow zoom speed, ln(zoom factor) per second: 1.02x per frame at 120 FPS, now independent of the frame rate
KEY_ZOOM_RATE = 120.0 * math.log(1.02)
# Per wheel notch: of the density or the strength, with Ctrl; and of the size, with Shift
AMOUNT_STEP, SIZE_STEP = 1.3, 1.2
LINEAR_STEP = 1.0 / 20.0        # of its range, for what can be 0: no factor would lead away from there
SAID_SECONDS = 0.8              # so long the words at the pointer stay that say what came of it
# Zoom factor per wheel notch, towards the cursor
WHEEL_ZOOM_STEP = 1.2
# By ui.tools.Tool.ring. "warning" is for a tool that adds particles, when it cannot
RING_COLORS = {"accent": tokens.ACCENT[:3], "danger": tokens.DANGER[:3], "warning": tokens.WARN[:3],
               "hold": tokens.HOLD[:3]}
TAG_GAP = 0.02                  # of the window's height, between the ring and the words under it
# The buttons of a GestureTracker
LEFT, RIGHT, MIDDLE = 0, 1, 2


class Gesture(enum.Enum):
    """What a mouse button that is held down in the scene does."""
    PAN = enum.auto()
    ZOOM = enum.auto()
    SIZE = enum.auto()          # of the brush
    TOOL = enum.auto()          # whatever the tool does


class GestureTracker:
    """The buttons and modifiers of the press decide what it is until that button is released."""

    def __init__(self):
        self.owner = None                       # the running Gesture, or None
        self.button = None                      # which one started it: LEFT, RIGHT, MIDDLE or None
        self._before = (False, False, False)    # the buttons in the previous frame

    def update(self, lmb: bool, rmb: bool, mmb: bool, ctrl: bool, space: bool, pans: bool = False) -> bool:
        """One frame of input. Returns True on the frame a gesture starts. ctrl, space and pans only count on that frame.
        A button pressed while another gesture runs starts nothing, not even once that one has ended. pans: the left button
        moves the view by itself."""
        now, before = (lmb, rmb, mmb), self._before
        self._before = now
        if self.owner is not None:
            if now[self.button]:
                return False
            self.owner = self.button = None
        for button, (down, was_down) in enumerate(zip(now, before, strict=True)):
            if down and not was_down:
                self.button = button
                self.owner = self._gesture(button, ctrl, space, pans)
                return True
        return False

    def cancel(self) -> bool:
        """End the drag although its button is still down; the next one needs a press of its own. Returns whether there
        was one."""
        if self.owner is None:
            return False
        self.owner = self.button = None
        return True

    @staticmethod
    def _gesture(button, ctrl, space, pans):
        left = button == LEFT
        if button == MIDDLE or (left and space):
            return Gesture.PAN
        if ctrl:
            return Gesture.ZOOM if left else Gesture.SIZE
        return Gesture.PAN if left and pans else Gesture.TOOL


class CanvasLayer:
    def __init__(self, session: Session, tools: Mapping[str, Tool] = TOOLS):
        self.session = session
        self.tools = tools
        self.gesture = GestureTracker()
        self.ring: Ring | None = None                           # the brush in this frame
        self.tag: tuple[str, float, float] | None = None        # words about it, and the place of their middle in pixels
        self._state = self._before = PointerState(0.0, 0.0)     # in this frame, and in the one before
        self._said = "", 0.0                                    # what the wheel has changed, and until when that is shown
        self._rests: tuple[float, float] | None = None          # where the mouse is that has not moved yet
        self._moved = False
        self._started = False                                   # a drag begins in this frame
        self._anchor = (0.0, 0.0)                               # where the last one began
        self._tool = self._chosen                               # of the drag that is going on, or was the last
        self._use = None                                        # tools.ToolUse, once that tool has something to do
        session.cancel_drag, session.tool_at_work = self.cancel, lambda: self._use is not None

    @property
    def _chosen(self):
        return self.tools[self.session.controls.tool]

    # ---- as a layer: only what has to happen before the commands of this frame

    def hit(self, x: float, y: float, passing: bool = False) -> bool:
        return True

    def pressed_elsewhere(self) -> None:
        pass

    def pointer(self, state: PointerState, active: bool) -> None:
        self._before, self._state = self._state, state
        self._rests = self._rests or (state.x, state.y)
        self._moved = self._moved or (state.x, state.y) != self._rests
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

    def let_go(self) -> None:
        self.cancel()                           # nobody has let go here: nothing flies off, and no dialog opens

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
        if state.wheel.plain:
            camera.zoom_around_mouse(x, y, WHEEL_ZOOM_STEP ** state.wheel.plain, EASE_SECONDS)
        for notches, what, key, step in ((state.wheel.ctrl, "density", amount_of(session, tool), AMOUNT_STEP),
                                         (state.wheel.shift, "size", tool.size, SIZE_STEP)):
            if key == "spacing":                # less of it is denser, by the square
                step **= -0.5
            if notches:
                self._said = self._turn(tool, what, key, step, notches), state.time + SAID_SECONDS
        session.sight.move(frame.seconds)
        session.look_for_answers(busy=self._use is not None)            # which may end the drag

        size = session.param(tool.size) if tool.size is not None else 0.0
        if self.gesture.owner is Gesture.TOOL:
            spot = Spot(*camera.screen_to_world(x, y), size / camera.zoom)
            self._go_on(spot if router.over(self) else None, frame.seconds)
        self._show_brush(tool, gesture, size, router.over(self))

    def _turn(self, tool, what, key, step, notches):
        """Make a setting of a tool `step` times as large with every notch, which is an edit only if its slider makes one. Returns
        what there is to say about it. what: how to call it if the tool has none."""
        if key is None:
            return f"{tool.label} has no {what}"
        value = ParamValue(self.session, key)
        if HIDDEN.get(key, lambda session: False)(self.session):
            return f"{tool.label} has no {value.label.lower()} now"
        if value.idle:
            return value.idle
        spec = value.spec
        if spec.low == 0.0 and spec.scale == "linear":
            value.set(value.get() + notches * LINEAR_STEP * spec.high)
        else:
            value.set(value.get() * step ** notches)
        return f"{value.label} {self._words(tool, key)}"

    def _words(self, tool, key):
        """The value of a setting, and how many particles the tool adds with it, if that is one of its own."""
        value, adds = ParamValue(self.session, key), tool.adds if key in tool.params else None
        return ", ".join([value.text(value.get()), *([adds(self.session)] if adds else [])])

    def _show_brush(self, tool, gesture, size, over_scene):
        """The ring around the pointer, unless it would only be in the way: over the panels, while the view moves, and
        before the mouse has been touched at all."""
        camera, outline, (said, until) = self.session.camera, None, self._said
        gap, says = TAG_GAP * camera.height, over_scene and self._state.time < until
        self.ring, self.tag = None, (said, self._state.x, self._state.y + gap) if says else None
        if tool.outline is not None:
            outline = tool.outline(self.session)
            if outline is None:
                return
        resizes = gesture is Gesture.SIZE and tool.size is not None
        hidden = gesture in (Gesture.PAN, Gesture.ZOOM) or not (self._moved and over_scene)
        aim, circle = getattr(self._use, "aim", None), getattr(self._use, "circle", None)
        at = outline.at if aim is None and outline is not None else aim
        if circle is not None:
            at, size, resizes = circle[:2], circle.radius * camera.zoom, False
        stays = at is not None
        if tool.ring is None or (hidden and not resizes and not stays):
            return
        # It stays where a resize began, so that its size can be judged against the scene instead of chasing the cursor
        x, y = self._anchor if resizes else (self._state.x, self._state.y)
        if stays:
            x, y = (at[0] - camera.cam_x) * camera.zoom, camera.height - (at[1] - camera.cam_y) * camera.zoom
        refused = tool.adds is not None and (self.session.refused or self.session.engine.editor.is_full)
        half_width, half_height, angle, hole = (
            (outline.width / 2, outline.height / 2, outline.angle, outline.hole) if outline else (size, 0.0, 0.0, 0.0))
        self.ring = Ring((x, y), half_width, RING_COLORS["warning" if refused else tool.ring], half_height, angle, hole,
                         tool.mark(self.session), (self._state.x - x, self._state.y - y) if aim is not None else None)
        if resizes or says:
            below = half_width * abs(math.sin(angle)) + half_height * math.cos(angle) if half_height else half_width
            self.tag = self._words(tool, tool.size) if resizes else said, x, y + below + gap

    def _go_on(self, spot, seconds):
        """The tool at work. It begins as soon as the pointer is over the scene, and rests while it is not."""
        if self._use is not None:
            self._use.move(spot, seconds)
        elif spot is not None:
            self.session.notices.withdraw(FIRST_STEPS)
            # What still waits comes first, and what begins to wait ends the drag (Pending): so nothing changes the force or the
            # solver between begin() and end(). It may have ended this drag as well
            self.session.finish_change()
            if self.gesture.owner is Gesture.TOOL:
                self._use = self._tool.use(self.session)
                self._use.begin(spot)
