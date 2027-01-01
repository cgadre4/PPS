"""
Who gets the mouse and the keys. The layers of the user interface lie one over the other, and every press of a button or a
key is for one of them only. Pure logic: no window, no camera.
"""
from collections.abc import Callable, Sequence
from typing import NamedTuple, Protocol

from particle_mesh.ui.kit.events import KeyPress, PointerState, Wheel


class Input(NamedTuple):
    """One frame of input."""
    pointer: PointerState               # screen pixels, y down
    presses: tuple[KeyPress, ...] = ()
    text: str = ""
    up: bool = False                    # Up and Down held, for the zoom at a steady rate
    down: bool = False
    seconds: float = 0.0                # since the previous frame, at most input.MAX_KEY_DT
    lost_focus: bool = False            # the user went to another window since then


class Tap:
    """Tells a tap on a key from holding it for something else: Space pauses, but together with a drag it pans."""
    SECONDS = 0.25          # held for longer, it was no tap

    def __init__(self):
        self._since = None          # when the press began that may still become a tap

    @property
    def begun(self) -> bool:
        """Whether the key is down and may still become a tap."""
        return self._since is not None

    def update(self, pressed: bool, held: bool, used: bool, now: float) -> bool:
        """One frame of input. Returns True when a tap has ended. pressed: the key went down since the last frame; it may
        already be up again. held: it is down. used: something else has happened that the key may have been meant for."""
        if pressed:
            self._since = now
        if self._since is None or used:
            self._since = None
            return False
        if held:
            return False
        since, self._since = self._since, None
        return now - since < self.SECONDS


class Layer(Protocol):
    """A part of the user interface that takes input."""

    def hit(self, x: float, y: float, passing: bool = False) -> bool:
        """Whether it has something at this place of the screen. passing: the pointer is on a drag that began in another
        layer. What has come up by itself, such as a message, is then not in its way."""

    def pointer(self, state: PointerState, active: bool) -> None:
        """One frame of the mouse. active: it is over this layer, or a drag that began here goes on. Otherwise the layer
        only learns that the pointer is elsewhere: no button is down for it, and the wheel rests."""

    def pressed_elsewhere(self) -> None:
        """A button went down for another layer: the user goes on there, and the keys are no longer for this one."""

    def keys(self, presses: Sequence[KeyPress], text: str) -> Sequence[KeyPress]:
        """The keys that went down and what they typed, in every frame, even if there are none. Returns those that it has
        no use for."""

    def takes_keys(self) -> bool:
        """Whether it wants all keys now, and the next press, wherever that is: a menu, the overlay or a number field is
        open."""

    def cancel(self) -> bool:
        """End whatever is going on (Esc). True if there was something."""

    def let_go(self) -> None:
        """The window has lost the focus during a drag of this layer. It ends, but not as if the user had let go: no button is
        clicked and nothing is thrown."""


class Router:
    """
    - The first button that goes down decides who owns the drag, until all buttons are up: the topmost layer under the
      pointer, or one that wants all keys, which closes what it has open. Nobody else sees a button or the wheel meanwhile,
      but they are told that the press was not for them.
    - The wheel is for the topmost layer under the pointer.
    - Keys go through the layers from the top. What is left runs commands, Space only once it has been let go.
    - When the window loses the focus, everything is let go.
    """

    def __init__(self, layers: Sequence[Layer], run: Callable[[KeyPress], None]):
        """layers: the topmost first. run: what a key does that no layer has used."""
        self._layers = tuple(layers)
        self._run = run
        self._owner: Layer | None = None
        self._under: Layer | None = None            # the topmost layer at the pointer
        self._buttons = (False, False, False)       # in the previous frame
        self._free: set[str] = set()
        self._space = Tap()
        self.pressed = False                        # a button went down in this frame, wherever

    def replace(self, old: Layer, new: Layer) -> None:
        """`new` takes the place of a layer that has no drag."""
        self._layers = tuple(new if layer is old else layer for layer in self._layers)
        self._under = new if self._under is old else self._under

    @property
    def owner(self) -> Layer | None:
        """Who has the drag that is going on."""
        return self._owner

    @property
    def busy(self) -> bool:
        """Whether a slow frame would be felt now: somebody has a drag, or Space is down, which counts only if it is let go
        soon."""
        return self._owner is not None or self._space.begun

    def over(self, layer: Layer) -> bool:
        """Whether the pointer is over this layer and nothing on top of it, whoever has the drag."""
        return self._under is layer

    def free(self, key: str) -> bool:
        """Whether "up" or "down" is held for nobody in particular: no layer had a use for it when it went down, and none
        has wanted all keys since. After that it has to be pressed anew."""
        return key in self._free

    def process(self, frame: Input) -> None:
        """One frame. The mouse comes first, because a command must find the drags as they are now."""
        pointer = frame.pointer
        if frame.lost_focus:
            if self._owner is not None:
                self._owner.let_go()
            pointer = pointer._replace(left=False, right=False, middle=False, ctrl=False, shift=False, space=False)
            frame = frame._replace(up=False, down=False)
        self._route_pointer(pointer)
        presses, taken = self._route_keys(frame)
        self._follow_held(frame, presses, taken)
        space = KeyPress("space")
        for press in presses:
            if press != space:
                self._run(press)
        used = self.pressed or taken or frame.lost_focus
        if self._space.update(space in presses, pointer.space, used, pointer.time):
            self._run(space)

    def _route_pointer(self, pointer):
        self._under = next((layer for layer in self._layers
                            if layer.hit(pointer.x, pointer.y, passing=self._owner not in (None, layer))), None)
        buttons = pointer.left, pointer.right, pointer.middle
        before, self._buttons = self._buttons, buttons
        self.pressed = any(now and not was for now, was in zip(buttons, before, strict=True))
        if not any(buttons):
            self._owner = None
        elif not any(now and was for now, was in zip(buttons, before, strict=True)):
            # Also if one button came up and another went down since the last frame
            self._owner = next((layer for layer in self._layers if layer.takes_keys()), self._under)
            for layer in self._layers:
                if layer is not self._owner:
                    layer.pressed_elsewhere()
        for layer in self._layers:
            active = layer is (self._owner if any(buttons) else self._under)
            seen = pointer if active else pointer._replace(left=False, right=False, middle=False)
            layer.pointer(seen if active and layer is self._under else seen._replace(wheel=Wheel()), active)

    def _route_keys(self, frame):
        """(the presses that nobody has used, whether some layer wanted all of them)"""
        presses, text, taken = frame.presses, frame.text, False
        for layer in self._layers:
            wanted = layer.takes_keys()
            presses = tuple(layer.keys(presses, text))
            if wanted or layer.takes_keys():
                text, taken = "", True
        return presses, taken

    def _follow_held(self, frame, presses, taken):
        held = {"up": frame.up, "down": frame.down}
        if taken:
            self._free.clear()
        else:
            self._free |= {press.key for press in presses if press.key in held and not press.repeat}
        self._free = {key for key in self._free if held[key]}
