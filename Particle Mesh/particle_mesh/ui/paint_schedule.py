"""
How much of the user interface is done in a frame: whether all cards are asked what has changed, how long they may be
painted, and how what is new gets to the window without anybody seeing a part of a card.
"""
from time import perf_counter

from particle_mesh.render.compose import UiPlane
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.render.window_shader import BEFORE
from particle_mesh.ui.kit.cards import TURNS
from particle_mesh.ui.kit.ui import Ui

# Seconds for all of it in a frame, and pixels for handing over. A new layout then takes a few frames, and none of them
# long. LEAST: what is for painting even if a click has used up the time, or a slow computer would never get done.
BUDGET, LEAST, ROOM = 0.002, 0.0005, 3e5


class PaintSchedule:
    def __init__(self):
        self._began = 0.0
        self._spent = 0.0               # seconds since the last frame, by what the user did
        self._turn = 0
        self._awake = TURNS             # frames for which everything is looked at

    def wake(self) -> None:
        """The user does something, or something else than the simulation has changed: the next frames look at everything."""
        self._awake = 2 * TURNS

    @property
    def resting(self) -> bool:
        """Whether nothing but the simulation changes, so that some frames may pass until the cards show it: to ask all of
        them in every frame would take as long as a tenth of a small scene."""
        return not self._awake

    def spent(self, seconds: float) -> None:
        """Input has taken so long. It counts for the next frame."""
        self._spent = seconds

    def begin(self) -> None:
        """The cards' part of a frame begins."""
        self._began, self._spent = perf_counter() - self._spent, 0.0

    def next_turn(self) -> bool:
        """Once per frame, after `resting` has been read. Whether it is the turn of what is asked in one of TURNS frames."""
        self._awake = max(0, self._awake - 1)
        self._turn = (self._turn + 1) % TURNS
        return self._turn == 0

    @property
    def budget(self) -> float:
        """Seconds that are left for painting in this frame."""
        return max(BUDGET - (perf_counter() - self._began), LEAST)


def hand_over(ui: Ui, interface: UiTiles | UiPlane) -> None:
    """Gives the window what has changed. What belongs together is shown with its last part."""
    for dirty in ui.take_dirty(ROOM):
        if dirty.layer != "cards":
            interface.show(dirty.layer, dirty)
        elif not dirty.together:
            interface.put(dirty)
        else:
            interface.prepare(dirty)
            if dirty.last:
                interface.switch(dirty.eases and ui.moves)
    for layer, opacity in ui.opacity.items():
        interface.place(layer, opacity)
    interface.place(BEFORE, ui.cards.before)
    interface.dim(ui.dim)
