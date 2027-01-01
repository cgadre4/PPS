"""
The cards of the screen as one layer. They are hidden and shown together by a single opacity, and the cards that stand
in their place meanwhile, the bare ones, come as they go. Hidden ones are kept up to date, a few at a time, so that they
come back without any painting. After a new layout the old picture goes little by little (`before`).
"""
import math
from collections.abc import Sequence
from time import perf_counter

from particle_mesh.ui.kit.events import Dirty
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.painter import Box
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.popovers import Fade, Layer
from particle_mesh.ui.kit.surface import Surface

TURNS = 4                       # frames until every card has been asked whether it has changed, while the user rests
HIDDEN_TURNS = 24               # the same while nobody sees them


class Cards:
    def __init__(self, width: int, height: int, scale: float, moves: bool):
        """width, height: of the window in pixels. moves: False: no fades."""
        self.panels: list[Panel] = []           # bottom to top
        self.surface = Surface("cards", width, height, scale)
        self.surface.panels = self.panels
        self.bare = Layer("bare", width, height, kept=True, moves=moves)
        self.is_open = True
        self.moves = moves
        self._fade, self._before = Fade(1.0, moves), Fade(0.0, moves)
        self._time: float | None = None         # of the last refresh()
        self._turn = 0                          # whose turn it is

    def load_bare(self, panels: Sequence[Panel], places: Sequence[Rect]) -> None:
        """The cards that are there while the others are hidden. places: see Layer.load."""
        self.bare.load(panels, self.surface.scale, places)

    def open(self, is_open: bool) -> None:
        """Shows the cards, or hides them. A number that is being typed is dropped."""
        if is_open != self.is_open:
            self.is_open, self.bare.open = is_open, not is_open
            self.bare.look_again()
            for panel in self.panels:
                panel.close_editor()

    @property
    def live(self) -> Sequence[Panel]:
        """Those that the mouse and the keys can reach, as far as they are visible."""
        return self.panels if self.is_open else self.bare.panels

    @property
    def opacity(self) -> float:
        return self._fade.opacity

    @property
    def bare_opacity(self) -> float:
        """Of the cards that stand in the place of the others."""
        return 1.0 - self.opacity if self.bare.told else 0.0

    @property
    def before(self) -> float:
        """How much is still seen of what was there before the last new layout, 1 to 0."""
        return self._before.opacity

    def covered(self) -> list[Box]:
        """Where there are cards that can be seen, in pixels of the screen."""
        return [*(self.surface.covered() if self.opacity else ()), *(self.bare.covered() if self.bare_opacity else ())]

    @property
    def told(self) -> bool:
        """Whether take() has given all of it."""
        return self.surface.told and (self.bare.told or not self.bare.panels)

    def refresh(self, time: float, budget: float, resting: bool) -> bool:
        """Moves the fades on, asks the cards what has changed, and paints for `budget` seconds. False: there is more
        to paint. resting: each card is asked in one of TURNS frames."""
        began = perf_counter()
        passed, self._time = 0.0 if self._time is None else max(0.0, time - self._time), time
        self._fade.move(self.is_open, passed)
        self._before.move(False, passed)
        hidden = not self.opacity
        turns = HIDDEN_TURNS if hidden else TURNS
        self._turn = (self._turn + 1) % turns
        for i, panel in enumerate(self.panels):
            if panel.visible:
                if not hidden:
                    panel.animate(time, self.moves)
                if not (resting or hidden) or i % turns == self._turn:
                    panel.refresh()
        # What the new widgets took to make counts too, but something is painted in every frame
        budget = max(budget - (perf_counter() - began), budget / 4)
        settled = self.surface.settle(budget)
        return self.bare.refresh(time, budget if settled else 0.0) and settled

    def take(self, room: float = math.inf) -> list[Dirty]:
        """What has changed, as Ui.take_dirty gives it."""
        cards = self.surface.take(room)
        if any(dirty.eases and dirty.last for dirty in cards):
            self._before.opacity = float(self.moves)
        return cards + self.bare.take(math.inf if self.bare.told else room)
