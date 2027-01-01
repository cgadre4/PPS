"""
Where the cards lie, in logical pixels, for every size of the window. The scene is the picture, so the cards keep to its
edges: a bar at the top, the tools on the left, the settings on the right, and what the tool needs under the hand.
"""
from typing import NamedTuple

from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.layout import Rect

MARGIN, GAP = T.LG, T.MD            # to the edge of the window, between two cards
BAR, DOCK = 48, 60                  # height of the cards at the top and at the bottom
INSPECTOR = 352                     # width
STATUS, RAMP = 324, 176             # width of the status card, and of the colours in the legend...
SHORT_STATUS, SHORT_RAMP = 280, 96  # ...in a window that is not ROOMY
PAD = 16                            # inside a card
# The tools: the side of a button, the space between two and around them, and that for the line between two groups
TOOL, TOOL_GAP, TOOL_PAD, TOOL_LINE = 44, 4, 8, 9
RAIL = TOOL + 2 * TOOL_PAD          # width with one column of them
# Windows, in logical pixels. In one smaller than ROOMY some cards leave something out, in one that is not even FAIR more of
# them do. None is smaller than ui.scale.SMALLEST
ROOMY, FAIR = (1600, 900), (1280, 720)


class Places(NamedTuple):
    """For one size of the window."""
    window: Rect
    free: Rect                      # what the inspector leaves, without the margins

    @classmethod
    def of(cls, window: Rect) -> "Places":
        width = window.w - 2 * MARGIN - INSPECTOR - GAP
        return cls(window, Rect(MARGIN, MARGIN, width, window.h - 2 * MARGIN))

    @property
    def roomy(self) -> bool:
        return self.window.w >= ROOMY[0] and self.window.h >= ROOMY[1]

    @property
    def fair(self) -> bool:
        return self.window.w >= FAIR[0] and self.window.h >= FAIR[1]

    @property
    def status(self) -> float:
        """Width of the status card."""
        return STATUS if self.roomy else SHORT_STATUS

    @property
    def ramp(self) -> float:
        """Width of the colours in the legend."""
        return RAMP if self.roomy else SHORT_RAMP

    @property
    def inspector(self) -> Rect:
        """The most that it may take."""
        top = MARGIN + BAR + GAP
        return Rect(self.window.right - MARGIN - INSPECTOR, top, INSPECTOR, self.window.bottom - MARGIN - top)

    def top_left(self, width: float) -> Rect:
        return Rect(MARGIN, MARGIN, width, BAR)

    def top_middle(self, width: float, left: float) -> Rect:
        """Over the middle of the scene, but not further left than `left`."""
        return Rect(max(left, round(self.free.centre[0] - width / 2)), MARGIN, width, BAR)

    def top_right(self, width: float) -> Rect:
        return Rect(self.window.right - MARGIN - width, MARGIN, width, BAR)

    def bare_buttons(self, count: int) -> Rect:
        """So many cards with one button each, side by side in the upper right corner."""
        return self.top_right(count * (BAR + GAP) - GAP)

    def rail_columns(self, tools: int, groups: int) -> int:
        """In how many columns so many tools stand, 1 or 2. One reaches from the middle no further down than to the cards at the
        bottom, a second row of them included."""
        height = tools * (TOOL + TOOL_GAP) - TOOL_GAP + 2 * TOOL_PAD + (groups - 1) * TOOL_LINE
        return 1 if height <= self.window.h - 2 * (MARGIN + 2 * DOCK + 2 * GAP) else 2

    def rail(self, width: float, height: float) -> Rect:
        return Rect(MARGIN, round((self.window.h - height) / 2), width, height)

    def bottom_left(self, width: float) -> Rect:
        return Rect(MARGIN, self.window.bottom - MARGIN - DOCK, width, DOCK)

    def bottom_right(self, width: float, over_all: bool = False) -> Rect:
        """over_all: at the edge of the window, because there is no inspector."""
        right = self.window.right - MARGIN if over_all else self.free.right
        return Rect(right - width, self.window.bottom - MARGIN - DOCK, width, DOCK)

    def bottom_middle(self, width: float, right_card: float) -> Rect | None:
        """Between the status card and one of the width right_card. None: there is no room for that."""
        left, right = self.free.x + self.status + GAP, self.free.right - right_card - GAP
        if width > right - left:
            return None
        x = round(self.free.centre[0] - width / 2)
        if x - left < GAP or right - x - width < GAP:       # then rather as far from the one as from the other
            x = round((left + right - width) / 2)
        return Rect(x, self.window.bottom - MARGIN - DOCK, width, DOCK)

    def second_row(self, width: float) -> Rect | None:
        """Above the cards at the bottom, where all of the width is free."""
        if width > self.free.w:
            return None
        return Rect(round(self.free.centre[0] - width / 2), self.window.bottom - MARGIN - 2 * DOCK - GAP, width, DOCK)

    def over(self, card: Rect, width: float, height: float, beside: Rect) -> Rect:
        """A card that opens above another one, at its left end; next to `beside` if it would reach that."""
        place = Rect(card.x, card.y - GAP - height, width, height)
        return place._replace(x=beside.right + GAP) if place.overlaps(beside.inset(-GAP)) else place
