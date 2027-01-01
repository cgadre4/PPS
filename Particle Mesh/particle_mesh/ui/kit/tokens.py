"""
Design tokens: the one place for colours, type, spacing and times. Lengths are logical pixels (scale 1.0 = 1080p),
colours are straight, not premultiplied: red, green and blue in 0-255, alpha in 0-1.

The idea: the simulation is the picture, the UI is quiet glass around it. Neutral cards, one accent, and status colours
that never decorate.
"""
from typing import NamedTuple


class Color(NamedTuple):
    r: int
    g: int
    b: int
    a: float = 1.0


def ui_scale(height: int, factor: float = 1.0) -> float:
    """Device pixels per logical pixel for a window of this height. factor: the user's own."""
    return max(1.0, height / 1080 * .875) * factor


# Surfaces: neutral, slightly cool. SURFACE lies over the blurred canvas, SURFACE_SOLID is the same card without blur
SURFACE = Color(17, 19, 25, 0.84)
SURFACE_SOLID = Color(17, 19, 25, 0.93)
POPOVER = Color(36, 39, 49, 0.98)           # menus, tooltips, toasts
FIELD = Color(10, 12, 17)                   # an open number field: opaque, it covers the value it replaces
FILL_1 = Color(255, 255, 255, 0.06)         # wells: segmented track, button
FILL_2 = Color(255, 255, 255, 0.10)         # hover
FILL_3 = Color(255, 255, 255, 0.17)         # selected, pressed
HAIRLINE = Color(255, 255, 255, 0.09)
EDGE_LIGHT = Color(255, 255, 255, 0.10)     # added along the upper edge of a card
VEIL = Color(17, 19, 25, 0.62)              # over a picture that is switched off
TRACK = Color(255, 255, 255, 0.18)
HOME = Color(255, 255, 255, 0.34)           # the mark at a slider's default
SHADE = Color(0, 0, 0, 0.35)                # the dark edge that lifts a knob off its track

TEXT = Color(240, 242, 247)
TEXT_2 = Color(184, 190, 204)
TEXT_3 = Color(158, 165, 182)
TEXT_OFF = Color(138, 144, 160)             # disabled
ON_ACCENT = Color(10, 18, 32)
KNOB = Color(250, 251, 253)
KNOB_OFF = Color(150, 155, 168)

ACCENT = Color(122, 184, 255)
ACCENT_HOVER = Color(150, 200, 255)
ACCENT_PRESSED = Color(98, 160, 232)
ACCENT_TEXT = Color(176, 213, 255)          # small text on ACCENT_SOFT
ACCENT_SOFT = Color(122, 184, 255, 0.20)
ACCENT_SOFT_HOVER = Color(122, 184, 255, 0.28)
WARN = Color(255, 190, 92)
DANGER = Color(255, 107, 107)
OK = Color(112, 214, 160)
HOLD = Color(192, 160, 255)                 # the ring of the hand that holds particles

# Role: size, weight
TYPE: dict[str, tuple[float, str]] = {
    "heading": (17, "semibold"),
    "title": (15, "semibold"),
    "body": (13, "regular"),
    "strong": (13, "semibold"),
    "label": (12.5, "regular"),
    "caption": (12, "regular"),
}

# 4 px grid
SM, MD, LG, XL = 8, 12, 16, 24
R_CARD, R_CTRL, R_SEG, R_TIP = 14, 8, 6, 10
ROW = 44                                    # a slider with its label
CTRL_H = 32
SHADOW = 28                                 # how far the soft shadow of a card reaches
SHADOW_ALPHA = 0.42
REACH = 6                                   # how far a widget may draw outside its rectangle (halo, focus ring)
WHEEL_STEP = 48                             # scrolling per wheel notch
SCROLL_FADE = 12
DOUBLE_CLICK_REACH = 4                      # between the two presses


class Motion:
    """Times in seconds."""
    TOOLTIP_DELAY = 0.45
    TOOLTIP_AGAIN = 0.10                    # when another one was open just before
    TOOLTIP_MEMORY = 0.40                   # how long "just before" lasts
    TOAST = 4.0
    FADE = 0.12                             # of what opens, closes and folds, and of what slides to another place
    HOVER = 0.08                            # of the colours of what the pointer is on
    DOUBLE_CLICK = 0.35
