"""
Fonts by weight, and cached coverage masks of the texts drawn with them.

Segoe UI is read from the user's own Windows folder. It is licensed with Windows, so it is never copied anywhere. Where
it is missing, Pillow's built-in Aileron takes over; it has one weight, so semibold is thickened by part of a pixel.
"""
import bisect
import functools
import os

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from particle_mesh.ui.kit import tokens

_FOLDER = os.path.join(os.environ.get("WINDIR", "C:/Windows"), "Fonts")
_FACES = {
    "regular": ("segoeui.ttf", "DejaVuSans.ttf", "NotoSans-Regular.ttf"),
    "semibold": ("seguisb.ttf", "segoeuib.ttf", "DejaVuSans-Bold.ttf", "NotoSans-SemiBold.ttf"),
}
ELLIPSIS = "..."
# Texts are measured for the layout at this size, where rounding of the letter widths no longer matters
_MEASURE = 100
_fallback_only = False


def use_fallback(on: bool) -> None:
    """Draw with the built-in font even where a better one is installed (tests, tools/ui_gallery.py)."""
    global _fallback_only
    if on != _fallback_only:
        _fallback_only = on
        for cached in (_face, text_mask, text_width, cap_height, has_glyph):
            cached.cache_clear()


@functools.lru_cache(64)
def _face(weight: str, px: int) -> tuple[ImageFont.FreeTypeFont, float]:
    """(font, by how many pixels its strokes are thickened)."""
    if not _fallback_only:
        for name in _FACES[weight]:
            for path in (os.path.join(_FOLDER, name), name):
                try:
                    return ImageFont.truetype(path, px, layout_engine=ImageFont.Layout.BASIC), 0.0
                except OSError:
                    pass
    return ImageFont.load_default(px), px / 45 if weight == "semibold" else 0.0


def pixels(role: str, scale: float) -> tuple[str, int]:
    """(weight, size in device pixels) of a role of tokens.TYPE."""
    size, weight = tokens.TYPE[role]
    return weight, round(size * scale)


@functools.lru_cache(4096)
def text_mask(text: str, weight: str, px: int) -> tuple[np.ndarray, float, tuple[int, int]]:
    """(coverage uint8 [h, w], advance width, (x, y) of the mask from the pen position on the base line)."""
    font, bold = _face(weight, px)
    width = font.getlength(text)
    x0, y0, x1, y1 = font.getbbox(text, anchor="ls", stroke_width=bold) if text else (0, 0, 0, 0)
    if x1 <= x0 or y1 <= y0:
        return np.zeros((0, 0), np.uint8), width, (0, 0)
    left, top = int(x0) - 1, int(y0) - 1
    image = Image.new("L", (int(x1) - left + 2, int(y1) - top + 2), 0)
    ImageDraw.Draw(image).text((-left, -top), text, fill=255, font=font, anchor="ls", stroke_width=bold)
    return np.asarray(image), width, (left, top)


@functools.lru_cache(2048)
def text_width(text: str, role: str, scale: float | None = None) -> float:
    """Width in logical pixels as drawn at this scale. Without one: a measure that is the same at every scale, for a
    layout that has room to spare, since letter widths are rounded and small text can turn out 8% wider."""
    if scale is not None:
        return _face(*pixels(role, scale))[0].getlength(text) / scale       # the same width as that of text_mask()
    size, weight = tokens.TYPE[role]
    return _face(weight, _MEASURE)[0].getlength(text) * size / _MEASURE


@functools.lru_cache(64)
def cap_height(weight: str, px: int) -> int:
    return round(-_face(weight, px)[0].getbbox("H", anchor="ls")[1])


@functools.lru_cache(512)
def has_glyph(char: str, weight: str) -> bool:
    """Whether the font can draw the character, rather than the box it shows for unknown ones."""
    font = _face(weight, 32)[0]
    return char == " " or bytes(font.getmask(char)) != bytes(font.getmask("\U0010fffe"))


def fit(text: str, weight: str, px: int, room: float) -> str:
    """The text, or as much of its beginning as fits into `room` device pixels, with "..." after it. Nothing if there
    is not even room for the dots."""
    if text_mask(text, weight, px)[1] <= room:
        return text
    length = _face(weight, px)[0].getlength
    low, high = 0, len(text)
    while low < high:
        middle = (low + high + 1) // 2
        if length(text[:middle].rstrip() + ELLIPSIS) <= room:
            low = middle
        else:
            high = middle - 1
    return text[:low].rstrip() + ELLIPSIS if low or length(ELLIPSIS) <= room else ""


def wrap(text: str, role: str, room: float, scale: float | None = None) -> list[str]:
    """Lines of at most `room` logical pixels, broken between words, and inside of one that is too long for a line, such
    as the path of a file. scale: as in text_width."""
    lines = [""]
    for word in text.split():
        while len(word) > 1 and text_width(word, role, scale) > room:
            fits = 1 + bisect.bisect_left(range(2, len(word)), True,
                                          key=lambda n, word=word: text_width(word[:n], role, scale) > room)
            lines = [*filter(None, lines), word[:fits], ""]
            word = word[fits:]
        longer = f"{lines[-1]} {word}".strip()
        if lines[-1] and text_width(longer, role, scale) > room:
            lines.append(word)
        else:
            lines[-1] = longer
    return lines
