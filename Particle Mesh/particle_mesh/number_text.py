"""
Numbers as the user reads and types them. Standard library only: every layer uses it, and the UI kit works without the rest.
"""
import math
import re

_SUFFIXES = {"": 1.0, "k": 1e3, "M": 1e6, "G": 1e9}
_NUMBER = re.compile(r"\s*([+-]?(?:\d+[.,]?\d*|[.,]\d+)(?:[eE][+-]?\d+)?)\s*([kKMG]?)(.*)", re.DOTALL)


def format_number(value: float, digits: int = 3) -> str:
    """0.64, 12, 8.19 k, 1.5 M, 2 G: `digits` significant digits, thousands and more written short."""
    for suffix, size in (("G", 1e9), ("M", 1e6), ("k", 1e3)):
        if abs(value) >= size * (1 - .5 * 10 ** -digits):       # which is rounded up to it: 999.9 is 1 k
            return f"{float(f'{value / size:.{digits}g}'):g} {suffix}"
    return f"{value:.{digits}g}"


def parse_number(text: str, unit: str = "") -> float | None:
    """The number in "1.5k", "1,5", "+2e3" or "200 px" (with that unit), or None. A comma is a decimal point."""
    match = _NUMBER.fullmatch(text.strip().removesuffix(unit))      # first, or the k of "5 km" would be a thousand
    if match is None or match[3].strip():
        return None
    suffix = "k" if match[2] == "K" else match[2]
    number = float(match[1].replace(",", ".")) * _SUFFIXES[suffix]
    return number if math.isfinite(number) else None
