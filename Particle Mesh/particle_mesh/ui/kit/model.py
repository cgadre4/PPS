"""
What the widgets show and change. The simulator adapts its own tables to these two protocols, Value for a number and
Action for a command; the kit never imports them. SimpleValue and SimpleAction are for the gallery and the tests.
"""
import math
import re
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

_SUFFIXES = {"": 1.0, "k": 1e3, "M": 1e6, "G": 1e9}
_NUMBER = re.compile(r"\s*([+-]?(?:\d+[.,]?\d*|[.,]\d+)(?:[eE][+-]?\d+)?)\s*([kKMG]?)(.*)", re.DOTALL)


class Value(Protocol):
    """One adjustable number."""
    label: str
    help: str
    default: float
    zero: float | None                          # track position of zero, if the range crosses it

    def get(self) -> float: ...

    def set(self, value: float) -> None:        # clamps
        ...

    def to_unit(self, value: float) -> float:   # 0..1 along the track, logarithmic scale included
        ...

    def from_unit(self, t: float) -> float: ...

    def text(self, value: float) -> str:        # "0.64", "8.2 k", unit included
        ...

    def parse(self, text: str) -> float | None:     # what the user typed; None: not a number
        ...


class Action(Protocol):
    """One command: a button, a menu row, a line of the shortcut overlay."""
    id: str
    label: str
    help: str
    icon: str | None
    shortcut: str                               # "Ctrl+Z", "" if none

    def run(self) -> None: ...

    def enabled(self) -> bool: ...

    def active(self) -> bool: ...


def parse_number(text: str, unit: str = "") -> float | None:
    """The number in "1.5k", "1,5", "+2e3" or "200 px" (with that unit), or None. A comma is a decimal point."""
    match = _NUMBER.fullmatch(text.strip().removesuffix(unit))      # first, or the k of "5 km" would be a thousand
    if match is None or match[3].strip():
        return None
    suffix = "k" if match[2] == "K" else match[2]
    number = float(match[1].replace(",", ".")) * _SUFFIXES[suffix]
    return number if math.isfinite(number) else None


def format_number(value: float, digits: int = 3) -> str:
    """0.64, 12, 8.19 k, 1.5 M: `digits` significant digits, thousands and millions written short."""
    for suffix, size in (("M", 1e6), ("k", 1e3)):
        if abs(value) >= size * (1 - .5 * 10 ** -digits):
            return f"{float(f'{value / size:.{digits}g}'):g} {suffix}"
    return f"{value:.{digits}g}"


@dataclass
class SimpleValue:
    label: str
    value: float
    low: float
    high: float
    help: str = ""
    log: bool = False
    unit: str = ""
    form: str = ""                              # format of text(), default: format_number
    default: float = field(default=math.nan)    # nan: the value at the start

    def __post_init__(self):
        if math.isnan(self.default):
            self.default = self.value

    @property
    def zero(self) -> float | None:
        return self.to_unit(0.0) if self.low < 0 < self.high else None

    def get(self) -> float:
        return self.value

    def set(self, value: float) -> None:
        self.value = min(max(value, self.low), self.high)

    def to_unit(self, value: float) -> float:
        if self.log:
            return math.log(value / self.low) / math.log(self.high / self.low)
        return (value - self.low) / (self.high - self.low)

    def from_unit(self, t: float) -> float:
        if t <= 0 or t >= 1:
            return self.low if t <= 0 else self.high
        return self.low * (self.high / self.low) ** t if self.log else self.low + (self.high - self.low) * t

    def text(self, value: float) -> str:
        number = self.form.format(value) if self.form else format_number(value)
        return f"{number} {self.unit}" if self.unit else number

    def parse(self, text: str) -> float | None:
        return parse_number(text, self.unit)


@dataclass
class SimpleAction:
    id: str
    label: str = ""
    help: str = ""
    icon: str | None = None
    shortcut: str = ""
    command: Callable[[], None] = lambda: None
    enabled_when: Callable[[], bool] = lambda: True
    active_when: Callable[[], bool] = lambda: False

    def run(self) -> None:
        self.command()

    def enabled(self) -> bool:
        return self.enabled_when()

    def active(self) -> bool:
        return self.active_when()


# In a list of menu entries: a line between two groups
DIVIDER = SimpleAction("-")
