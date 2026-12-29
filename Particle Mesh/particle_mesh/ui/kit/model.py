"""
What the widgets show and change. The simulator adapts its own tables to these two protocols, Value for a number and
Action for a command; the kit never imports them. SimpleAction is for what no table has, SimpleValue for the tests.
"""
import math
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Protocol

from particle_mesh.number_text import format_number, parse_number


class Value(Protocol):
    """One adjustable number."""
    label: str
    help: str
    default: float
    zero: float | None                          # track position of zero, if the range crosses it

    def get(self) -> float: ...

    def set(self, value: float) -> None:        # clamps
        ...

    def grabbed(self) -> None:                  # a hand has taken hold of it: many set() will follow
        ...

    def released(self) -> None:                 # and let go of it, also if that was not on purpose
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

    def grabbed(self) -> None:
        pass

    def released(self) -> None:
        pass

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


def heading(title: str) -> SimpleAction:
    """In a list of menu entries: a line, and under it what the next ones have in common."""
    return SimpleAction("-", title)


DIVIDER = heading("")           # only the line
