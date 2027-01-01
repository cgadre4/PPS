"""
What the keys of config.json may hold: how a value is checked and what it becomes. Which keys there are: settings.Settings.
"""
import json
from collections.abc import Callable
from dataclasses import field
from typing import Any, NamedTuple

from particle_mesh.number_text import is_number
from particle_mesh.params import PARAMS


class Option(NamedTuple):
    """Where in config.json a Settings field comes from, and what it may be."""
    section: str
    key: str
    kind: type              # bool, int or float: that of the default. Not looked at if there are choices
    choices: tuple | None = None
    low: float | None = None        # inclusive, like high
    high: float | None = None
    cast: Callable | None = None    # applied to the value first
    optional: bool = False          # null is a value, too
    words: tuple[str, ...] = ()     # values beside the numbers

    def parse(self, value: object) -> object:
        """The value as the field stores it, or a ValueError whose message continues "<key>: "."""
        if value is None and self.optional:
            return None
        if self.cast is not None:
            value = self.cast(value)
        if value in self.words:
            return value
        if self.choices is not None:
            if any(type(value) is type(c) and value == c for c in self.choices):    # 1 == True, but 1 is no choice
                return value
            raise ValueError(f"must be one of {', '.join(map(json.dumps, self.choices))}, not {json.dumps(value)}")
        if self.kind is bool:
            if isinstance(value, bool):
                return value
            raise ValueError(f"must be true or false, not {json.dumps(value)}")
        if not is_number(value):
            others = [*map(json.dumps, self.words), *["null"] * self.optional]
            raise ValueError(f"must be {' or '.join(['a number', *others])}, not {json.dumps(value)}")
        if self.kind is int and value != int(value):
            raise ValueError(f"must be a whole number, not {json.dumps(value)}")
        if self.low is not None and value < self.low:
            raise ValueError(f"must be at least {self.low}, not {json.dumps(value)}")
        if self.high is not None and value > self.high:
            raise ValueError(f"must be at most {self.high}, not {json.dumps(value)}")
        return self.kind(value)


def option(default: object, section: str, key: str, *, choices: tuple | None = None, low: float | None = None,
           high: float | None = None, cast: Callable | None = None, optional: type | None = None,
           words: tuple[str, ...] = ()) -> Any:
    """A Settings field that config.json's section.key sets. optional: the type of a value whose default is None. words:
    what it can be instead of a number."""
    kind = optional or (float if isinstance(default, str) and words else type(default))
    return field(default=default, metadata={"option": Option(section, key, kind, choices, low, high, cast,
                                                             optional is not None, words)})


def lower(value: object) -> object:
    return value.lower() if isinstance(value, str) else value


def whole(value: object) -> object:
    """2.0 -> 2: choices are compared by type as well."""
    return int(value) if isinstance(value, float) and value.is_integer() else value


# Shipped (min, max, default) for every slider, used when config.json lacks one
SLIDER_DEFAULTS = {spec.key: (spec.low, spec.high, spec.default) for spec in PARAMS.values()}
# Those with a logarithmic scale, and lengths that something is divided by
_POSITIVE_SLIDERS = {spec.key for spec in PARAMS.values() if spec.scale == "log"} | {"softening_length", "sigma"}
# A spring has to reach further than it is long: something is divided by the difference
SHORTEST_REACH = 1.05


# What the few particles of N-body start with instead: with the forces of a million they would hardly move
NBODY_DEFAULTS = {"gravity": 64.0, "coulomb": 50.0}


def parse_start_value(value: object) -> float:
    if not is_number(value):
        raise ValueError(f"must be a number, not {json.dumps(value)}")
    return value


def parse_slider(name: str, value: object) -> tuple[float, float, float]:
    """(min, max, default), or a ValueError like Option.parse."""
    if not (isinstance(value, (list, tuple)) and len(value) == 3 and all(map(is_number, value))):
        raise ValueError(f"must be [min, max, default], three numbers, not {json.dumps(value)}")
    low, high, default = value
    if not low < high:
        raise ValueError(f"min must be below max, not {json.dumps(value)}")
    if not low <= default <= high:
        raise ValueError(f"the default must lie between min and max, not {json.dumps(value)}")
    if name in _POSITIVE_SLIDERS and low <= 0:
        raise ValueError(f"min must be above 0, not {json.dumps(value)}")
    if name == "spring_reach" and low < SHORTEST_REACH:
        raise ValueError(f"min must be at least {SHORTEST_REACH}, not {json.dumps(value)}")
    return tuple(value)
