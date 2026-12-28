"""
Short messages to the user: what a command did, or why nothing happened.
"""
import time
from collections.abc import Callable
from typing import NamedTuple


class Notice(NamedTuple):
    text: str
    level: str          # "info" | "warning" | "error"
    until: float        # when it disappears, on the clock of its Notices


class Notices:
    """The newest one counts: it replaces whatever was said before."""

    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self._newest = None

    def say(self, text: str, level: str = "info", seconds: float = 4.0) -> None:
        self._newest = Notice(text, level, self._clock() + seconds)

    @property
    def current(self) -> Notice | None:
        """What to show now, if anything."""
        if self._newest is not None and self._clock() >= self._newest.until:
            self._newest = None
        return self._newest
