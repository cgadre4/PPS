"""
Short messages to the user: what a command did, or why nothing happened.
"""
import time
from collections.abc import Callable
from typing import NamedTuple

# So many are kept at once. A new one drives out the oldest
MOST = 3


class Notice(NamedTuple):
    text: str
    level: str          # "info" | "warning" | "error"
    until: float        # when it disappears, on the clock of its Notices


class Notices:
    def __init__(self, clock: Callable[[], float] = time.perf_counter):
        self._clock = clock
        self._kept = []         # the newest last
        self._new = []          # the texts of those that take() has not returned yet

    def say(self, text: str, level: str = "info", seconds: float = 4.0) -> None:
        """The same text again, while it is still to be seen, only stays longer."""
        until, known = self._clock() + seconds, {notice.text: notice for notice in self.showing}
        if text in known:
            self._kept.remove(known[text])
            until = max(until, known[text].until)
        else:
            self._new.append(text)
        self._kept = [*self._kept, Notice(text, level, until)][-MOST:]

    @property
    def showing(self) -> tuple[Notice, ...]:
        """What to show now, the newest last."""
        now = self._clock()
        self._kept = [notice for notice in self._kept if notice.until > now]
        return tuple(self._kept)

    @property
    def current(self) -> Notice | None:
        """The newest one, for whoever shows only one."""
        return self.showing[-1] if self.showing else None

    def take(self) -> list[Notice]:
        """Those that have come since the last call, and are still to be seen."""
        new, self._new = self._new, []
        return [notice for notice in self.showing if notice.text in new]
