"""
The windows of the system that ask the user for a file. Whoever needs one is handed a Dialogs. Without being told otherwise it
is NO_DIALOGS, so that no test, tool or script can open a window on the desktop: only app.main() hands over the real ones
(ui.win32.DIALOGS).
"""
from collections.abc import Callable, Sequence
from typing import NamedTuple


class Dialogs(NamedTuple):
    # (owner, title, kind, patterns) -> the path of a file that is there, or None: the user has closed it. owner: the handle
    # of the window that takes no input meanwhile. kind, patterns: "Pictures", ("*.png", "*.jpg"). It may take as long as the
    # user does, so call it in a thread. OSError: there is no such window
    open: Callable[[int | None, str, str, Sequence[str]], str | None]


NO_DIALOGS = Dialogs(open=lambda owner, title, kind, patterns: None)        # as if the user had closed them
