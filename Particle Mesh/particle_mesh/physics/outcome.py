"""
What came of a request to change the scene, so that whoever asked can tell the user.
"""
from typing import NamedTuple


class Outcome(NamedTuple):
    requested: int          # particles that were to be added or removed
    done: int               # how many were; -1: only the GPU knows yet
    reason: str = ""        # why not all of them, as a sentence for the user


OUTSIDE = "Outside the mesh: nothing added"


def full(count: int, capacity: int) -> str:
    """The reason when there is no room left."""
    return f"Full: {count:,} of {capacity:,}. Erase or clear to add more"
