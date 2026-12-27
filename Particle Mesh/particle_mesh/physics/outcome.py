"""
What came of a request to change the simulation, so that whoever asked can tell the user.
"""
from typing import NamedTuple

from particle_mesh.runtime.device import Readback


class Outcome(NamedTuple):
    requested: int          # particles that were to be added or removed; -1: not known
    done: int               # how many were; -1: only the GPU knows
    reason: str = ""        # why not all of them, as a sentence for the user
    arriving: Readback | None = None        # `done`, a few frames later


OUTSIDE = "Outside the mesh"
NOTHING_THERE = "There are no particles"
NO_FREE_PLACE = "No free room here: particles are closer than sigma. Clear first or lower sigma"


def full(count: int, capacity: int) -> str:
    """The reason when there is no room left."""
    return f"Full: {count:,} of {capacity:,}. Erase or clear to add more"


def short(count: int) -> str:
    """A number of particles as the user reads it."""
    return f"{count / 1e6:.1f} M" if count >= 1_000_000 else f"{count:,}"
