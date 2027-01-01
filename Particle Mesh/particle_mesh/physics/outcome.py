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


OUTSIDE = "Outside the world"
OUTSIDE_THE_BOX = "Outside the box"
NOTHING_THERE = "There are no particles"
NO_FREE_PLACE = "No free room here: particles are closer than one atom size. Clear first, or lower the atom size"
NO_FREE_PLACE_FOR_A_BLOB = "No free room here: there are particles already. Lay the blob beside them, or clear first"


def outside(box: tuple[float, float, float, float] | None) -> str:
    """The reason where nothing may be added. box: ParticleStore.box."""
    return OUTSIDE_THE_BOX if box else OUTSIDE


def full(count: int, capacity: int) -> str:
    """The reason when there is no room left."""
    return f"Full: {count:,} of {capacity:,}. Erase or clear to add more"
