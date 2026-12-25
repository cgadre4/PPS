"""
What the user has chosen to look at: view toggles, colour ranges and the colour theme (ViewState), and the part of the
world on screen (ViewWindow).
Pure Python (bottom layer), so the engine can hold one; the renderers and the panel read and write it.
"""
from dataclasses import dataclass
from typing import NamedTuple

from particle_mesh.settings import Settings


class ViewWindow(NamedTuple):
    """The visible part of the world, as the particle kernels splat it: render cell (gx, gy) covers the world square of
    side 1 / scale whose lower left corner is (cam_x + gx / scale, cam_y + gy / scale)."""
    cam_x: float
    cam_y: float
    scale: float        # render cells per world unit
    width: int          # in render cells
    height: int


@dataclass
class ViewState:
    show_potential: bool = False
    show_field: bool = False
    pot_min_log: float = 2.0
    pot_max_log: float = 6.0
    field_min_log: float = 0.0
    field_max_log: float = 3.0
    color_theme: int = 0

    @classmethod
    def from_settings(cls, settings: Settings) -> "ViewState":
        s = settings.slider
        return cls(
            pot_min_log=s("potential_min_log")[2], pot_max_log=s("potential_max_log")[2],
            field_min_log=s("field_min_log")[2], field_max_log=s("field_max_log")[2],
        )


# Names the engine forwards to its ViewState (engine.show_field is engine.view.show_field)
VIEW_FIELDS = tuple(ViewState.__dataclass_fields__)
