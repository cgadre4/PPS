"""
What the user has chosen to look at: view toggles, colours and exposure (ViewState), and the part of the
world on screen (ViewWindow).
The app owns the one ViewState. Input and panel write it, the renderers read it, and the physics knows nothing of it.
"""
from dataclasses import dataclass
from typing import NamedTuple

from particle_mesh.params import AUTOMATIC_DOT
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
    exposure: float = 0.0           # stops: +1 shows the picture as if there were twice as many particles
    contrast: float = 1.0           # exponent of the curve from density to colour
    # How wide the smallest dot of a particle is at zoom 1, in screen pixels. At the lower end of its slider it follows from how
    # many there are. 0, which no slider can set: a single pixel
    dot_size: float = AUTOMATIC_DOT
    auto_exposure: bool = True      # follow the picture; otherwise the exposure and the ends of the colours stay as they are
    palette: int = 0            # index of the palette (render.palettes.Palettes)
    color_by: str = "auto"      # what the colours of the particles stand for: a key of render.color_modes.MODES, or "auto"

    @classmethod
    def from_settings(cls, settings: Settings) -> "ViewState":
        return cls(**{spec.attribute: spec.default for spec in settings.params.values() if spec.owner == "view"})
