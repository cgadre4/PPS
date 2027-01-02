"""
User-controlled values shared by the commands, the cards and the frame loop.
"""
from collections.abc import Callable
from dataclasses import dataclass, field

from particle_mesh.settings import Settings


@dataclass
class ResolutionRequest:
    """The cell sizes and the solver that the user has asked for. The app grants them, but only after a frame has said so, because
    that can block for a while."""
    physics: int | None = None      # the wanted multiplier; None: leave it
    render: int | None = None
    solver: Callable[[], None] | None = None        # what exchanges it: Session.set_solver, or an undo
    announced: bool = False         # a frame with the notice is being drawn, or has been

    @property
    def pending(self) -> bool:
        return self.physics is not None or self.render is not None or self.solver is not None


@dataclass
class Controls:
    radius: float           # brush radius, screen pixels
    spawn_vel: float        # spawn velocity multiplier (x circular orbit speed for gravity)
    spawn_density: float    # spawned particles per screen pixel^2
    spawn_rate: float       # disks per second that a brush sprays
    picture_size: float     # height of a placed picture, percent of what the panels leave free
    time_scale: float       # simulated time per frame, relative to 1 / FPS_TARGET s
    brush_angle: float      # of a shape that can be turned, degrees counterclockwise
    tool_strength: float    # of the tools that push particles around
    pin_mass: float         # percent of the particles of the scene
    fps_cap: float          # frames per second at most; 0: as many as possible
    tool: str = "paint"     # what the left button does in the scene: a key of ui.tools.TOOLS
    brush_charge: str = "+"  # what the brush paints under a potential that uses charges: one of registry.CHARGES
    shape: str = "disk"     # of what the brush adds: a key of physics.emitters.SHAPES
    paint: str = "spray"    # what a held brush does: "spray" goes on, "stamp" adds one stamp per click
    throw: str = "once"     # what flies off: "once" a stamp, "stream" what a nozzle pours
    whirl: str = "left"     # which way round the swirl turns: "left" or "right"
    grab: str = "hold"      # what the hand does: "hold" (physics.hand), or "drag" or "calm" of physics.force_tools.FORCE_TOOLS
    let_go: str = "on"      # how what it held goes on: "on" as it did before, "rest" from rest, "fly" with the speed of the hand
    start_turning: bool = False     # a picture gets orbit speeds about its middle, if the potential has orbits
    ui_open: bool = True    # all cards are there
    settings_open: bool = True      # the one with the settings among them
    ui_scale: float = 1.0   # how large the panels are, relative to what suits the window
    page: str = ""          # what lies over everything: a key of ui.app_ui.PAGES, or "": nothing
    scene_count: int = 0    # particles of the next scene, one of scene_table.COUNTS; 0: what suits it
    resolution: ResolutionRequest = field(default_factory=ResolutionRequest)

    @classmethod
    def from_settings(cls, settings: Settings) -> "Controls":
        return cls(**{spec.attribute: spec.default for spec in settings.params.values() if spec.owner == "controls"},
                   fps_cap=settings.fps_target if settings.fps_cap is None else settings.fps_cap, ui_scale=settings.ui_scale)
