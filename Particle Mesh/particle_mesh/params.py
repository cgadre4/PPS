"""
Everything the user can set on a slider, as one table: what it is called, its range and scale, and which attribute of
which object holds it. The settings, the engine and the cards are driven by it: a new parameter is a new row, plus the
code that uses its value.
"""
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType

from particle_mesh.number_text import format_number, parse_number

# The value of the slider for the size of a dot that leaves it to the program (render.footprint): its lower end, with the
# smallest real size right above it
AUTOMATIC_DOT = 1.29


@dataclass(frozen=True)
class ParamSpec:
    key: str                        # its name in config.json's "sliders" section
    owner: str                      # what holds the value: "engine" | "controls" | "view"
    attribute: str                  # ...in this attribute
    label: str
    low: float
    high: float
    default: float
    unit: str = ""
    scale: str = "linear"           # "linear" | "log": how the values lie along the slider
    digits: int = 3                 # significant digits of text()
    help: str = ""
    top_text: str = ""              # shown instead of the number at the top end
    low_text: str = ""              # ...and at the lower one

    def clamp(self, value: float) -> float:
        return min(max(value, self.low), self.high)

    def to_unit(self, value: float) -> float:
        """Where the value lies along the slider, 0 to 1."""
        value = self.clamp(value)
        if self.scale == "log":
            return math.log(value / self.low) / math.log(self.high / self.low)
        return (value - self.low) / (self.high - self.low)

    def from_unit(self, t: float) -> float:
        """The value at t (0 to 1) along the slider: exactly low and high at its ends."""
        if t <= 0.0:
            return self.low
        if t >= 1.0:
            return self.high
        if self.scale == "log":
            return self.clamp(self.low * (self.high / self.low) ** t)
        return self.clamp(self.low + t * (self.high - self.low))

    def text(self, value: float) -> str:
        """The value as the user reads it, with its unit: "0.64", "1.5 units", "8192 units"."""
        if self.top_text and value >= self.high:
            return self.top_text
        if self.low_text and value <= self.low:
            return self.low_text
        number = format_number(value, self.digits)
        return f"{number}{' ' * (self.unit != 'x')}{self.unit}" if self.unit else number

    def parse(self, text: str) -> float | None:
        """The number that the user has typed, which may lie outside the range. None: it is not one."""
        if self.top_text and text.strip().lower() == self.top_text.lower():
            return self.high
        if self.low_text and text.strip().lower() == self.low_text.lower():
            return self.low
        return parse_number(text, self.unit)

    @property
    def zero(self) -> float | None:
        """Where zero lies along the slider, 0 to 1. None: not between its ends."""
        return self.to_unit(0.0) if self.low < 0.0 < self.high else None

    def with_range(self, low: float, high: float, default: float) -> "ParamSpec":
        return replace(self, low=low, high=high, default=default)


def _table(*specs):
    return MappingProxyType({spec.key: spec for spec in specs})


# In the order in which they are shown
PARAMS: Mapping[str, ParamSpec] = _table(
    # ---- the force laws
    ParamSpec("gravity", "engine", "G", "Gravity", 0.01, 100.0, 0.64, scale="log",
              help="Strength of the attraction between all particles"),
    ParamSpec("stiffness", "engine", "stiffness", "Stiffness (k)", 1000.0, 100000.0, 20000.0, "per s\u00b2", "log",
              help="The spring constant. Stiff blobs wobble faster, and take harder hits before they break"),
    ParamSpec("spring_damping", "engine", "spring_damping", "Damping", 0.0, 0.5, 0.1,
              help="How fast a blob stops wobbling"),
    ParamSpec("spring_reach", "engine", "spring_reach", "Max distance", 1.1, 2.0, 1.5, "x spacing",
              help="Beyond this a spring lets go. It holds again if the two come back. The diagonals of a square lattice are "
                   "longer, and let go that much later"),
    ParamSpec("stickiness", "engine", "stickiness", "Stickiness", 0.0, 3.0, 1.5,
              help="How strongly blobs cling when they touch. 0: they bounce"),
    ParamSpec("spacing", "engine", "spacing", "Spacing", 5.0, 50.0, 12.0, "units", "log",
              help="The distance between neighbours in a blob"),
    ParamSpec("epsilon", "engine", "epsilon", "Bond strength", 1.0, 5000.0, 1000.0, scale="log",
              help="Epsilon of Lennard-Jones: how strongly neighbours hold on to each other"),
    ParamSpec("sigma", "engine", "sigma", "Atom size", 5.0, 200.0, 40.0, "units",
              help="Sigma of Lennard-Jones: the size of a particle. The mesh needs about 20 cells to resolve it"),
    ParamSpec("temperature", "engine", "temperature", "Temperature", 0.0, 2.0, 0.0, "x bond", low_text="Off",
              help="Keeps the atoms this warm. From about 0.4 on they melt, from 1 on they boil. Off: they keep their energy"),
    ParamSpec("coulomb", "engine", "coulomb", "Charge strength", 0.01, 1000.0, 0.5, scale="log",
              help="The Coulomb constant: strength of the forces between charges"),
    ParamSpec("gravity_range", "engine", "gravity_range", "Force range", 1.0, 8192.0, 8192.0, "units", "log",
              top_text="Unlimited", help="Forces fade out over this distance. Unlimited: they reach everywhere"),
    ParamSpec("softening_length", "engine", "softening_length", "Softening", 0.1, 10.0, 1.5, "units",
              help="Closer than this, forces fade out instead of growing without limit"),
    # ---- what else acts on the particles
    ParamSpec("friction", "engine", "friction", "Drag", 0.0, 5.0, 0.0, "per s", help="Slows every particle down"),
    ParamSpec("sound_speed", "engine", "sound_speed", "Sound speed", 0.05, 2.0, 0.25, "x typical speed", "log",
              help="How hard the gas pushes back when it is compressed. A little less with more than a million particles"),
    ParamSpec("polytropic_gamma", "engine", "gamma", "Gamma", 1.0, 3.0, 5.0 / 3.0,
              help="How fast the pressure rises with the density: 1.67 for a gas of single atoms, 1.4 for air"),
    ParamSpec("uniform_gravity_mag", "engine", "uniform_gravity_mag", "Strength", 0.0, 10000.0, 0.0, "units/s\u00b2",
              help="The same acceleration everywhere"),
    ParamSpec("uniform_gravity_angle", "engine", "uniform_gravity_angle", "Field angle", 0.0, 360.0, 270.0, "deg",
              help="Where the uniform field points: 0 is right, 90 is up"),
    ParamSpec("box_size", "engine", "box_size", "Box size", 500.0, 8192.0, 4096.0, "units", "log", top_text="Whole world",
              help="The walls glide in and gather what is outside. Forces reach through them"),
    ParamSpec("wall_bounce", "engine", "wall_bounce", "Bounce", 0.0, 1.0, 1.0,
              help="1: particles keep their speed. 0: they stay at the wall"),
    ParamSpec("time_scale", "controls", "time_scale", "Time scale", 0.01, 10.0, 1.0, "x", "log",
              help="How fast the simulation runs. Larger steps are less exact"),
    # ---- the brush
    ParamSpec("brush_radius", "controls", "radius", "Radius", 20.0, 1000.0, 150.0, "px", "log",
              help="On the screen, whatever the zoom"),
    ParamSpec("spawn_velocity", "controls", "spawn_vel", "Spin", -2.0, 2.0, 1.0, "x orbit",
              help="Speed of painted particles. At 1, a disk turns and holds its size. Negative: it turns the other way"),
    ParamSpec("spawn_density", "controls", "spawn_density", "Density", 0.001, 2.0, 1.0, "per px\u00b2", "log",
              help="Particles that the brush paints per screen pixel, and that a picture has where it is white"),
    ParamSpec("spawn_rate", "controls", "spawn_rate", "Spray rate", 0.5, 20.0, 2.0, "disks/s", "log",
              help="What a brush that is held down or moved adds. A click always adds one disk"),
    ParamSpec("picture_size", "controls", "picture_size", "Picture size", 10.0, 100.0, 80.0, "%",
              help="Height of a picture that is placed, compared with what the panels leave free"),
    ParamSpec("brush_angle", "controls", "brush_angle", "Angle", -90.0, 90.0, 0.0, "deg",
              help="How far the block or the line is turned"),
    ParamSpec("tool_strength", "controls", "tool_strength", "Strength", 0.1, 4.0, 1.0, "x", "log",
              help="How hard the tools that push particles around do it"),
    ParamSpec("pin_mass", "controls", "pin_mass", "Mass", 0.1, 10.0, 1.0, "%", "log",
              help="Of the next pin, compared with all particles together. It keeps what it has"),
    # ---- the picture of the particles
    ParamSpec("exposure", "view", "exposure", "Exposure", -4.0, 4.0, 0.0, "EV",
              help="Brighter or darker: at +1, half as many particles look the same"),
    ParamSpec("contrast", "view", "contrast", "Contrast", 0.4, 2.5, 1.0, scale="log",
              help="Above 1, only dense places are bright; below 1, thin ones are, too"),
    ParamSpec("dot_size", "view", "dot_size", "Dot size", AUTOMATIC_DOT, 12.0, AUTOMATIC_DOT, "px", "log", low_text="Automatic",
              help="How wide a particle is on the screen; it grows when you zoom in. Automatic: smaller with more particles"),
)
