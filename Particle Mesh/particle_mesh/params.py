"""
Everything the user can set on a slider, as one table: what it is called, its range and scale, and which attribute of
which object holds it. The settings, the engine and the panel are driven by it: a new parameter is a new row, plus the
code that uses its value. Standard library only.
"""
import math
from collections.abc import Mapping
from dataclasses import dataclass, replace
from types import MappingProxyType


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
    shapes_kernel: bool = False     # changing it needs another field kernel
    top_text: str = ""              # shown instead of the number at the top end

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
        """The value as the user reads it, with its unit: "0.64", "1.5 units", "8.19 k units"."""
        if self.top_text and value >= self.high:
            return self.top_text
        value = float(f"{value:.{self.digits}g}")       # rounded first: 999.9 is 1 k, not 1e+03
        factor, prefix = next(((f, p) for f, p in ((1e6, "M"), (1e3, "k")) if abs(value) >= f), (1.0, ""))
        return " ".join(part for part in (f"{value / factor:.{self.digits}g}", prefix, self.unit) if part)

    def with_range(self, low: float, high: float, default: float) -> "ParamSpec":
        return replace(self, low=low, high=high, default=default)


def _table(*specs):
    return MappingProxyType({spec.key: spec for spec in specs})


# In the order in which they are shown
PARAMS: Mapping[str, ParamSpec] = _table(
    # ---- the force laws
    ParamSpec("gravity", "engine", "G", "Gravity", 0.01, 100.0, 0.64, scale="log",
              help="Strength of the attraction between all particles"),
    ParamSpec("spring_k", "engine", "spring_k", "Spring constant", 0.001, 10.0, 0.1, scale="log",
              help="Strength of the springs between all pairs of particles"),
    ParamSpec("epsilon", "engine", "epsilon", "Epsilon", 1.0, 5000.0, 1000.0, scale="log",
              help="Lennard-Jones: how strongly neighbours hold on to each other"),
    ParamSpec("sigma", "engine", "sigma", "Sigma", 5.0, 200.0, 40.0, "units", shapes_kernel=True,
              help="Lennard-Jones: the size of a particle. The mesh needs about 20 cells to resolve it"),
    ParamSpec("coulomb", "engine", "coulomb", "Coulomb constant", 0.01, 1000.0, 5.0, scale="log",
              help="Strength of the forces between charges"),
    ParamSpec("gravity_range", "engine", "gravity_range", "Force range", 1.0, 8192.0, 8192.0, "units", "log",
              shapes_kernel=True, top_text="off", help="Forces fade out over this distance. Off: they reach everywhere"),
    ParamSpec("softening_length", "engine", "softening_length", "Softening", 0.1, 10.0, 1.5, "units", shapes_kernel=True,
              help="Closer than this, forces fade out instead of growing without limit"),
    # ---- what else acts on the particles
    ParamSpec("friction", "engine", "friction", "Drag", 0.0, 5.0, 0.0, "1/s", help="Slows every particle down"),
    ParamSpec("sound_speed", "engine", "sound_speed", "Sound speed", 0.05, 2.0, 0.5, "x typical speed", "log",
              help="How hard the gas pushes back when it is compressed"),
    ParamSpec("polytropic_gamma", "engine", "gamma", "Gamma", 1.0, 3.0, 5.0 / 3.0,
              help="How fast the pressure rises with the density: 1.67 for a gas of single atoms, 1.4 for air"),
    ParamSpec("uniform_gravity_mag", "engine", "uniform_gravity_mag", "Uniform field", 0.0, 10000.0, 0.0, "units/s^2",
              help="The same acceleration everywhere"),
    ParamSpec("uniform_gravity_angle", "engine", "uniform_gravity_angle", "Field angle", 0.0, 360.0, 270.0, "deg",
              help="Where the uniform field points: 0 is right, 90 is up"),
    ParamSpec("time_scale", "controls", "time_scale", "Time scale", 0.01, 10.0, 1.0, "x", "log",
              help="How fast the simulation runs. Larger steps are less exact"),
    # ---- the brush
    ParamSpec("brush_radius", "controls", "radius", "Brush radius", 20.0, 1000.0, 150.0, "px", "log",
              help="On the screen, whatever the zoom"),
    ParamSpec("spawn_velocity", "controls", "spawn_vel", "Spawn velocity", -2.0, 2.0, 1.0, "x orbit",
              help="At 1, a painted disk turns and holds its size. Negative: it turns the other way"),
    ParamSpec("spawn_density", "controls", "spawn_density", "Density", 0.001, 2.0, 1.0, "per px^2", "log",
              help="Particles that the brush paints per screen pixel"),
    ParamSpec("spawn_rate", "controls", "spawn_rate", "Spray rate", 0.5, 20.0, 2.0, "disks/s", "log",
              help="What a brush that is held down or moved adds. A click always adds one disk"),
    # ---- the picture of the particles
    ParamSpec("exposure", "view", "exposure", "Exposure", -4.0, 4.0, 0.0, "EV",
              help="Brighter or darker: at +1, half as many particles look the same"),
    ParamSpec("contrast", "view", "contrast", "Contrast", 0.4, 2.5, 1.0, scale="log",
              help="Above 1, only dense places are bright; below 1, thin ones are, too"),
    # ---- the colour ranges of the potential view and of the force arrows
    ParamSpec("potential_min_log", "view", "pot_min_log", "Potential min (log)", -2.0, 10.0, 2.0),
    ParamSpec("potential_max_log", "view", "pot_max_log", "Potential max (log)", -2.0, 15.0, 6.0),
    ParamSpec("field_min_log", "view", "field_min_log", "Field min (log)", -2.0, 10.0, 0.0),
    ParamSpec("field_max_log", "view", "field_max_log", "Field max (log)", -2.0, 10.0, 3.0),
)
