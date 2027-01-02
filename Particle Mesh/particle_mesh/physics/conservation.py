"""
What a closed system keeps: its momentum, its angular momentum and its energy. measurement adds them up, and Conservation
compares them with what they were after the last change that somebody made on purpose, a part of the work per frame and
without a wait for the GPU.

Forces that are divided by the crowding, or that a gas, friction, a temperature or a uniform field add to, have no energy that
stays the same: then only what is still conserved is compared, and Conservation.text says why. Nor is that of springs measured. A
pinned mass takes up momentum and has half of the energy that it shares with the others, and a tool pushes from outside: with
them nothing is compared. Walls take up momentum, and energy, too, if they do not throw everything back as fast as it came.
"""
import math
from typing import NamedTuple

from particle_mesh.kernels.interface import NO_FORCE
from particle_mesh.physics import thermostat
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.kernel_build import STAGES
from particle_mesh.physics.measurement import Measurement, Totals, own_energy, stride_for
from particle_mesh.runtime.device import Readback

# Measured at most this often, in seconds, and first so many steps after a change: a kernel is built over STAGES of them,
# and painted disks get their speeds in the step after the press
INTERVAL = 0.5
SETTLING_STEPS = STAGES + 2
# What leaves takes energy and momentum with it: with more than this part gone there is no comparison any more
LEFT_LIMIT = 0.001
# A sample has to show a change of so many standard errors
NOTICEABLE = 3.0


class Drift(NamedTuple):
    """How much has changed since the baseline, in percent. None: it need not stay the same, or is not known. The noise: how
    much of that a sample shows by chance."""
    energy: float | None        # of the kinetic energy, the larger one of then and now
    momentum: float | None      # of sum(|v|), likewise
    energy_noise: float = 0.0
    momentum_noise: float = 0.0


class Conservation:
    """
    Compares with a baseline: the first measurement after the last change that was made on purpose. Particles that leave the
    mesh do not start it again.
    """

    def __init__(self):
        self.latest: Totals | None = None       # the last measurement
        self._baseline: Totals | None = None
        self._scene = None                      # what a change of starts the baseline again: _scene_of
        self._edited = False
        self._slots = 0                         # engine.num_active in the last frame
        self._steps, self._time = 0, 0.0        # engine.step_count and sim_time in the last frame
        self._from = 0                          # the first step to measure after
        self._measured = -math.inf              # when that was done last
        self._running: Measurement | None = None
        self._arriving: tuple[Readback, Measurement] | None = None
        self._prepared = False                  # what it needs besides the sums, and what takes 1 ms to compute
        self._why: tuple[str, str] = "", ""     # what changes energy and momentum, as a sentence: "" if nothing should
        self._not_while = ""                    # the same for what makes any comparison useless

    def edited(self) -> None:
        """The user has done something to the particles. For the engine, an erased one is like one that has left the mesh."""
        self._edited = True

    def update(self, engine: SimulationEngine, now: float) -> None:
        """Call it in every frame in which somebody looks, after the step. now: seconds, of any clock. It measures at most twice a
        second, and only in a frame with a step of its own: while the simulation rests, nothing changes."""
        steps, seconds = engine.step_count - self._steps, engine.sim_time - self._time
        self._steps, self._time = engine.step_count, engine.sim_time
        scene = _scene_of(engine)
        if self._edited or scene != self._scene or engine.num_active > self._slots:
            self._start_again(scene, engine)
        self._slots = engine.num_active
        self._collect()
        if steps == 1 and self._running is None and self._arriving is None and self._steps >= self._from \
                and now - self._measured >= INTERVAL and engine.num_active > 0:
            if not self._prepared and engine.shows_field:
                own_energy(engine)             # it is kept, and the next frame measures
                self._prepared = True
                return
            self._measured = now
            self._running = Measurement(engine, seconds, stride_for(engine))
        if self._running is not None and self._running.advance():
            self._arriving, self._running = (Readback(self._running.sums), self._running), None

    def _start_again(self, scene, engine):
        self._scene, self._edited, self._why, self._not_while = scene, False, _reasons(engine), _pushed_by(engine)
        self._baseline = self.latest = self._running = self._arriving = None
        self._from, self._prepared = self._steps + SETTLING_STEPS, False

    def _collect(self):
        values = self._arriving[0].poll() if self._arriving is not None else None
        if values is not None:
            self.latest, self._arriving = self._arriving[1].read(values), None
            self._baseline = self._baseline or self.latest

    @property
    def left(self) -> int:
        """How many particles have left the mesh since the baseline."""
        return max(0, self._baseline.particles - self.latest.particles) if self._baseline is not None else 0

    @property
    def drift(self) -> Drift | None:
        """None: nothing can be compared, there is no baseline yet, or too many particles have left since."""
        then, now = self._baseline, self.latest
        if self._not_while or then is None or then is now or self.left > LEFT_LIMIT * then.particles:
            return None
        energy = momentum = None
        most, fastest = max(now.kinetic, then.kinetic), max(now.motion, then.motion)
        no_energy, no_momentum = self._why
        if not no_energy and then.potential is not None and now.potential is not None:
            energy = _percent(now.kinetic + now.potential - then.kinetic - then.potential, most)
        if not no_momentum:
            momentum = _percent(math.dist(now.momentum, then.momentum), fastest)
        return Drift(energy, momentum, _percent(math.hypot(now.energy_noise, then.energy_noise), most),
                     _percent(math.hypot(now.momentum_noise, then.momentum_noise), fastest))

    @property
    def energy_text(self) -> str:
        """How much the energy has changed since the baseline, or why there is no number, as the user reads it."""
        drift, why = self.drift, self._why[0]
        if drift is None:
            return self._no_number
        return why or ("crowding changes it" if drift.energy is None else _shown(drift.energy, drift.energy_noise, "+"))

    @property
    def momentum_text(self) -> str:
        """The same for the momentum."""
        drift, why = self.drift, self._why[1]
        return self._no_number if drift is None else why or _shown(drift.momentum, drift.momentum_noise)

    @property
    def _no_number(self):
        then = self._baseline
        return self._not_while or ("too many have left" if then is not None and self.left > LEFT_LIMIT * then.particles
                                   else "not known yet")


def _shown(percent, noise, sign=""):
    """A change as text. Of a sample: about, and none if it could be chance."""
    if noise == 0.0:
        return f"{round(percent, 2) + 0.0:{sign}.2f} %"      # + 0.0: not -0.00
    return f"about {percent:{sign}.1f} %" if abs(percent) > NOTICEABLE * noise and abs(percent) >= 0.05 else "about 0 %"


def _percent(change, whole):
    return 100.0 * change / whole if whole > 0.0 else 0.0


def _scene_of(engine):
    """Everything that enters the energy but the particles. Not num_active, which a sort lowers when it drops those that
    have left, nor sim_time."""
    return (engine.scene_version, engine.potential_type, engine.force_params, engine.pressure, engine.uniform_acceleration,
            engine.friction, engine.temperature, engine.grid_version, engine.pins.items, engine.tool_force is NO_FORCE,
            engine.hand.holds(engine), engine.box.side, engine.wall_bounce)


def _pushed_by(engine):
    """Why nothing is to be compared: "" if it is."""
    at_work = engine.tool_force is not NO_FORCE or engine.hand.holds(engine)
    return "pins change it" if engine.pins else "a tool changes it" if at_work else ""


def _reasons(engine):
    """Why the energy and why the momentum need not stay the same: "" if they should."""
    friction = ["friction"] * (engine.friction > 0.0) + ["temperature"] * thermostat.acts(engine)
    uniform = ["uniform field"] * any(engine.uniform_acceleration)
    gas = ["gas"] * (engine.pressure.active and engine.has_gas)

    walls = ["walls"] * (engine.box.side > 0.0)

    def sentence(those):
        alone = len(those) == 1 and those != ["walls"]
        return f"{' and '.join(those)} change{'s' * alone} it" if those else ""
    energy = sentence(friction + gas + uniform + walls * (engine.wall_bounce < 1.0))
    return "not measured with springs" if engine.potential.near else energy, sentence(friction + uniform + walls)
