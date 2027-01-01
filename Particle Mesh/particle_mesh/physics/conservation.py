"""
What a closed system keeps: its momentum, its angular momentum and its energy. measure() adds them up on the device,
Conservation compares them with what they were after the last change that somebody made on purpose, a part of the work per
frame and without a wait for the GPU.

**Which moment.** A step changes the velocities first and moves the particles with the new ones, so afterwards the velocities
belong to half a step before the positions, and the field is still that of the positions before. Mixing them would make an
error of the first order in dt. So everything is measured at the moment that the field belongs to: the positions are taken
back by v dt, and the velocities by half of the kick that this field has just given them.

**Potential energy.** Half of sum(m phi) over the particles. On the mesh phi also has the pull of a particle's own cloud on
itself, which depends on nothing but the law and the cells: _self_energy() takes it off. With the exact solver phi is a sum
over all pairs, whose law comes from the same table that the mesh's kernel is made of. Its zero is at the distance where that
table ends.

**Large scenes** are only sampled. Then the sum has the noise of the sample, which is known from how much the energies of single
particles differ: a change that is smaller says nothing, and is not shown as one.

Forces that are divided by the crowding, or that a gas, friction or a uniform field add to, have no energy that stays the
same: then only what is still conserved is compared, and Conservation.text says why. A pinned mass takes up momentum and has
half of the energy that it shares with the others, and a tool pushes from outside: with them nothing is compared.
"""
import functools
import math
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.interface import ALIVE_MIN, NO_FORCE, Push
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.kernel_build import STAGES
from particle_mesh.physics.orbits import CHUNK
from particle_mesh.physics.pm_solver import CIC_DECONV_MAX_GAIN
from particle_mesh.physics.potentials import PotentialsManager
from particle_mesh.physics.registry import ForceParams, Potential
from particle_mesh.runtime.device import Readback

# Measured at most this often, in seconds, and first so many steps after a change: a kernel is built over STAGES of them,
# and painted disks get their speeds in the step after the press
INTERVAL = 0.5
SETTLING_STEPS = STAGES + 2
# Beyond this many particles only every so many-th is looked at. A million take the kernel 0.6 ms; torch, without it, gathers
# 100 million in 126 ms, and a frame can spare as much as 250,000 take
SAMPLED_FROM = 1_000_000
SAMPLED_BY_TORCH = 250_000
# The median and the 99th percentile of the speeds come from at most so many
SPEED_SAMPLE = 200_000
FASTEST_SHARE = 0.99
# Pairs per frame, of the potential energy with the exact solver, which take the GPU 0.7 ms, and the most for one measurement,
# which lasts for 130 frames then. With more than 8,000 particles only every so many-th is held against all others
PAIRS_PER_UPDATE = 500_000
MOST_PAIRS = 64_000_000
# What leaves takes energy and momentum with it: with more than this part gone there is no comparison any more
LEFT_LIMIT = 0.001
# A sample has to show a change of so many standard errors
NOTICEABLE = 3.0
# Samples per cell of the table of the potential between two particles
PAIR_TABLE = 16


class Totals(NamedTuple):
    """At one moment. Every particle counts with a mass of 1, whatever its charge."""
    particles: int
    momentum: tuple[float, float]
    angular: float              # about the middle of the world, counterclockwise
    motion: float               # sum(|v|), what the momentum is compared with
    kinetic: float
    potential: float | None     # None: not known for this force
    fastest: float              # 99th percentile of the speeds
    typical: float              # median
    # Standard errors of the energy and the momentum, if only a sample was looked at
    energy_noise: float = 0.0
    momentum_noise: float = 0.0


class Drift(NamedTuple):
    """How much has changed since the baseline, in percent. None: it need not stay the same, or is not known. The noise: how
    much of that a sample shows by chance."""
    energy: float | None        # of the kinetic energy, the larger one of then and now
    momentum: float | None      # of sum(|v|), likewise
    energy_noise: float = 0.0
    momentum_noise: float = 0.0


# ---------------------------------------------------------------------- potential energy

@functools.lru_cache(8)
def _self_energy(potential: Potential, params: ForceParams, cell: float, reach: float, deconvolved: bool) -> float:
    """Half of sum(m phi) of one particle of unit charge in its own field on the mesh, for unit strength and averaged over
    its places within a cell. Taken from the kernel of a tiny mesh with the same cells: near the source it is the same but
    for a constant, which is where the table of the potential ends. reach: half the padded side of the real mesh."""
    side = 64                                                   # cells
    mesh = PotentialsManager(GridSpec(side, side, cell), torch.device("cpu"))
    size = mesh.isolated_size
    along_x = torch.empty((size // 2 + 1, size // 2 + 1))
    mesh.sample_rows(mesh.radial_potential(potential, params), along_x, 0, size // 2 + 1)
    kernel = torch.empty((size, size // 2 + 1))
    mesh.transform_columns(along_x, kernel, 0, size // 2 + 1)
    if deconvolved:
        mesh.deconvolve(kernel, CIC_DECONV_MAX_GAIN)
    # The mean of w_a w_b over the places in a cell is 2/3 for the same cell and 1/6 for a neighbour, along each axis
    rows, columns = (2.0 / 3.0 + torch.cos(2.0 * math.pi * f(size, dtype=torch.float64)) / 3.0
                     for f in (torch.fft.fftfreq, torch.fft.rfftfreq))
    columns[1:-1] *= 2.0                                        # rfft leaves their mirror images out
    value = float(rows @ kernel.double() @ columns) / size ** 2
    r = torch.logspace(math.log10(cell * side), math.log10(reach), 4096, dtype=torch.float64) * math.sqrt(2.0)
    return 0.5 * (value - float(torch.trapezoid(potential.attraction(params, r), r)))


def _pair_table(potential: Potential, params: ForceParams, cell: float, reach: float, device: torch.device,
                ) -> tuple[torch.Tensor, float]:
    """PotentialsManager.radial_potential at unit strength, but summed on the device: that takes the CPU 0.1 ms instead of 2. It
    rounds a little differently each time, which would not do for a kernel."""
    h, end = cell / PAIR_TABLE, reach * math.sqrt(2.0)
    d = torch.arange(math.ceil(end / h) + 2, device=device, dtype=torch.float64).mul_(h)
    a = potential.attraction(params.unit(), d)
    values = torch.cumsum((a[1:] + a[:-1]).mul_(0.5 * h), 0)
    return torch.nn.functional.pad(values, (1, 0)).sub_(values[-1]).float(), h


def _counts_for(n, stride):
    """How many particles each one of a sample stands for. Not just stride, unless that divides n."""
    return n / max(1, -(-n // stride))


def _pair_energy(pos: torch.Tensor, charge: torch.Tensor, table: tuple[torch.Tensor, float], stride: int,
                 sums: torch.Tensor) -> Iterator[None]:
    """Adds half of the sum over all pairs of charge * charge * potential, at unit strength, to the potential energy, and its
    square for each particle to the squares. Only every stride-th is held against all others, and counts for the rest. A
    generator that pauses after every PAIRS_PER_UPDATE of them. pos and charge are copies: the particles may move on."""
    values, spacing = table
    rows, each = stride * max(1, PAIRS_PER_UPDATE // max(len(pos), 1)), _counts_for(len(pos), stride)
    for start in range(0, len(pos), rows):
        part = slice(start, start + rows, stride)
        at = torch.cdist(pos[part], pos, compute_mode="donot_use_mm_for_euclid_dist").div_(spacing)
        low = at.long().clamp_(max=len(values) - 2)
        phi = torch.lerp(values[low], values[low + 1], at.sub_(low))
        # Everybody with himself is among them
        energy = (phi @ charge - values[0] * charge[part]).mul_(charge[part]).double().mul_(0.5)
        sums[POTENTIAL] += energy.sum() * each
        sums[SQUARES] += energy.square_().sum() * each
        yield


# ---------------------------------------------------------------------- the sums

def _phi_at(solver, corners):
    """The potential at unit strength times 1 / phi_unit, interpolated like the force. A corner's weight in the difference
    west - east is doubled where that spans one cell instead of two: this takes it back."""
    weight = corners.weight_x * (corners.east - corners.west) * 0.5
    return (solver.phi_scaled[corners.j, corners.i] * weight).sum(dim=0)


def _own_energy(engine):
    """_self_energy() for the field of the last step."""
    solver, potential, grid = engine.field, engine.potential, engine.grid
    return solver.strength * _self_energy(potential, solver.kernel_params or potential.shape(engine.force_params), grid.cell_size,
                                          _reach(grid), solver.cic_deconvolve and potential.deconvolve)


def _mesh_sums(engine, push, stride):
    """Everything about the motion and the energy, in the field of the last step."""
    args = push, (engine.universe_w / 2.0, engine.universe_h / 2.0), _own_energy(engine), stride
    found = engine.field.measure(engine.particles, *args)
    return (with_torch(engine, *args) if found is None else found).mul_(_counts_for(engine.num_active, stride))


def _reach(grid):
    """Half the padded side of the mesh: the table of the potential ends at sqrt(2) times that."""
    return grid.isolated_size // 2 * grid.cell_size


def with_torch(engine: SimulationEngine, push: Push, middle: tuple[float, float], own: float, stride: int) -> torch.Tensor:
    """kernels.interface.FusedKernels.measure for devices that have no such kernel, and what the tests compare it with. In pieces,
    because the corners of 100 million cells are large."""
    solver, sums = engine.field, torch.zeros(SQUARES + 1, dtype=torch.float64, device=engine.device)
    for start in range(0, engine.num_active, CHUNK * stride):
        part = slice(start, min(start + CHUNK * stride, engine.num_active), stride)
        pos, vel, charge = engine.pos[part], engine.vel[part], engine.masses[part].float()
        live = (pos[:, 0] >= ALIVE_MIN).float()
        pos = pos - vel * push.dt
        corners = solver.corners(pos)
        force = solver.sample_forces(corners)                   # without the gas, whose energy is not compared
        if push.use_charge:
            force = [a * charge for a in force]
        kinetic = _add(sums, pos, vel, force, live, push, middle)
        phi = _phi_at(solver, corners) * (0.5 * solver.phi_unit * solver.strength)
        held = (phi * charge - own * charge * charge) * live
        sums[POTENTIAL] += held.sum(dtype=torch.float64)
        sums[SQUARES] += (kinetic + held).double().square_().sum()
    return sums[MOMENTUM:]


def _add(sums, pos, vel, force, live, push, middle):
    """The motion, with half of the last kick taken back. Returns the kinetic energy of each."""
    vx, vy = ((vel[:, i] / push.damping - 0.5 * push.dt * (force[i] + push.uniform[i])) * live for i in range(2))
    squared = vx * vx + vy * vy
    for i, values in enumerate((vx, vy, (pos[:, 0] - middle[0]) * vy - (pos[:, 1] - middle[1]) * vx, squared.sqrt(),
                                squared.mul_(0.5))):
        sums[MOMENTUM + i] += values.sum(dtype=torch.float64)
    return squared


# Places in the tensor of a measurement. The squares are those of what is only known from a sample, for its noise
COUNT, MOMENTUM, ANGULAR, MOTION, KINETIC, POTENTIAL, SQUARES, FASTEST, TYPICAL = 0, 1, 3, 4, 5, 6, 7, 8, 9


class _Measurement:
    """One moment of the simulation, being added up: a part per frame, because even the calls for it take the CPU a while."""

    def __init__(self, engine: SimulationEngine, dt: float, stride: int):
        """All that has to see the particles as they are now happens here."""
        self.sums = torch.zeros(TYPICAL + 1, dtype=torch.float64, device=engine.device)
        self.stride, self._motion_too = stride, engine.solver.has_field
        n = engine.num_active
        self._rest: Iterator[None] = iter(())
        if n == 0:
            return
        push = Push(dt, math.exp(-engine.friction * dt), engine.potential.uses_charge, uniform=engine.uniform_acceleration)
        if self._motion_too:
            self.sums[MOMENTUM:SQUARES + 1] = _mesh_sums(engine, push, stride)
            self._rest = self._after_the_mesh(engine, n - engine.particles.escaped[0])
        else:
            pos, vel = engine.pos[:n] - engine.vel[:n] * dt, engine.vel[:n].clone()
            self._rest = self._pairs(engine, push, engine.particles.inside(engine.pos[:n]), pos, vel, engine.masses[:n].clone())
        if engine.potential.crowded:        # what the forces are divided by, exactly: its `value` is rounded and late
            _, held, _ = engine.crowding.save()
            self.sums[POTENTIAL].masked_fill_(held > 1.0, math.nan)         # which stays, whatever is added to it

    def _after_the_mesh(self, engine, count):
        self.sums[COUNT] = count
        yield
        n = engine.num_active
        if n == 0:                          # the scene has been cleared since
            return
        some = slice(0, n, -(-n // SPEED_SAMPLE))
        self._speeds(engine.vel[some], engine.pos[some, 0] >= ALIVE_MIN)

    def _pairs(self, engine, push, live, pos, vel, mass):
        potential, params, grid = engine.potential, engine.force_params, engine.grid
        yield
        self.sums[COUNT] = live.sum()
        self._speeds(vel, live)
        yield
        force = engine.solver.solve(pos, mass, potential, params)
        _add(self.sums, pos, vel, force, live.float(), push, (engine.universe_w / 2.0, engine.universe_h / 2.0))
        yield
        table = _pair_table(potential, params, grid.cell_size, _reach(grid), engine.device)
        charge = mass.float() * live * math.sqrt(potential.strength(params, len(pos)))
        yield
        yield from _pair_energy(pos, charge, table, self.stride, self.sums)

    def _speeds(self, vel, live):
        """The percentiles of the speeds, as they are: half a step does not matter to them."""
        speed = torch.where(live, vel.norm(dim=1), torch.inf).sort().values
        last = (torch.isfinite(speed).sum() - 1).clamp(min=0)
        places = torch.stack(((last * FASTEST_SHARE).long(), last // 2))
        found = speed.gather(0, places)
        self.sums[FASTEST:TYPICAL + 1] = torch.where(torch.isfinite(found), found, 0.0)

    def advance(self) -> bool:
        """Go on with what takes too long for one frame. Returns whether everything is added up."""
        return next(self._rest, self) is self

    def result(self) -> Readback:
        """All that is left at once."""
        while not self.advance():
            pass
        return Readback(self.sums)

    def read(self, values: Sequence[float]) -> Totals:
        """The Totals, from what the Readback of the sums gives."""
        count, potential, kinetic = values[COUNT], values[POTENTIAL], values[KINETIC]
        total = potential + kinetic if self._motion_too else potential
        # Of a sample of one in stride: the square of the standard error of the sum
        spread = max(values[SQUARES] - total * total / max(count, 1.0), 0.0) * (self.stride - 1.0)
        unknown = math.isnan(potential)
        return Totals(round(count), (values[MOMENTUM], values[MOMENTUM + 1]), values[ANGULAR], values[MOTION], kinetic,
                      None if unknown else potential, values[FASTEST], values[TYPICAL], 0.0 if unknown else math.sqrt(spread),
                      math.sqrt(2.0 * kinetic * (self.stride - 1.0)) if self._motion_too else 0.0)


def stride_for(engine: SimulationEngine) -> int:
    """Every so many-th particle is enough, so that no frame takes noticeably longer."""
    n = engine.num_active
    if not engine.solver.has_field:
        return max(1, math.ceil(n * n / MOST_PAIRS))
    return max(1, math.ceil(n / (SAMPLED_FROM if engine.kernels.fused else SAMPLED_BY_TORCH)))


def measure(engine: SimulationEngine, dt: float, stride: int = 1) -> Totals:
    """The sums of the moment before the last step, all at once. It waits for the GPU: for tests and tools. Call it right after
    engine.step(dt); dt = 0 takes positions and velocities as they are, for particles that have not moved yet, whose field has
    been solved. stride: look at every so many-th particle only; with the exact solver only for the potential energy."""
    measurement = _Measurement(engine, dt, stride)
    return measurement.read(measurement.result().wait())


def warm_up(engine: SimulationEngine) -> Iterator[str]:
    """Use everything that a measurement uses, a part per item: torch loads the code of an operation when it is first needed."""
    if engine.num_active > 0 and (not engine.solver.has_field or engine.field.phi_scaled is not None):
        measurement, parts = _Measurement(engine, 0.0, max(stride_for(engine), engine.num_active)), 0
        yield "energy and momentum"
        while not measurement.advance():
            parts += 1
            yield f"energy and momentum, part {parts}"


# ---------------------------------------------------------------------- the comparison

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
        self._running: _Measurement | None = None
        self._arriving: tuple[Readback, _Measurement] | None = None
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
            if not self._prepared and engine.solver.has_field:
                _own_energy(engine)             # it is kept, and the next frame measures
                self._prepared = True
                return
            self._measured = now
            self._running = _Measurement(engine, seconds, stride_for(engine))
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
            engine.friction, engine.grid_version, engine.pins.items, engine.tool_force is NO_FORCE)


def _pushed_by(engine):
    """Why nothing is to be compared: "" if it is."""
    return "pins change it" if engine.pins else "a tool changes it" if engine.tool_force is not NO_FORCE else ""


def _reasons(engine):
    """Why the energy and why the momentum need not stay the same: "" if they should."""
    friction = ["friction"] * (engine.friction > 0.0)
    uniform = ["uniform field"] * any(engine.uniform_acceleration)
    gas = ["gas"] * (engine.pressure.active and engine.solver.has_gas)

    def sentence(those):
        return f"{' and '.join(those)} change{'s' * (len(those) == 1)} it" if those else ""
    return sentence(friction + gas + uniform), sentence(friction + uniform)
