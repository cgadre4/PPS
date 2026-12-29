"""
What a closed system keeps: its momentum, its angular momentum and its energy. measure() adds them up on the device,
Conservation compares them with what they were after the last change that somebody made on purpose. Neither waits for the
GPU.

**Which moment.** A step changes the velocities first and moves the particles with the new ones, so afterwards the velocities
belong to half a step before the positions, and the field is still that of the positions before. Mixing them would make an
error of the first order in dt. So everything is measured at the moment that the field belongs to: the positions are taken
back by v dt, and the velocities by half of the kick that this field has just given them.

**Potential energy.** Half of sum(m phi) over the particles. On the mesh phi also has the pull of a particle's own cloud on
itself, which depends on nothing but the law and the cells: _self_energy() takes it off. With the exact solver phi is a sum
over all pairs, whose law comes from the same table that the mesh's kernel is made of. Its zero is at the distance where that
table ends.

Forces that are divided by the crowding, or that a gas, friction or a uniform field add to, have no energy that stays the
same: then only what is still conserved is compared, and Conservation.text says why.
"""
import functools
import math
from collections.abc import Iterator, Sequence
from typing import NamedTuple

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.interface import ALIVE_MIN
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
# Beyond this many particles only every so many-th is looked at. Sampling the field takes torch 126 ms for 100 million (see
# orbits.Turn), so this is about 3 ms, and one part in a thousand of the kinetic energy is noise
SAMPLED_FROM = 2_000_000
# The median and the 99th percentile of the speeds come from at most so many
SPEED_SAMPLE = 200_000
FASTEST_SHARE = 0.99
# Pairs per frame, of the potential energy with the exact solver: 4 frames for 8,000 particles, 40 for 25,000
PAIRS_PER_UPDATE = 16_000_000
# What leaves takes energy and momentum with it: with more than this part gone there is no comparison any more
LEFT_LIMIT = 0.001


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


class Drift(NamedTuple):
    """How much has changed since the baseline, in percent. None: it need not stay the same, or is not known."""
    energy: float | None        # of the kinetic energy, the larger one of then and now
    momentum: float | None      # of sum(|v|), likewise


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


def _pair_energy(pos: torch.Tensor, charge: torch.Tensor, table: tuple[torch.Tensor, float],
                 total: torch.Tensor) -> Iterator[None]:
    """Adds half of the sum over all pairs of charge * charge * potential, at unit strength, to total. A generator that
    pauses after every PAIRS_PER_UPDATE of them. pos is a copy: the particles may move on meanwhile."""
    values, spacing = table
    n = len(pos)
    rows, done = max(1, min(CHUNK, PAIRS_PER_UPDATE) // max(n, 1)), 0
    for start in range(0, n, rows):
        part = pos[start:start + rows]
        at = torch.cdist(part, pos, compute_mode="donot_use_mm_for_euclid_dist").div_(spacing)
        low = at.long().clamp_(max=len(values) - 2)
        between = at.sub_(low)
        phi = torch.lerp(values[low], values[low + 1], between)
        total += 0.5 * (charge[start:start + rows] @ phi @ charge).double()
        done += len(part) * n
        if done >= PAIRS_PER_UPDATE:
            done = 0
            yield
    total -= 0.5 * values[0].double() * charge.double().square().sum()          # everybody with himself


# ---------------------------------------------------------------------- the sums

def _phi_at(solver, corners):
    """The potential at unit strength times 1 / phi_unit, interpolated like the force. A corner's weight in the difference
    west - east is doubled where that spans one cell instead of two: this takes it back."""
    weight = corners.weight_x * (corners.east - corners.west) * 0.5
    return (solver.phi_scaled[corners.j, corners.i] * weight).sum(dim=0)


def _mesh_sums(engine, dt, stride, sums):
    """Add all but the count and the speeds to sums. From pieces, because the corners of 100 million cells are large."""
    solver, damping, potential = engine.pm_solver, math.exp(-engine.friction * dt), engine.potential
    ux, uy = engine.uniform_acceleration
    params = solver.kernel_params or potential.shape(engine.force_params)
    cell, reach = engine.grid.cell_size, engine.grid.isolated_size // 2 * engine.grid.cell_size
    own = solver.strength * _self_energy(potential, params, cell, reach, solver.cic_deconvolve and potential.deconvolve)
    for start in range(0, engine.num_active, CHUNK * stride):
        part = slice(start, min(start + CHUNK * stride, engine.num_active), stride)
        pos, vel, charge = engine.pos[part], engine.vel[part], engine.masses[part].float()
        live = (pos[:, 0] >= ALIVE_MIN).float()
        pos = pos - vel * dt
        corners = solver.corners(pos)
        ax, ay = solver.sample_forces(corners)                  # without the gas, whose energy is not compared
        if potential.uses_charge:
            ax, ay = ax * charge, ay * charge
        _add(sums, pos, vel, ax + ux, ay + uy, live, engine, dt, damping)
        phi = _phi_at(solver, corners) * (0.5 * solver.phi_unit * solver.strength)
        sums[POTENTIAL] += ((phi * charge - own * charge * charge) * live).sum(dtype=torch.float64)
    sums *= stride


def _add(sums, pos, vel, ax, ay, live, engine, dt, damping):
    vx = (vel[:, 0] / damping - 0.5 * dt * ax) * live
    vy = (vel[:, 1] / damping - 0.5 * dt * ay) * live
    x, y = pos[:, 0] - engine.universe_w / 2.0, pos[:, 1] - engine.universe_h / 2.0
    squared = vx * vx + vy * vy
    for i, values in enumerate((vx, vy, x * vy - y * vx, squared.sqrt(), 0.5 * squared)):
        sums[MOMENTUM + i] += values.sum(dtype=torch.float64)


# Places in the tensor of a measurement
COUNT, MOMENTUM, ANGULAR, MOTION, KINETIC, POTENTIAL, FASTEST, TYPICAL = 0, 1, 3, 4, 5, 6, 7, 8


class _Measurement:
    """One moment of the simulation, being added up."""

    def __init__(self, engine: SimulationEngine, dt: float, stride: int):
        """All that has to see the particles as they are now happens here."""
        self.sums = torch.zeros(9, dtype=torch.float64, device=engine.device)
        self._rest: Iterator[None] = iter(())
        n = engine.num_active
        if n == 0:
            return
        some = -(-n // SPEED_SAMPLE)
        if engine.solver.has_field:
            _mesh_sums(engine, dt, stride, self.sums)
            self.sums[COUNT] = n - engine.particles.escaped[0]
            live = engine.pos[:n:some, 0] >= ALIVE_MIN
        else:
            live = engine.particles.inside(engine.pos[:n])
            self._pairs(engine, dt, live)
            self.sums[COUNT] = live.sum()
            live = live[::some]
        if engine.potential.crowded:        # what the forces are divided by, exactly: its `value` is rounded and late
            _, held, _ = engine.crowding.save()
            self.sums[POTENTIAL].masked_fill_(held > 1.0, math.nan)         # which stays, whatever is added to it
        self._speeds(engine.vel[:n:some], live)

    def _pairs(self, engine, dt, live):
        n, potential, params, inside = engine.num_active, engine.potential, engine.force_params, live.float()
        pos, mass = engine.pos[:n] - engine.vel[:n] * dt, engine.masses[:n]
        ax, ay = engine.solver.solve(pos, mass, potential, params)
        ux, uy = engine.uniform_acceleration
        _add(self.sums, pos, engine.vel[:n], ax + ux, ay + uy, inside, engine, dt, math.exp(-engine.friction * dt))
        table = engine.pot_manager.radial_potential(potential, params.unit())
        charge = mass.float() * inside * math.sqrt(potential.strength(params, n))
        self._rest = _pair_energy(pos, charge, table, self.sums[POTENTIAL])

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
        while not self.advance():
            pass
        return Readback(self.sums)


def measure(engine: SimulationEngine, dt: float, stride: int = 1) -> Readback:
    """The sums for read(), of the moment before the last step. Call it right after engine.step(dt); dt = 0 takes positions
    and velocities as they are, for particles that have not moved yet, whose field has been solved. stride: look at every
    so many-th particle only (not with the exact solver). Does not wait for the GPU."""
    return _Measurement(engine, dt, stride).result()


def read(values: Sequence[float]) -> Totals:
    """What Readback.poll() or wait() gives for a measure()."""
    potential = values[POTENTIAL]
    return Totals(round(values[COUNT]), (values[MOMENTUM], values[MOMENTUM + 1]), values[ANGULAR], values[MOTION],
                  values[KINETIC], None if math.isnan(potential) else potential, values[FASTEST], values[TYPICAL])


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
        self._arriving: Readback | None = None
        self._why: tuple[str, str] = "", ""     # why energy and momentum need not stay the same

    def edited(self) -> None:
        """The user has added or erased particles. For the engine, an erased one is like one that has left the mesh."""
        self._edited = True

    def update(self, engine: SimulationEngine, now: float) -> None:
        """Call it in every frame, after the step. now: seconds, of any clock. It measures at most twice a second, and only
        in a frame with a step: while the simulation rests, nothing changes."""
        steps, seconds = engine.step_count - self._steps, engine.sim_time - self._time
        self._steps, self._time = engine.step_count, engine.sim_time
        scene = _scene_of(engine)
        if self._edited or scene != self._scene or engine.num_active > self._slots:
            self._start_again(scene, engine)
        self._slots = engine.num_active
        self._collect()
        if steps > 0 and self._running is None and self._arriving is None and self._steps >= self._from \
                and now - self._measured >= INTERVAL and engine.num_active > 0:
            self._measured = now
            self._running = _Measurement(engine, seconds / steps, 1 if engine.num_active <= SAMPLED_FROM
                                         else math.ceil(engine.num_active / SAMPLED_FROM))
        if self._running is not None and self._running.advance():
            self._arriving, self._running = Readback(self._running.sums), None

    def _start_again(self, scene, engine):
        self._scene, self._edited, self._why = scene, False, _reasons(engine)
        self._baseline = self.latest = self._running = self._arriving = None
        self._from = self._steps + SETTLING_STEPS

    def _collect(self):
        values = self._arriving.poll() if self._arriving is not None else None
        if values is not None:
            self._arriving, self.latest = None, read(values)
            self._baseline = self._baseline or self.latest

    @property
    def left(self) -> int:
        """How many particles have left the mesh since the baseline."""
        return max(0, self._baseline.particles - self.latest.particles) if self._baseline is not None else 0

    @property
    def drift(self) -> Drift | None:
        """None: there is no baseline yet, or too many particles have left since."""
        then, now = self._baseline, self.latest
        if then is None or then is now or self.left > LEFT_LIMIT * then.particles:
            return None
        energy = momentum = None
        no_energy, no_momentum = self._why
        if not no_energy and then.potential is not None and now.potential is not None:
            energy = _percent(now.kinetic + now.potential - then.kinetic - then.potential, max(now.kinetic, then.kinetic))
        if not no_momentum:
            momentum = _percent(math.dist(now.momentum, then.momentum), max(now.motion, then.motion))
        return Drift(energy, momentum)

    @property
    def text(self) -> str:
        """The comparison as the user reads it. "": there is nothing to say yet."""
        then, drift = self._baseline, self.drift
        if then is None:
            return ""
        gone = f"{self.left:,} particle{'' if self.left == 1 else 's'} left" if self.left else ""
        if drift is None:
            return gone
        why = self._why[0] or ("the force follows the crowding" if drift.energy is None else "")
        parts = [f"Energy {drift.energy:+.2f} %" if drift.energy is not None else f"Energy is not conserved: {why}",
                 f"momentum {drift.momentum:.2f} %" if drift.momentum is not None else "", gone]
        return ", ".join(part for part in parts if part)


def _percent(change, whole):
    return 100.0 * change / whole if whole > 0.0 else 0.0


def _scene_of(engine):
    """Everything that enters the energy but the particles. Not num_active, which a sort lowers when it drops those that
    have left, nor sim_time."""
    return (engine.scene_version, engine.potential_type, engine.force_params, engine.pressure, engine.uniform_acceleration,
            engine.friction, engine.grid_version)


def _reasons(engine):
    """Why the energy and why the momentum need not stay the same: "" if they should."""
    friction = "friction" if engine.friction > 0.0 else ""
    uniform = "a uniform field" if any(engine.uniform_acceleration) else ""
    gas = "gas pressure" if engine.pressure.active and engine.solver.has_gas else ""
    return " and ".join(filter(None, (friction, gas, uniform))), friction or uniform
