import functools
import math
from typing import NamedTuple

import numpy as np
import torch

from particle_mesh.kernels import Push, make_backend
from particle_mesh.kernels.interface import SUMS
from particle_mesh.physics import registry, spawner
from particle_mesh.physics.editor import ParticleEditor
from particle_mesh.physics.orbits import Orbits, StrokeOrbits, turn_with
from particle_mesh.physics.outcome import Outcome
from particle_mesh.physics.particles import ParticleStore, SavedParticles, SortSchedule
from particle_mesh.physics.potentials import Crowding, PotentialsManager
from particle_mesh.physics.registry import ForceParams, Potential, Pressure
from particle_mesh.physics.scenes import START_SCENES, StartArea
from particle_mesh.physics.solver import FieldSolver, Law, Solver, make_solver
from particle_mesh.runtime.device import empty_cache, get_torch_device, random_state
from particle_mesh.settings import Settings
from particle_mesh.view_state import ViewWindow


class Snapshot(NamedTuple):
    """What an edit can change, as SimulationEngine.snapshot found it. Not the parameters."""
    particles: SavedParticles
    potential: str
    crowding: tuple
    disks: tuple                # those that still wait for their speeds: orbits.Disk
    sim_time: float
    start_scene: str

    @property
    def nbytes(self) -> int:
        """Of the device's memory."""
        return self.particles.nbytes


class SimulationEngine:
    """
    The simulation: its particles, its parameters and the solver that moves them.

    The boundary is open, and that is the only mode: particles that leave the physics mesh are deleted (nothing wraps
    around to the opposite edge), and forces come from an isolated (zero-padded) field solve with no periodic images.
    """
    # The parameters: those of params.PARAMS whose owner is the engine. They start with the settings' values
    G: float
    coulomb: float
    gravity_range: float            # screening range; force_range_off or more: no screening
    friction: float
    sound_speed: float              # of the gas, in units of the scene's typical speed (Potential.speed_scale)
    gamma: float
    spring_k: float
    epsilon: float
    sigma: float
    softening_length: float
    uniform_gravity_mag: float
    uniform_gravity_angle: float

    def __init__(self, settings: Settings, device: torch.device | None = None):
        """
        settings: a settings.Settings: the mesh, the capacities, the solver ('pm' or 'nbody'), the number of particles
        and the scene to start with, and the start value of every parameter. device: where the
        particles live and the solvers run; default: runtime.device.get_torch_device.
        """
        self.settings = settings
        self.device = device or get_torch_device()
        self.base_grid = settings.base_grid     # the mesh at multiplier 1
        self.grid = settings.grid               # the mesh in use: see set_physics_multiplier
        self._physics_multiplier = settings.physics_multiplier
        self.grid_version = 0                   # counts the changes of the mesh, for caches that depend on it
        self.scene_version = 0                  # counts how often all particles were replaced at once: another scene to see

        self.potential_type = 'gravity'     # a key of registry.POTENTIALS: see set_potential
        self.pressure_model = 'none'        # a key of registry.GAS_MODELS

        for spec in settings.params.values():
            if spec.owner == "engine":
                setattr(self, spec.attribute, spec.default)
        self.force_range_off = settings.param("gravity_range").high

        self.uniform_spawn = False

        self.kernels = make_backend(self.device, settings.kernel_backend)
        # What potentials with `crowded` (Lennard-Jones) divide their force by. Survives kernel rebuilds and, unless its
        # tiles change, mesh changes; starts again when the potential is selected, sigma changes or the scene is empty
        self.crowding = Crowding(self.device)
        self._make_mesh()
        self.particles = ParticleStore(self.capacity(), self.grid, self.device, self.kernels, sorts=self.solver.has_field)

        self.editor = ParticleEditor(self)      # adds and removes some
        self.orbits = Orbits()                  # new particles that wait for the next field to get their orbit speeds
        self._start = random_state(self.device)         # for restart()
        self.start_scene = settings.start_scene     # what restart() brings back: a key of scenes.START_SCENES
        self._make_start()

        self.sorting = SortSchedule(settings.sort_interval)
        self.step_count = 0
        self.sim_time = 0.0             # seconds simulated so far

    def _make_start(self, generator=None):
        """Fill the empty arrays with start_scene."""
        settings, n = self.settings, self.settings.start_count
        area = StartArea(self.universe_w / 2.0, self.universe_h / 2.0, settings.width, settings.height,
                         functools.partial(self._circling_speed, n) if self.potential.orbits else None, generator)
        self.orbits.disks.extend(START_SCENES[self.start_scene].fill(self.pos[:n], self.vel[:n], area))
        self.masses[:n] = self.editor.new_masses(n, generator=generator)
        self.particles.num_active = n
        if self.solver.has_field:               # in order from the start, or the first step would have to wait for a sort
            for start, end in [(disk.start, disk.end) for disk in self.orbits.disks] or [(0, n)]:
                self.particles.sort_new(start, end)

    def _circling_speed(self, count, distance):
        """Of two bodies with count / 2 particles each that circle each other at this distance."""
        potential, params = self.potential, self.force_params
        pull = float(potential.attraction(params.unit(), torch.tensor(float(distance), dtype=torch.float64)))
        return math.sqrt(max(0.0, pull * potential.strength(params, count) * count / 2 * distance / 2))

    # ------------------------------------------------------------------ the mesh

    def _make_mesh(self):
        """Make everything that depends on self.grid, except the kernel (precompute_kernel)."""
        self.pot_manager = PotentialsManager(self.grid, self.device)
        self.solver: Solver = make_solver(self.settings.solver, self.settings, self.grid, self.device, self.kernels,
                                          self.crowding)

    @property
    def field(self) -> FieldSolver:
        """The solver, for whoever reads its field. Only while solver.has_field."""
        if not self.solver.has_field:
            raise RuntimeError(f"{self.solver.label}: there is no field on a mesh")
        return self.solver

    @property
    def uniform_acceleration(self) -> tuple[float, float]:
        """What the uniform field does to every particle, whatever the potential."""
        if self.uniform_gravity_mag <= 0:
            return 0.0, 0.0
        return self.pot_manager.get_uniform_gravity_forces(self.uniform_gravity_mag, self.uniform_gravity_angle)

    @property
    def physics_multiplier(self) -> int:
        """How many times as large as configured the mesh's cells are."""
        return self._physics_multiplier

    def set_physics_multiplier(self, multiplier: int) -> Outcome:
        """
        Make the cells of the physics mesh `multiplier` times as large as configured (one of base_grid.multipliers(),
        else ValueError). The world and the particles stay as they are. It acts at once: building a kernel takes a few
        hundredths of a second, compiling the FFT kernel of the 8192^2 mesh for the first time a second or more. If the
        new mesh cannot be made, for lack of memory, the old one is restored. The outcome's `done` is the multiplier in use,
        and its reason says why it is not the one asked for.
        """
        if multiplier not in self.base_grid.multipliers():
            raise ValueError(f"physics multiplier {multiplier!r}: use one of {self.base_grid.multipliers()}")
        old = self._physics_multiplier
        if multiplier == old:
            return Outcome(multiplier, old)
        self.flush_orbits()            # while the mesh they were spawned on is still there
        problem = self._try_mesh(multiplier)
        if problem is None:
            return Outcome(multiplier, multiplier)
        # Not in an except block: the traceback would keep the tensors of the half-made solver alive meanwhile
        self._release_mesh()
        empty_cache(self.device)
        self._use_mesh(old)
        grid = self.base_grid.coarsened(multiplier)
        return Outcome(multiplier, old, f"No {grid.width} x {grid.height} mesh: {problem}")

    def _try_mesh(self, multiplier):
        """_use_mesh, but returns what went wrong, or None. Of the exception only the message is kept."""
        try:
            self._use_mesh(multiplier)
        except Exception as error:      # whatever it is, the engine must not be left without a solver
            return "not enough memory" if isinstance(error, torch.OutOfMemoryError) else f"{type(error).__name__}: {error}"

    def _release_mesh(self):
        if self.solver is not None:
            self.solver.release()
        self.solver = self.pot_manager = None
        self.kernels.release_buffers()

    def _use_mesh(self, multiplier):
        """Replace the mesh, the solver and the kernel. The old ones go first, so that the two never take up memory
        at the same time (several GB each at 8192^2)."""
        self._release_mesh()
        self._physics_multiplier = multiplier
        self.grid = self.base_grid.coarsened(multiplier)
        self.grid_version += 1
        self.particles.regrid(self.grid)
        self.sorting.forget_order()
        self._make_mesh()
        self.warm_up()
        self.precompute_kernel()

    @property
    def universe_w(self) -> int:
        """Width of the world, and of the mesh, in world units."""
        return int(self.grid.world_w)

    @property
    def universe_h(self) -> int:
        return int(self.grid.world_h)

    # ------------------------------------------------------------------ particles

    @property
    def pos(self) -> torch.Tensor:
        """(capacity, 2) world positions; only [:num_active] is in use. Swapped by sorts: do not keep it."""
        return self.particles.pos

    @property
    def vel(self) -> torch.Tensor:
        return self.particles.vel

    @property
    def masses(self) -> torch.Tensor:
        """int8 mass, which doubles as the +/-1 charge in Coulomb mode."""
        return self.particles.masses

    @property
    def num_active(self) -> int:
        """Particle slots in use. With fused kernels these include particles that left the mesh and wait, parked, for
        the next sort: see live_count and settle()."""
        return self.particles.num_active

    @num_active.setter
    def num_active(self, n: int) -> None:
        """For tests and tools that fill the arrays by hand: particles 0..n are in use from now on. Not while there are
        parked particles: dropping them reorders the arrays, so settle() has to come before the rows are written."""
        if int(self.particles.escaped) > 0:
            raise RuntimeError("some particles have left the mesh: call settle() before filling the arrays")
        self.particles.cancel_sort()
        self.particles.num_active = n

    @property
    def live_count(self) -> int:
        """Number of particles on the mesh, without waiting for the GPU: escapes show up a few steps late."""
        return self.particles.live_count

    def settle(self) -> None:
        """Drop the particles that have left the mesh now rather than at the next sort, so that num_active is exact and
        every row of pos[:num_active] is on the mesh. Waits for the GPU: for tests, tools and exact counts."""
        self.flush_orbits()        # dropping particles would invalidate their index ranges
        self.solver.settle(self.particles)

    def warm_up(self) -> None:
        """Compile every kernel that a step can launch now, instead of in the first step that needs it."""
        self.solver.warm_up(self.particles)
        # torch loads the code of an operation when it is first used: here what only crowded potentials and their brush
        # need (30 ms and more). The brush's pass over the particles belongs to it, also in N-body mode
        crowding = Crowding(self.device)
        crowding.update(torch.zeros((), device=self.device), 1.0)
        crowding.reset()
        scratch = ParticleStore(2, self.grid, self.device, self.kernels)
        lattice = spawner.Lattice(self.grid.world_w, self.grid.world_h, self.grid.world_w)
        places, free = spawner.lattice_places(lattice, np.zeros((2, 1), dtype=np.int64), scratch, self.kernels)
        scratch.append_some(places, spawner.thermal_velocities(1, 1.0, self.device), self.editor.new_masses(1), free,
                            self.solver.parks)
        pixel = ViewWindow(0.0, 0.0, 1.0, 1, 1)
        self.kernels.splat_view(scratch.pos, 1, pixel)          # N-body frames launch it, too
        for what in SUMS:
            self.kernels.splat_sums(scratch, pixel, what)
        # The first stroke of the brush, and the first charges
        for uniform in (True, False):
            spawner.disk(2, 0.0, 0.0, 1.0, uniform, self.device, soft=not uniform)
        self.editor.new_charges(1)
        turn, stroke = turn_with(scratch, lambda where: scratch.vel[where].unbind(1)), StrokeOrbits(scratch, 1.0)
        turn(slice(0, 1), (0.0, 0.0), 1.0, (1.0, 0.0), 0.0)
        stroke.add(0, 1, spawner.along((0.0, 0.0), (1.0, 1.0), 1, self.device))
        stroke.apply(turn, 1.0)

    def precompute_kernel(self) -> None:
        """Build the field kernel for the present parameters now, in one go (N-body has none). For the start, another
        potential or another mesh; steps follow a parameter that changes by themselves."""
        self.solver.rebuild(self.law)

    # ------------------------------------------------------------------ commands (called by the GUI panel)

    def set_param(self, key: str, value: float) -> float:
        """Set a parameter of params.PARAMS that belongs to the engine, clamped to its configured range. It acts on the
        next step, or, if it changes the shape of the force law, within a few. Returns what was set."""
        spec = self.settings.params.get(key)
        if spec is None or spec.owner != "engine":
            raise ValueError(f"The engine has no parameter {key!r}")
        if not math.isfinite(value):
            raise ValueError(f"{key}: must be a finite number, not {value!r}")
        value = spec.clamp(float(value))
        setattr(self, spec.attribute, value)
        return value

    @property
    def potential(self) -> Potential:
        """The selected interaction, as described by the table."""
        return registry.POTENTIALS[self.potential_type]

    def prepare_potential(self, kind: str) -> bool:
        """Call it once per frame, before set_potential() or a restore() that leads to another potential: it builds the field
        kernel, a stage per call, and returns whether that is done. Both work without it, but then they take 20 ms. For the
        active one: forget about any other."""
        return self.solver.prepare_potential(registry.POTENTIALS[kind], self.force_params)

    def set_potential(self, kind: str) -> None:
        """Switch to another interaction, a key of registry.POTENTIALS. Resets every particle's mass or charge (random
        +/-1 charges for Coulomb, 1 otherwise) and replaces the kernel immediately. The active one again: nothing."""
        if kind not in registry.POTENTIALS:
            raise ValueError(f"Unknown potential: {kind}")
        if kind == self.potential_type:
            return
        self.flush_orbits()            # those disks were painted under the old one
        self.orbits.forget()
        self.potential_type = kind
        self.crowding.reset()
        self.masses[:self.num_active] = self.editor.new_masses(self.num_active)
        self.scene_version += 1
        self.precompute_kernel()

    def set_pressure_model(self, model: str) -> None:
        """model: a key of registry.GAS_MODELS."""
        if model not in registry.GAS_MODELS:
            raise ValueError(f"Unknown pressure model: {model}")
        self.pressure_model = model

    @property
    def pressure(self) -> Pressure:
        """The gas as it is set now."""
        return Pressure(self.pressure_model, self.sound_speed, self.gamma)

    def capacity(self) -> int:
        """
        Maximum number of active particles for the current solver.
        """
        return self.solver.capacity

    @property
    def force_params(self) -> ForceParams:
        """The parameters of the force laws as they are now."""
        off = self.gravity_range >= self.force_range_off
        return ForceParams(gravity=self.G, coulomb=self.coulomb, spring_k=self.spring_k, epsilon=self.epsilon, sigma=self.sigma,
                           softening_length=self.softening_length,
                           force_range=math.inf if off else self.gravity_range)

    @property
    def law(self) -> Law:
        """The forces as they are set now."""
        return Law(self.potential, self.force_params, self.pressure)

    def flush_orbits(self) -> None:
        """Give new disks their orbit speeds right now with a separate field evaluation. Only needed when particles are
        about to be reordered or erased before the next step (the normal path reuses the step's field)."""
        if self.orbits.disks:
            self.solver.apply_orbits(self.particles, self.law, self.orbits)

    def clear(self) -> None:
        """Remove all particles, and start the time again."""
        self.orbits.forget()
        self.particles.clear()
        self.crowding.reset()
        self.scene_version += 1
        self.sim_time = 0.0
        self.solver.changed()

    def restart(self, scene: str | None = None) -> None:
        """Back to the start scene, with exactly the same particles, but the present force law and parameters. scene:
        another one, a key of scenes.START_SCENES, which is the start scene from now on."""
        if scene is not None:
            if scene not in START_SCENES:
                raise ValueError(f"no start scene {scene!r}: use one of {list(START_SCENES)}")
            self.start_scene = scene
        self.clear()
        generator = torch.Generator(self.device)
        generator.set_state(self._start)
        self._make_start(generator)
        self.sorting.restart(self.step_count)

    @property
    def snapshot_bytes(self) -> int:
        """How much of the device's memory a snapshot() takes now."""
        return self.particles.nbytes

    def snapshot(self) -> Snapshot:
        """A copy of everything that an edit can change, on the device. It does not wait for it, and changes nothing."""
        return Snapshot(self.particles.save(), self.potential_type, self.crowding.save(), tuple(self.orbits.disks),
                        self.sim_time, self.start_scene)

    def restore(self, snapshot: Snapshot) -> None:
        """Go back to a snapshot, exactly. The parameters and the mesh stay as they are."""
        self.particles.restore(snapshot.particles)
        self.orbits.forget()
        self.orbits.disks.extend(snapshot.disks)
        self.crowding.restore(snapshot.crowding)
        self.scene_version += 1
        self.sim_time, self.start_scene = snapshot.sim_time, snapshot.start_scene
        self.solver.changed()
        if snapshot.potential != self.potential_type:
            self.potential_type = snapshot.potential
            self.precompute_kernel()
        self.sorting.soon(self.step_count)

    def step(self, dt: float, window: ViewWindow | None = None) -> torch.Tensor | None:
        """
        Advance the simulation by dt. window: the part of the world on screen (view_state.ViewWindow), if the caller
        wants to draw the particles. Returns their counts per render cell, (window.width, window.height), when the
        step's own particle pass could draw them (PM with fused kernels), else None: use kernels.splat_view then.
        """
        self.sim_time += dt
        law = self.law
        self.solver.follow(law)
        if self.num_active == 0:
            self.crowding.reset()
            return None
        # Exponential friction decay: stays in (0, 1] for any friction * dt, so it never flips a velocity's sign. The uniform
        # field is folded into the kick of either solver
        push = Push(dt, math.exp(-self.friction * dt), uniform=self.uniform_acceleration)
        counts = self.solver.step(self.particles, law, push, self.orbits, window, self.step_count, self.sorting)
        self.step_count += 1
        if self.potential.crowded:
            self.crowding.poll()
        return counts

    def refresh(self, dt: float, need_field: bool = False) -> None:
        """
        Call it instead of step() in a frame while the simulation is paused. No particle moves, but what else a step does
        goes on: painted disks get their speeds, a changed force law gets its kernel (one stage per call), and with
        need_field, for the potential view and the force arrows, the field follows the particles and the parameters. dt:
        what step() would get; the gas depends on it.
        """
        law = self.law
        self.solver.follow(law)
        if self.num_active == 0:
            self.crowding.reset()
            return
        self.solver.refresh(self.particles, law, dt, self.orbits, need_field)
        if self.potential.crowded:
            self.crowding.poll()
