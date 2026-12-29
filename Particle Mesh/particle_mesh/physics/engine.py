import functools
import math
from typing import NamedTuple

import numpy as np
import torch

from particle_mesh.kernels import Push, make_backend
from particle_mesh.kernels.convolution import make_convolution
from particle_mesh.kernels.interface import SUMS
from particle_mesh.physics import registry, spawner
from particle_mesh.physics.nbody_solver import DirectNBodySolver
from particle_mesh.physics.orbits import CHUNK, Disk, Orbits, StrokeOrbits, turn_with
from particle_mesh.physics.outcome import NOTHING_THERE, OUTSIDE, Outcome, full
from particle_mesh.physics.particles import ParticleStore, SavedParticles
from particle_mesh.physics.pm_solver import ParticleMeshSolver, Pressure
from particle_mesh.physics.potentials import Crowding, PotentialsManager
from particle_mesh.physics.registry import ForceParams, Potential
from particle_mesh.physics.scenes import START_SCENES, StartArea
from particle_mesh.runtime.device import Readback, empty_cache, get_torch_device, host_buffer, random_state, record_event
from particle_mesh.settings import Settings
from particle_mesh.view_state import ViewWindow

# Steps between clean-ups of particles that left the mesh, when no sort does it (SORT_INTERVAL 0)
PARKED_CLEANUP_INTERVAL = 50
# add_points() takes so many at once: 8 MB, which the CPU copies in less than a millisecond
PIECE = 1_000_000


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

        # Solver & Mode Settings
        self.solver_type = settings.solver
        self.potential_type = 'gravity'     # a key of registry.POTENTIALS: see set_potential
        self.pressure_model = 'none'        # a key of registry.GAS_MODELS

        for spec in settings.params.values():
            if spec.owner == "engine":
                setattr(self, spec.attribute, spec.default)
        self.force_range_off = settings.param("gravity_range").high

        self.uniform_spawn = False
        self._points = self._points_sent = None     # for add_points: pinned memory, and the event of the copy out of it

        # Particle State Tensors. Direct N-body is O(N^2) work per step: with the fused Taichi kernel ~25k is interactive
        # on the Arc B390 (10k ~5 ms, 20k ~8-10 ms, 40k ~30 ms); the tiled torch fallback is ~30-100x slower.
        self.kernels = make_backend(self.device, settings.kernel_backend)
        self.particles = ParticleStore(self.capacity(), self.grid, self.device, self.kernels,
                                       sorts=self.solver_type == 'pm')

        self.orbits = Orbits()                  # new particles that wait for the next field to get their orbit speeds
        self._start = random_state(self.device)         # for restart()
        self.start_scene = settings.start_scene     # what restart() brings back: a key of scenes.START_SCENES
        self._make_start()

        # Re-sort particles by grid tile every N steps so CIC scatter/gather hit memory coherently (0 = off)
        self.sort_interval = settings.sort_interval
        self._last_sort = 0             # step_count when the last sort began; -inf: these particles never were, on this mesh
        self.step_count = 0
        self.sim_time = 0.0             # seconds simulated so far
        # Opt-in multi-rate PM: rebuild the field (deposit + FFT) every FIELD_INTERVAL steps; 1 = every step
        self.field_interval = settings.field_interval
        self._field_dirty = True       # particles added/removed or kernel changed since the last field solve

        # What potentials with `crowded` (Lennard-Jones) divide their force by. Survives kernel rebuilds and, unless its
        # tiles change, mesh changes; starts again when the potential is selected, sigma changes or the scene is empty
        self.crowding = Crowding(self.device)
        # Direct N-body: fused Taichi kernel by default, tiled torch path if NBODY_KERNEL is "torch"
        self.nbody_solver = DirectNBodySolver(
            self.device, self.crowding, use_taichi=settings.nbody_kernel != "torch")
        self._make_mesh()

    def _make_start(self, generator=None):
        """Fill the empty arrays with start_scene."""
        settings = self.settings
        n = settings.initial_particles
        if self.solver_type == 'nbody':
            n = min(settings.nbody_initial_particles, self.capacity())
        area = StartArea(self.universe_w / 2.0, self.universe_h / 2.0, settings.width, settings.height,
                         functools.partial(self._circling_speed, n) if self.potential.orbits else None, generator)
        self.orbits.disks.extend(START_SCENES[self.start_scene].fill(self.pos[:n], self.vel[:n], area))
        self.masses[:n] = self._new_masses(n, generator=generator)
        self.particles.num_active = n
        if self.solver_type == 'pm':            # in order from the start, or the first step would have to wait for a sort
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
        # None in N-body mode, where its grids (2 GB at 8192^2) would only take up memory
        self.pm_solver = self._make_pm_solver() if self.solver_type == 'pm' else None

    def _make_pm_solver(self):
        # KERNEL_BACKEND "torch" asks for a run without Taichi kernels, so it also decides an "auto" FFT_KERNEL
        fft_kernel = self.settings.fft_kernel
        if fft_kernel == "auto" and self.kernels.name == "torch":
            fft_kernel = "torch"
        return ParticleMeshSolver(
            self.grid, self.device, self.pot_manager, self.kernels, self.crowding,
            cic_deconvolve=self.settings.cic_deconvolve,
            convolution=make_convolution(self.grid, self.device, fft_kernel))

    @property
    def solver(self) -> ParticleMeshSolver | DirectNBodySolver:
        """The one in use. Ask it what there is to see and to set (has_field, has_gas), not solver_type."""
        return self.nbody_solver if self.pm_solver is None else self.pm_solver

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
        self._flush_pending_orbits()            # while the mesh they were spawned on is still there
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
        self.pm_solver = self.pot_manager = None
        self.kernels.release_buffers()

    def _use_mesh(self, multiplier):
        """Replace the mesh, the solver and the kernel. The old ones go first, so that the two never take up memory
        at the same time (several GB each at 8192^2)."""
        self._release_mesh()
        self._physics_multiplier = multiplier
        self.grid = self.base_grid.coarsened(multiplier)
        self.grid_version += 1
        self.particles.regrid(self.grid)
        self._last_sort = -math.inf             # their tiles are different ones now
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
        self._flush_pending_orbits()        # dropping particles would invalidate their index ranges
        if self.solver_type == 'nbody':
            self.particles.drop_outside()
        else:
            self.particles.drop_parked()

    @property
    def _parks(self):
        """Whether the steps park the particles that leave the mesh, so that parked ones are allowed in the arrays."""
        return self.solver_type == 'pm' and self.kernels.fused

    def _tidy_particles(self):
        """Sort when it is due, or at least drop the particles that have left the mesh. Never while new disks still
        wait for their orbit speeds, because those are stored as index ranges. Call it once per step."""
        if self.orbits.disks:
            return
        particles = self.particles
        if self.sort_interval > 0:
            if particles.sorting:
                self._finish_sort()
            elif self.step_count - self._last_sort >= self.sort_interval:
                # The first sort on another mesh is worth waiting for: the order is of no use at all until then. Any
                # other one is spread over two steps or more, half of its work in each, and never waits
                first = self._last_sort == -math.inf
                self._last_sort = self.step_count
                particles.begin_sort()
                if first or not self._parks:
                    self._finish_sort(wait=True)
        elif self.step_count % PARKED_CLEANUP_INTERVAL == 0 and self.live_count < self.num_active:
            particles.drop_parked()

    def _finish_sort(self, wait=False):
        solver, particles = self.pm_solver, self.particles
        density_is_current = solver.density_is_current(particles)
        if particles.finish_sort(wait) and density_is_current:      # the order does not matter to the density
            solver.stamp_density(particles)

    def warm_up(self) -> None:
        """Compile every kernel that a step can launch now, instead of in the first step that needs it."""
        if self.solver_type == 'pm':
            self.pm_solver.convolution.warm_up()
            self.kernels.warm_up(self.particles)
        else:
            self.nbody_solver.warm_up()
        # torch loads the code of an operation when it is first used: here what only crowded potentials and their brush
        # need (30 ms and more). The brush's pass over the particles belongs to it, also in N-body mode
        crowding = Crowding(self.device)
        crowding.update(torch.zeros((), device=self.device), 1.0)
        crowding.reset()
        scratch = ParticleStore(2, self.grid, self.device, self.kernels)
        lattice = spawner.Lattice(self.grid.world_w, self.grid.world_h, self.grid.world_w)
        places, free = spawner.lattice_places(lattice, np.zeros((2, 1), dtype=np.int64), scratch, self.kernels)
        scratch.append_some(places, spawner.thermal_velocities(1, 1.0, self.device), self._new_masses(1), free, self._parks)
        pixel = ViewWindow(0.0, 0.0, 1.0, 1, 1)
        self.kernels.splat_view(scratch.pos, 1, pixel)          # N-body frames launch it, too
        for what in SUMS:
            self.kernels.splat_sums(scratch, pixel, what)
        # The first stroke of the brush, and the first charges
        for uniform in (True, False):
            spawner.disk(2, 0.0, 0.0, 1.0, uniform, self.device, soft=not uniform)
        self._new_charges(1)
        turn, stroke = turn_with(scratch, lambda where: scratch.vel[where].unbind(1)), StrokeOrbits(scratch, 1.0)
        turn(slice(0, 1), (0.0, 0.0), 1.0, (1.0, 0.0), 0.0)
        stroke.add(0, 1, spawner.along((0.0, 0.0), (1.0, 1.0), 1, self.device))
        stroke.apply(turn, 1.0)

    def precompute_kernel(self) -> None:
        """Build the PM field kernel for the present parameters now, in one go (N-body has none). For the start, another
        potential or another mesh; steps follow a parameter that changes by themselves."""
        if self.solver_type == 'pm':
            self._field_dirty = True
            self.pm_solver.update_kernel(self.potential, self.force_params)

    def _follow_parameters(self):
        """One stage of building the next kernel, if the shape of the force law has changed. Call it once per frame."""
        if self.solver_type == 'pm' and self.pm_solver.advance_kernel(self.potential, self.force_params):
            self._field_dirty = True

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
        return self.solver_type != 'pm' or self.pm_solver.prepare_kernel(registry.POTENTIALS[kind], self.force_params)

    def set_potential(self, kind: str) -> None:
        """Switch to another interaction, a key of registry.POTENTIALS. Resets every particle's mass or charge (random
        +/-1 charges for Coulomb, 1 otherwise) and replaces the kernel immediately. The active one again: nothing."""
        if kind not in registry.POTENTIALS:
            raise ValueError(f"Unknown potential: {kind}")
        if kind == self.potential_type:
            return
        self._flush_pending_orbits()            # those disks were painted under the old one
        self.orbits.forget()
        self.potential_type = kind
        self.crowding.reset()
        self.masses[:self.num_active] = self._new_masses(self.num_active)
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
        return self.settings.nbody_capacity if self.solver_type == 'nbody' else self.settings.max_particles

    def _new_masses(self, count, charge="mixed", generator=None):
        """Masses for newly spawned particles: 1, or, if the potential uses charges, one of registry.CHARGES."""
        if self.potential.uses_charge and charge == "mixed":
            return self._new_charges(count, generator)
        sign = -1 if self.potential.uses_charge and charge == "-" else 1
        return torch.full((count,), sign, device=self.device, dtype=torch.int8)

    def _new_charges(self, count, generator=None):
        """As many of each sign, by chance."""
        return torch.randint(0, 2, (count,), device=self.device, dtype=torch.int8, generator=generator) * 2 - 1

    @property
    def force_params(self) -> ForceParams:
        """The parameters of the force laws as they are now."""
        off = self.gravity_range >= self.force_range_off
        return ForceParams(gravity=self.G, coulomb=self.coulomb, spring_k=self.spring_k, epsilon=self.epsilon, sigma=self.sigma,
                           softening_length=self.softening_length,
                           force_range=math.inf if off else self.gravity_range)

    def _field_at(self, where):
        """The PM field's acceleration (ax, ay) at some of the particles: a slice or a tensor of their slots. In pieces,
        because the corners of the cells around 100 million would not fit into the memory."""
        solver = self.pm_solver
        parts = [solver.sample_forces(solver.corners(pos)) for pos in self.pos[where].split(CHUNK)]
        return parts[0] if len(parts) == 1 else tuple(map(torch.cat, zip(*parts, strict=True)))

    @property
    def _turn(self):
        """What gives particles their orbit speeds in the PM field: an orbits.Turn."""
        if self.kernels.fused:
            return functools.partial(self.pm_solver.set_orbits, self.particles)
        return turn_with(self.particles, self._field_at)

    def _solve_nbody(self, dt=0.0):
        """(ax, ay) of every particle, and the orbit speeds of those who wait for them. dt: of the step it is for."""
        n = self.num_active
        ax, ay = self.nbody_solver.solve(self.pos[:n], self.masses[:n], self.potential, self.force_params)
        if self.orbits:
            self.orbits.apply(turn_with(self.particles, lambda where: (ax[where], ay[where])), dt)
        return ax, ay

    def _flush_pending_orbits(self):
        """Give new disks their orbit speeds right now with a separate field evaluation. Only needed when particles are
        about to be reordered or erased before the next step (the normal path reuses the step's field)."""
        if not self.orbits.disks:
            return
        if self.solver_type == 'nbody':
            self._solve_nbody()
        else:
            self.pm_solver.solve_field(self.particles, self.potential, self.force_params)
            self.orbits.apply(self._turn)

    @property
    def is_full(self) -> bool:
        """Whether there is no room for another particle, as far as it is known."""
        return self.live_count >= self.capacity()

    def free_slots(self, wanted: int) -> int:
        """How many of `wanted` particles may be added. If not all, this first drops the ones that have left the mesh."""
        if self.num_active + wanted > self.capacity():
            self._flush_pending_orbits()    # dropping particles would invalidate their index ranges
        return self.particles.free_slots(self.capacity(), wanted)

    def add_disk(self, x: float, y: float, radius: float, count: int = 5000, vel_mult: float = 0.0,
                 charge: str = "+") -> Outcome:
        """
        Add a disk of particles. vel_mult: for a potential with orbits a multiple of the circular orbit speed, which each
        particle gets in the next step (physics.orbits); for the others of Potential.thermal_speed. charge: one of
        registry.CHARGES, for a potential that uses them.
        With a crowded potential the disk becomes a piece of crystal, which has as many particles as there is room for,
        whatever count is. For scripts and tests: the brush of the app is a physics.strokes.Stroke.
        """
        count = int(count)
        if charge not in registry.CHARGES:
            raise ValueError(f"Unknown charge {charge!r}: use one of {registry.CHARGES}")
        if not self.particles.reaches_mesh(x, y, radius):
            return Outcome(count, 0, OUTSIDE)
        if self.potential.crowded:
            lattice = spawner.Lattice(self.universe_w, self.universe_h, self.crystal_spacing)
            return self.add_places(lattice, lattice.take(x, y, radius), vel_mult, charge)
        room = self.free_slots(count)
        start = end = self.num_active
        if room > 0:
            pos = spawner.disk(room, x, y, radius, self.uniform_spawn, self.device, soft=self.potential.orbits)
            # What would lie outside the mesh is not wanted. Only looked for if the brush reaches over an edge
            wanted = None if self.particles.contains_disk(x, y, radius) else self.particles.inside(pos)
            start, end = self.spawn(pos, vel_mult, charge, wanted)
        if start < end and self.potential.orbits and vel_mult != 0.0:       # once the field has been measured
            self.orbits.disks.append(Disk(start, end, (x, y), vel_mult))
        return Outcome(count, end - start, "" if room == count else full(self.num_active, self.capacity()))

    def add_places(self, lattice: spawner.Lattice, sites: np.ndarray, vel_mult: float = 0.0, charge: str = "+") -> Outcome:
        """Add the particles of a crystal at the sites that Lattice.take returned, where there is room for them. How many
        that are only the GPU knows: the outcome has them `arriving`."""
        wanted = sites.shape[1]
        room = self.free_slots(wanted) if wanted else 0
        if room == 0:
            return Outcome(wanted, 0, full(self.num_active, self.capacity()) if wanted else "")
        pos, free = spawner.lattice_places(lattice, sites[:, :room], self.particles, self.kernels)
        self.spawn(pos, vel_mult, charge, free)
        return Outcome(wanted, -1, "" if room == wanted else full(self.num_active, self.capacity()), Readback(free.sum()))

    def spawn(self, pos: torch.Tensor, vel_mult: float = 0.0, charge: str = "+",
              wanted: torch.Tensor | None = None) -> tuple[int, int]:
        """
        Add particles at (n, 2) positions, no more than free_slots() allows, with vel_mult times the potential's thermal
        speed. wanted: a bool mask of those to add, for example the ones on the mesh. Returns their (start, end) range;
        unwanted ones are in it, but parked, where the steps park particles.
        """
        count = len(pos)
        speed = self.potential.thermal_speed(self.force_params, self.live_count + count) * vel_mult
        return self._add(pos, spawner.thermal_velocities(count, speed, self.device), self._new_masses(count, charge), wanted)

    def _add(self, pos, vel, masses, wanted=None):
        """Append new particles, or, if `wanted` (a bool mask) is given, those of them. Returns their (start, end)."""
        particles, solver = self.particles, self.pm_solver
        current = self._parks and solver.density_is_current(particles)
        if wanted is None:
            start, end = particles.append(pos, vel, masses)
        else:
            start, end = particles.append_some(pos, vel, masses, wanted, park=self._parks)
        if start < end:
            self._field_dirty = True
            if current:
                solver.deposit_added(particles, start, end)
        return start, end

    @property
    def crystal_spacing(self) -> float:
        """Distance between neighbours in the crystals that crowded potentials are painted as."""
        return spawner.LJ_DISTANCE * self.sigma

    def end_erasing(self) -> None:
        """Call when an erase stroke has ended. The scene may be less crowded now, so that is measured again."""
        self.crowding.reset()

    def remove_particles(self, world_x: float, world_y: float, world_radius: float) -> Outcome:
        """Erase the particles in a disk. With fused PM steps they are parked, which never waits for the GPU; num_active
        then still counts them until the next sort (live_count does not), and `done` is -1."""
        if self.num_active == 0:
            return Outcome(0, 0, NOTHING_THERE)
        if not self.particles.reaches_mesh(world_x, world_y, world_radius):
            return Outcome(0, 0, OUTSIDE)
        self._flush_pending_orbits()   # a compaction would invalidate their index ranges, and parked ones have no speed
        if self._parks:
            self.pm_solver.park_disk(self.particles, world_x, world_y, world_radius, self.potential.uses_charge)
            self._field_dirty = True
            return Outcome(-1, -1)
        before, p = self.num_active, self.pos[:self.num_active]
        dx = p[:, 0] - float(world_x)
        dy = p[:, 1] - float(world_y)
        if self.particles.keep(dx.mul_(dx).add_(dy.mul_(dy)) > float(world_radius) ** 2):
            self._field_dirty = True
        return Outcome(before - self.num_active, before - self.num_active)

    def expect_points(self) -> None:
        """Prepare for add_points(), whose first call would take longer otherwise."""
        if self._points is None:
            self._points = host_buffer((PIECE, 2), torch.float32)

    def add_points(self, points: np.ndarray, wait: bool = False) -> Outcome:
        """
        Add particles at rest at the first PIECE of these (n, 2) float32 world positions, which all have to be on the mesh.
        For many of them call it once per frame with the rest, `done` further on each time: it does not wait for the device,
        and does nothing while that still reads the piece before. wait: rather wait for it.
        """
        self.expect_points()
        if self._points_sent is not None and not self._points_sent.query():
            if not wait:
                return Outcome(len(points), 0)
            self._points_sent.synchronize()
        wanted = min(len(points), PIECE)
        room = self.free_slots(wanted)
        if room > 0:
            host = self._points[:room]
            np.copyto(host.numpy(), points[:room])
            pos = host.to(self.device, non_blocking=True, copy=True)
            self._points_sent = record_event(self.device)
            self._add(pos, torch.zeros_like(pos), self._new_masses(room))
        return Outcome(len(points), room, "" if room == wanted else full(self.num_active, self.capacity()))

    def clear(self) -> None:
        """Remove all particles, and start the time again."""
        self.orbits.forget()
        self.particles.clear()
        self.crowding.reset()
        self.scene_version += 1
        self.sim_time = 0.0
        self._field_dirty = True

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
        self._last_sort = self.step_count       # they are in order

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
        self._field_dirty = True
        if snapshot.potential != self.potential_type:
            self.potential_type = snapshot.potential
            self.precompute_kernel()
        self._sort_soon()

    def _sort_soon(self):
        """The particles are not in the order of the last sort any more: begin another one in the next step."""
        self._last_sort = min(self._last_sort, self.step_count - self.sort_interval)

    def step(self, dt: float, window: ViewWindow | None = None) -> torch.Tensor | None:
        """
        Advance the simulation by dt. window: the part of the world on screen (view_state.ViewWindow), if the caller
        wants to draw the particles. Returns their counts per render cell, (window.width, window.height), when the
        step's own particle pass could draw them (PM with fused kernels), else None: use kernels.splat_view then.
        """
        self.sim_time += dt
        self._follow_parameters()
        if self.num_active == 0:
            self.crowding.reset()
            return None

        # Uniform background gravity, folded into the kick of either solver
        uniform = self.uniform_acceleration
        # Exponential friction decay: stays in (0, 1] for any friction * dt, so it never flips a velocity's sign
        damping = math.exp(-self.friction * dt)

        counts = None
        if self.solver_type == 'nbody':
            self._step_nbody(dt, damping, uniform)
        else:
            counts = self._step_pm(dt, damping, uniform, window)
        self.step_count += 1
        if self.potential.crowded:
            self.crowding.poll()

        # Open boundary: particles that drifted off the mesh are gone. The fused PM pass has parked them already. In N-body
        # they may pull for a few steps more, because the wait would take a fifth of a frame. The mesh would take those
        # beside it for particles on its edge
        if self._parks:
            self.particles.tick()
        elif self.solver_type == 'nbody':
            self.particles.drop_outside_soon()
        elif self.particles.drop_outside():
            self._field_dirty = True
        return counts

    def refresh(self, dt: float, need_field: bool = False) -> None:
        """
        Call it instead of step() in a frame while the simulation is paused. No particle moves, but what else a step does
        goes on: painted disks get their speeds, a changed force law gets its kernel (one stage per call), and with
        need_field, for the potential view and the force arrows, the field follows the particles and the parameters. dt:
        what step() would get; the gas depends on it.
        """
        self._follow_parameters()
        if self.num_active == 0:
            self.crowding.reset()
            return
        if self.solver_type == 'nbody':
            if self.orbits.due:
                self._solve_nbody(dt)
        elif need_field or self.orbits.due:
            self._prepare_field(dt, self._field_dirty)
        if self.potential.crowded:
            self.crowding.poll()
        if self._parks:
            self.particles.tick()

    def _prepare_field(self, dt, recompute):
        self.pm_solver.prepare(self.particles, self.potential, self.force_params, self.pressure, dt, recompute,
                               self._orbits_hook(dt))
        self._field_dirty = False

    def _orbits_hook(self, dt):
        """before_gather for the solver, if there are speeds to set."""
        return (lambda _solver: self.orbits.apply(self._turn, dt)) if self.orbits else None

    def _step_nbody(self, dt, damping, uniform):
        n = self.num_active
        ax, ay = self._solve_nbody(dt)
        self.vel[:n, 0] = (self.vel[:n, 0] + (ax + uniform[0]) * dt) * damping
        self.vel[:n, 1] = (self.vel[:n, 1] + (ay + uniform[1]) * dt) * damping
        self.pos[:n].add_(self.vel[:n], alpha=dt)

    def _step_pm(self, dt, damping, uniform, window):
        self._tidy_particles()
        if self.num_active == 0:        # all of them had been erased or had left the mesh
            self.crowding.reset()
            return None
        recompute = (self._field_dirty or self.field_interval <= 1 or self.step_count % self.field_interval == 0)
        held_up = bool(self.orbits.disks)
        counts = self.pm_solver.step(
            self.particles,
            self.potential,
            self.force_params,
            Push(dt, damping, uniform=uniform),
            pressure=self.pressure,
            recompute_field=recompute,
            before_gather=self._orbits_hook(dt),
            window=window
        )
        self._field_dirty = False
        if held_up:
            self._tidy_particles()      # the new disks were in the way: if there are some in every step, always
        return counts
