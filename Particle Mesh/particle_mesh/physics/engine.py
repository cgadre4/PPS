import math
from collections.abc import Callable, Generator

import torch

from particle_mesh.kernels import Push, make_backend
from particle_mesh.kernels.interface import NO_FORCE, SpringLaw
from particle_mesh.physics import registry
from particle_mesh.physics.box import Box
from particle_mesh.physics.editor import ParticleEditor
from particle_mesh.physics.hand import Hand
from particle_mesh.physics.lattice import lay
from particle_mesh.physics.near import NearForces
from particle_mesh.physics.orbits import Orbits
from particle_mesh.physics.outcome import Outcome
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.pins import Pins
from particle_mesh.physics.potentials import Crowding
from particle_mesh.physics.registry import ForceParams, Potential, Pressure
from particle_mesh.physics.scene_table import SceneChoice, fill_scene, start_scene
from particle_mesh.physics.solver import FieldSolver, Law, Solver, make_solver, settings_for
from particle_mesh.physics.sorting import SortSchedule
from particle_mesh.physics.warm_up import steps
from particle_mesh.runtime.device import empty_cache, get_torch_device
from particle_mesh.settings import Settings
from particle_mesh.view_state import ViewWindow


class SimulationEngine:
    """
    The simulation: its particles, its parameters and the solver that moves them.

    The boundary is open: particles that leave the physics mesh are deleted. By choice there are walls that throw them back (box).
    Nothing ever wraps around to the opposite edge, and forces come from an isolated (zero-padded) field solve without images.
    """
    # The parameters: those of params.PARAMS whose owner is the engine. They start with the settings' values
    G: float
    coulomb: float
    gravity_range: float            # screening range; force_range_off or more: no screening
    friction: float
    sound_speed: float              # of the gas, in units of the scene's typical speed (Potential.speed_scale)
    gamma: float
    stiffness: float                # of the springs: kernels.interface.SpringLaw
    spring_damping: float
    spring_reach: float
    stickiness: float
    spacing: float
    epsilon: float
    sigma: float
    softening_length: float
    uniform_gravity_mag: float
    uniform_gravity_angle: float
    box_size: float                 # of the walls, while there are some
    wall_bounce: float              # the part of the speed across a wall that a particle keeps

    def __init__(self, settings: Settings, device: torch.device | None = None):
        """
        settings: a settings.Settings: the mesh, the capacities, the solver ('pm' or 'nbody'), the number of particles
        and the scene to start with, and the start value of every parameter. device: where the
        particles live and the solvers run; default: runtime.device.get_torch_device.
        """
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

        self.walls = False              # whether there are any
        self.box = Box()                # where they are
        self.uniform_spawn = False
        self.lattice = 'hexagonal'      # of the next body of springs: a key of registry.LATTICES
        self.tool_force = NO_FORCE      # what a tool of force_tools does under the cursor, in every step until it is let go
        self.hand = Hand()              # holds particles, and carries them along

        self.kernels = make_backend(self.device, settings.kernel_backend)
        # What potentials with `crowded` (Lennard-Jones) divide their force by. Survives kernel rebuilds and, unless its
        # tiles change, mesh changes; starts again when the potential is selected, sigma changes or the scene is empty
        self.crowding = Crowding(self.device)
        self.pins = Pins()                      # heavy bodies that never move
        self.solver: Solver | None = None
        self.near: NearForces | None = None     # what moves the particles under a force between neighbours: mover
        self.warming: Callable[[], Generator | None] = lambda: None     # warm_up.steps() of this solver, while somebody has it
        self.orbits = Orbits()                  # new particles that wait for the next field to get their orbit speeds
        self.step_count = 0
        self._take_solver(settings, new=True)
        self.sorting.restart(0)

        self.editor = ParticleEditor(self)      # adds and removes some
        self.scene = SceneChoice(settings.start_scene, settings.start_count)        # what restart() brings back
        start_scene(self, self.scene)

    # ------------------------------------------------------------------ the mesh

    def use_solver(self, kind: str) -> str:
        """
        Exchange the solver, by a key of solver.LABELS, and everything that depends on which one it is. That leaves an empty
        world at time 0 without a field kernel: set the force and then call precompute_kernel(). The parameters stay, though
        settings may have other start values for them now. Returns "", or what went wrong: then the old one is back, and its
        world is as empty. solver_switch.switch() takes the particles along. The one in use: nothing happens.
        """
        old = self.settings
        if kind == old.solver:
            return ""
        problem = _problem_of(self._take_solver, settings_for(old, kind))
        if problem:         # not in an except block: see set_physics_multiplier
            self._take_solver(old)
        self.box.place(self, self.box.side)
        self.grid_version += 1
        self.scene_version += 1
        return problem or ""

    def _take_solver(self, settings, new=False):
        """Everything that one solver needs and the other does not. What there was goes first: that can be most of the memory.
        new: there was nothing yet, and an engine from before may have left memory that fits, which takes 0.1 s to get again."""
        self._release_mesh()
        self.particles = None
        self.orbits.forget()
        self.crowding.reset()
        if not new:
            empty_cache(self.device)
        self.settings = settings
        self._make_mesh()
        self.particles = ParticleStore(settings.capacity, self.grid, self.device, self.kernels, sorts=self.solver.has_field,
                                       most_tied=settings.springs_capacity)
        self.particles.tie(self.potential.near)
        self.sorting = SortSchedule(settings.sort_interval, settings.sort_interval_gas)
        self.sorting.forget_order()
        self.sim_time = 0.0             # seconds simulated so far

    def _make_mesh(self):
        """Make everything that depends on self.grid, except the kernel (precompute_kernel)."""
        self.solver = make_solver(self.settings.solver, self.settings, self.grid, self.device, self.kernels,
                                  self.crowding, self.pins)
        self.near = NearForces(self.settings, self.grid, self.device, self.solver)

    @property
    def mover(self) -> Solver | NearForces:
        """What moves the particles under the present force."""
        return self.near if self.potential.near else self.solver

    @property
    def field(self) -> FieldSolver:
        """The solver, for whoever reads its field. Only while solver.has_field."""
        if not self.solver.has_field:
            raise RuntimeError(f"{self.solver.label}: there is no field on a mesh")
        return self.solver

    @property
    def shows_field(self) -> bool:
        """Whether there is a potential to look at: the solver has a mesh, and the force acts through it."""
        return self.solver.has_field and not self.potential.near

    @property
    def has_gas(self) -> bool:
        """Whether gas pressure is possible."""
        return self.solver.has_gas and not self.potential.near

    @property
    def uniform_acceleration(self) -> tuple[float, float]:
        """What the uniform field does to every particle, whatever the potential."""
        if self.uniform_gravity_mag <= 0:
            return 0.0, 0.0
        angle = math.radians(self.uniform_gravity_angle)            # 0: to the right, 90: up
        return self.uniform_gravity_mag * math.cos(angle), self.uniform_gravity_mag * math.sin(angle)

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
        problem = _problem_of(self._use_mesh, multiplier)
        if problem is None:
            return Outcome(multiplier, multiplier)
        # Not in an except block: the traceback would keep the tensors of the half-made solver alive meanwhile
        self._release_mesh()
        empty_cache(self.device)
        self._use_mesh(old)
        grid = self.base_grid.coarsened(multiplier)
        return Outcome(multiplier, old, f"No {grid.width} x {grid.height} mesh: {problem}")

    def _release_mesh(self):
        if parts := self.warming():
            parts.close()               # it holds the solver and the particles
        if self.solver is not None:
            self.solver.release()
        self.solver = self.near = None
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
        self.near.changed()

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
        """Compile every kernel that a step can launch now, all of them, instead of in the first step that needs it. The app
        does that in parts, after its first picture (warm_up.steps)."""
        for _ in steps(self):
            pass

    def precompute_kernel(self) -> None:
        """Build the field kernel for the present parameters now, in one go (N-body has none). For the start, another
        potential or another mesh; steps follow a parameter that changes by themselves."""
        self.mover.rebuild(self.law)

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
        potential = registry.POTENTIALS[kind]
        return (self.near if potential.near else self.solver).prepare_potential(potential, self.force_params)

    def set_potential(self, kind: str) -> None:
        """Switch to another interaction, a key of registry.POTENTIALS. Resets every particle's mass or charge (random
        +/-1 charges for Coulomb, 1 otherwise) and replaces the kernel immediately. Springs make one body of all that is there
        (lattice.lay), and there is no gas with them. The active one again: nothing."""
        if kind not in registry.POTENTIALS:
            raise ValueError(f"Unknown potential: {kind}")
        if kind == self.potential_type:
            return
        self.flush_orbits()            # those disks were painted under the old one
        self.orbits.forget()
        self.potential_type = kind
        self.pins.suit(self.potential)
        self.crowding.reset()
        if self.potential.near:
            lay(self, self.pos[:self.num_active])
        else:
            self.particles.tie(False)
            self.masses[:self.num_active] = self.editor.new_masses(self.num_active)
        if not self.has_gas:
            self.pressure_model = 'none'
        self.solver.changed()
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

    def capacity(self, kind: str | None = None) -> int:
        """
        Maximum number of active particles for the current solver and this potential. None: the present one.
        """
        near = registry.POTENTIALS[kind or self.potential_type].near
        return self.settings.springs_capacity if near else self.settings.capacity

    @property
    def force_params(self) -> ForceParams:
        """The parameters of the force laws as they are now."""
        off = self.gravity_range >= self.force_range_off
        return ForceParams(gravity=self.G, coulomb=self.coulomb, epsilon=self.epsilon, sigma=self.sigma,
                           softening_length=self.softening_length,
                           force_range=math.inf if off else self.gravity_range,
                           springs=SpringLaw(self.stiffness, self.spring_damping, self.spring_reach, self.stickiness,
                                             self.spacing))

    @property
    def law(self) -> Law:
        """The forces as they are set now."""
        return Law(self.potential, self.force_params, self.pressure)

    def flush_orbits(self) -> None:
        """Give new disks their orbit speeds right now with a separate field evaluation. Only needed when particles are
        about to be reordered or erased before the next step (the normal path reuses the step's field)."""
        if self.orbits.disks:
            self.mover.apply_orbits(self.particles, self.law, self.orbits)

    def clear(self) -> None:
        """Remove all particles and pins, and start the time again."""
        self.orbits.forget()
        self.pins.clear()
        self.particles.clear()
        self.crowding.reset()
        self.scene_version += 1
        self.sim_time = 0.0
        self.solver.changed()
        self.near.changed()

    def restart(self) -> Outcome:
        """The scene that it began with again, or the one that has been loaded since: exactly the same particles, but the present
        force law and parameters."""
        return fill_scene(self, self.scene)

    def step_length(self, dt: float) -> float:
        """How much time step(dt) takes: less than dt if springs are too stiff for it, or too fast."""
        if not self.potential.near:
            return dt
        return self.near.step_length(self.force_params.springs, dt, self.uniform_acceleration, self.tool_force)

    def step(self, dt: float, window: ViewWindow | None = None) -> torch.Tensor | None:
        """
        Advance the simulation by step_length(dt). window: the part of the world on screen (view_state.ViewWindow), if the caller
        wants to draw the particles. Returns their counts per render cell, (window.width, window.height), when the
        step's own particle pass could draw them (PM with fused kernels), else None: use kernels.splat_view then.
        """
        law = self.law
        if self.potential.near:
            self.near.look(self.particles)
        dt = self.step_length(dt)
        self.sim_time += dt
        walls = self.box.follow(self, dt)
        self.mover.follow(law)
        if self.num_active == 0:
            self.crowding.reset()
            return None
        # Exponential friction decay: stays in (0, 1] for any friction * dt, so it never flips a velocity's sign. The uniform
        # field is folded into the kick of either solver
        push = Push(dt, math.exp(-self.friction * dt), uniform=self.uniform_acceleration, tool=self.tool_force, walls=walls)
        counts = self.mover.step(self.particles, law, push, self.orbits, window, self.step_count, self.sorting)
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
        self.box.follow(self, 0.0)
        law = self.law
        self.mover.follow(law)
        if self.num_active == 0:
            self.crowding.reset()
            return
        self.mover.refresh(self.particles, law, dt, self.orbits, need_field)
        if self.potential.crowded:
            self.crowding.poll()


def _problem_of(make, what):
    """What goes wrong in make(what), or None. Of the exception only the message is kept."""
    try:
        make(what)
    except Exception as error:      # whatever it is, the engine must not be left without a solver
        return "not enough memory" if isinstance(error, torch.OutOfMemoryError) else f"{type(error).__name__}: {error}"
    return None
