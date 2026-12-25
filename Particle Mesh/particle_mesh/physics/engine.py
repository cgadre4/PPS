import time
import torch
import math
from particle_mesh.settings import SETTINGS
from particle_mesh.physics.potentials import Crowding, PotentialsManager
from particle_mesh.physics.nbody_solver import DirectNBodySolver
from particle_mesh.physics.pm_solver import ParticleMeshSolver, Pressure
from particle_mesh.kernels import Push, make_backend
from particle_mesh.kernels.convolution import make_convolution
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.runtime.device import get_torch_device
from particle_mesh.view_state import VIEW_FIELDS, ViewState

WIDTH = SETTINGS.width
HEIGHT = SETTINGS.height
FPS_TARGET = SETTINGS.fps_target

PHYSICS_GRID_W = SETTINGS.grid_w
PHYSICS_GRID_H = SETTINGS.grid_h
PHYSICS_CELL_SIZE = SETTINGS.physics_cell_size
MAX_PARTICLES = SETTINGS.max_particles
# Thermal spawn velocity spread for non-gravity potentials (at spawn_velocity = 1)
THERMAL_SPEED = 1250.0
# Direct N-body is O(N^2) work per step. With the fused Taichi kernel ~25k is interactive on the Arc B390
# (10k ~5 ms, 20k ~8-10 ms, 40k ~30 ms per step); the tiled torch fallback is ~30-100x slower.
NBODY_MAX_PARTICLES = SETTINGS.nbody_max_particles
# Slider-driven kernel rebuilds wait until the value has been still this long (seconds)
KERNEL_REBUILD_DELAY = 0.15
# Steps between clean-ups of particles that left the mesh, when no sort does it (SORT_INTERVAL 0)
PARKED_CLEANUP_INTERVAL = 50

POTENTIALS = ('gravity', 'lennard_jones', 'harmonic', 'coulomb')
SOLVERS = ('pm', 'nbody')
PRESSURE_MODELS = ('none', 'isothermal', 'polytropic')
# The boundary is open, and that is the only mode: particles that leave the physics mesh are deleted (nothing wraps
# around to the opposite edge), and forces come from an isolated (zero-padded) field solve with no periodic images.
# (Reflective walls and the periodic torus were removed.)
# The force-range slider's maximum means "no screening": the pure 2D law |a| = G * m / r
FORCE_RANGE_OFF = SETTINGS.slider("gravity_range")[1]

UNIVERSE_W = int(SETTINGS.grid.world_w)
UNIVERSE_H = int(SETTINGS.grid.world_h)
GRID_W = PHYSICS_GRID_W
GRID_H = PHYSICS_GRID_H

DEVICE = get_torch_device()

def _forward_to_view(name):
    return property(lambda self: getattr(self.view, name), lambda self, value: setattr(self.view, name, value))


class SimulationEngine:
    def __init__(self, initial_particles=None, solver=None):
        """
        initial_particles: startup count (default: config initial_particles). solver: 'pm' or 'nbody' (default:
        config SOLVER). In N-body mode the startup count is capped at NBODY_MAX_PARTICLES.
        """
        self.device = DEVICE
        self.width = WIDTH
        self.height = HEIGHT
        self.universe_w = UNIVERSE_W
        self.universe_h = UNIVERSE_H

        # Solver & Mode Settings
        self.solver_type = (solver or SETTINGS.solver).lower()
        if self.solver_type not in SOLVERS:
            raise ValueError(f"Unknown solver {solver!r}: use {' or '.join(map(repr, SOLVERS))}")
        self.potential_type = 'gravity' # 'gravity', 'lennard_jones', 'harmonic'
        self.pressure_model = 'none' # 'none', 'isothermal', 'polytropic'

        # Physics Parameters
        self.G = SETTINGS.slider("gravity")[2]
        self.gravity_range = SETTINGS.slider("gravity_range")[2] # Screen range
        self.friction = SETTINGS.slider("friction")[2] # Friction damping

        self.pressure_strength = SETTINGS.slider("pressure")[2]
        self.gamma = SETTINGS.slider("polytropic_gamma")[2]

        self.spring_k = SETTINGS.slider("spring_k")[2]
        self.epsilon = SETTINGS.slider("epsilon")[2]
        self.sigma = SETTINGS.slider("sigma")[2]
        self.softening_length = SETTINGS.slider("softening_length")[2]

        self.uniform_gravity_mag = SETTINGS.slider("uniform_gravity_mag")[2]
        self.uniform_gravity_angle = SETTINGS.slider("uniform_gravity_angle")[2]

        self.uniform_spawn = False

        # Rendering & Visualization States (view toggles, colour ranges, theme)
        self.view = ViewState.from_settings()

        # Particle State Tensors
        if initial_particles is None:
            initial_particles = SETTINGS.initial_particles
        if self.solver_type == 'nbody' and initial_particles > NBODY_MAX_PARTICLES:
            print(f"[Warning] initial_particles ({initial_particles}) is extremely high for O(N^2) Direct N-Body mode.")
            print(f"          Capping to NBODY_MAX_PARTICLES ({NBODY_MAX_PARTICLES}) to prevent a hang or out-of-memory error.")
            initial_particles = NBODY_MAX_PARTICLES

        # Particle-kernel backend: Taichi on shared memory (CUDA/CPU), pure PyTorch otherwise (Intel XPU)
        self.kernels = make_backend(self.device, SETTINGS.kernel_backend)
        self.particles = ParticleStore(self.capacity(), GRID_W, GRID_H, PHYSICS_CELL_SIZE, self.device, self.kernels)

        # Seed initial particles
        n = self.particles.num_active = initial_particles
        init_cam_x = (self.universe_w - self.width) / 2.0
        init_cam_y = (self.universe_h - self.height) / 2.0
        self.pos[:n, 0] = (torch.rand(n, device=self.device) * self.width) + init_cam_x
        self.pos[:n, 1] = (torch.rand(n, device=self.device) * self.height) + init_cam_y
        self.vel[:n] = (torch.rand((n, 2), device=self.device) - 0.5) * 10.0
        self.masses[:n] = 1

        # Re-sort particles by grid tile every N steps so CIC scatter/gather hit memory coherently (0 = off)
        self.sort_interval = SETTINGS.sort_interval
        self._last_sort = -math.inf     # step_count at the last sort
        self.step_count = 0
        # Pending slider-driven kernel rebuild (see request_kernel_rebuild)
        self._kernel_dirty_since = None
        # Opt-in multi-rate PM: rebuild the field (deposit + FFT) every FIELD_INTERVAL steps; 1 = every step
        self.field_interval = SETTINGS.field_interval
        self._field_dirty = True       # particles added/removed or kernel changed since the last field solve
        # Freshly spawned gravity disks waiting for their orbit speeds: (start, end, centre_x, centre_y, vel_mult).
        # Applied inside step() from that step's own field, so spawning needs no second solve (AUDIT §8 F04).
        self._pending_orbits = []

        # Initialize helper managers and solvers
        self.pot_manager = PotentialsManager(GRID_W, GRID_H, PHYSICS_CELL_SIZE, self.device)
        # What Lennard-Jones divides its force by. Survives kernel rebuilds and mesh changes; starts again when the
        # potential is selected, sigma changes or the scene is empty
        self.crowding = Crowding(self.device)
        # Direct N-body: fused Taichi kernel by default, tiled torch path if NBODY_KERNEL is "torch"
        self.nbody_solver = DirectNBodySolver(
            self.device, self.crowding, use_taichi=SETTINGS.nbody_kernel != "torch")
        # None in N-body mode, where its grids (2 GB at 8192^2) would only take up memory
        self.pm_solver = self._make_pm_solver() if self.solver_type == 'pm' else None

    def _make_pm_solver(self):
        # KERNEL_BACKEND "torch" asks for a run without Taichi kernels, so it also decides an "auto" FFT_KERNEL
        fft_kernel = SETTINGS.fft_kernel
        if fft_kernel == "auto" and self.kernels.name == "torch":
            fft_kernel = "torch"
        return ParticleMeshSolver(
            GRID_W, GRID_H, PHYSICS_CELL_SIZE, self.device, self.pot_manager, self.kernels, self.crowding,
            cic_deconvolve=SETTINGS.cic_deconvolve,
            convolution=make_convolution(GRID_W, GRID_H, self.device, fft_kernel))

    # ------------------------------------------------------------------ particles

    @property
    def pos(self):
        """(capacity, 2) world positions; only [:num_active] is in use. Swapped by sorts: do not keep it."""
        return self.particles.pos

    @property
    def vel(self):
        return self.particles.vel

    @property
    def masses(self):
        """int8 mass, which doubles as the +/-1 charge in Coulomb mode."""
        return self.particles.masses

    @property
    def num_active(self):
        """Particle slots in use. With fused kernels these include particles that left the mesh and wait, parked, for
        the next sort: see live_count and settle()."""
        return self.particles.num_active

    @num_active.setter
    def num_active(self, n):
        """For tests and tools that fill the arrays by hand: particles 0..n are in use from now on. Not while there are
        parked particles: dropping them reorders the arrays, so settle() has to come before the rows are written."""
        if int(self.particles.escaped) > 0:
            raise RuntimeError("some particles have left the mesh: call settle() before filling the arrays")
        self.particles.num_active = n

    @property
    def live_count(self):
        """Number of particles on the mesh, without waiting for the GPU: escapes show up a few steps late."""
        return self.particles.live_count

    def settle(self):
        """Drop the particles that have left the mesh now rather than at the next sort, so that num_active is exact and
        every row of pos[:num_active] is on the mesh. Waits for the GPU: for tests, tools and exact counts."""
        self._flush_pending_orbits()        # dropping particles would invalidate their index ranges
        self.particles.drop_parked()

    @property
    def _parks(self):
        """Whether the steps park the particles that leave the mesh, so that parked ones are allowed in the arrays."""
        return self.solver_type == 'pm' and self.kernels.fused

    def _tidy_particles(self):
        """Sort when it is due, or at least drop the particles that have left the mesh. Never while spawned disks still
        wait for their orbit speeds, because those are stored as index ranges."""
        if self._pending_orbits:
            return
        particles, solver = self.particles, self.pm_solver
        if self.sort_interval > 0:
            if self.step_count - self._last_sort >= self.sort_interval:
                density_is_current = solver.density_is_current(particles)
                particles.sort()
                self._last_sort = self.step_count
                if density_is_current:      # the order does not matter to the density
                    solver.stamp_density(particles)
        elif self.step_count % PARKED_CLEANUP_INTERVAL == 0 and self.live_count < self.num_active:
            particles.drop_parked()

    def warm_up(self):
        """Compile the field solver's kernels now instead of in the first step (nothing to do for N-body)."""
        if self.solver_type == 'pm':
            self.pm_solver.convolution.warm_up()

    def request_kernel_rebuild(self):
        """
        Debounced kernel rebuild for slider drags (AUDIT 3.6): the rebuild happens in step() once the parameter
        has been unchanged for KERNEL_REBUILD_DELAY seconds, instead of every frame while dragging (a rebuild is a
        full-grid FFT). Only for parameters that shape the force law: force range, softening, sigma. G, the Coulomb
        constant, spring_k and epsilon just scale the field (potentials.strength) and act on the next step.
        """
        self._kernel_dirty_since = time.perf_counter()

    def precompute_kernel(self):
        """Rebuild the PM field kernel now, after a change to the force law's shape (N-body has none to rebuild)."""
        self._kernel_dirty_since = None
        if self.solver_type == 'pm':
            self._field_dirty = True
            self.pm_solver.update_kernel(self.potential_type, self._physics_params())

    # ------------------------------------------------------------------ commands (called by the GUI panel)

    def set_potential(self, kind):
        """Switch the interaction potential. Resets every particle's mass/charge (random +/-1 charges for Coulomb,
        1 otherwise) and rebuilds the kernel immediately."""
        if kind not in POTENTIALS:
            raise ValueError(f"Unknown potential: {kind}")
        self.potential_type = kind
        self.crowding.reset()
        self.masses[:self.num_active] = self._new_masses(self.num_active)
        self.precompute_kernel()

    def set_pressure_model(self, model):
        if model not in PRESSURE_MODELS:
            raise ValueError(f"Unknown pressure model: {model}")
        self.pressure_model = model

    def capacity(self):
        """
        Maximum number of active particles for the current solver.
        """
        return SETTINGS.nbody_capacity if self.solver_type == 'nbody' else MAX_PARTICLES

    def _new_masses(self, count):
        """
        Masses for newly spawned particles: 1, or a random +/-1 charge in Coulomb mode.
        """
        if self.potential_type == 'coulomb':
            return torch.randint(0, 2, (count,), device=self.device, dtype=torch.int8) * 2 - 1
        return torch.ones(count, device=self.device, dtype=torch.int8)

    def _physics_params(self):
        return {
            'G': self.G,
            'force_range': math.inf if self.gravity_range >= FORCE_RANGE_OFF else self.gravity_range,
            'spring_k': self.spring_k,
            'epsilon': self.epsilon,
            'sigma': self.sigma,
            'softening_length': self.softening_length
        }

    def _apply_pending_orbits(self, sample):
        """Give every pending spawned disk its orbit speeds; sample(start, end) returns the field (ax, ay) there."""
        for start, end, world_x, world_y, vel_mult in self._pending_orbits:
            ax, ay = sample(start, end)
            self._set_orbital_velocities(start, end, world_x, world_y, vel_mult, ax, ay)
        self._pending_orbits.clear()

    def _field_at(self, start, end):
        """The PM field's acceleration (ax, ay) at particles start:end."""
        return self.pm_solver.sample_forces(self.pm_solver.corners(self.pos[start:end]))

    def _flush_pending_orbits(self):
        """Apply pending orbit speeds right now with a separate field evaluation. Only needed when particles are
        about to be reordered or erased before the next step (the normal path reuses the step's field)."""
        if not self._pending_orbits:
            return
        if self._kernel_dirty_since is not None:
            self.precompute_kernel()   # apply a pending slider change so the speeds match it
        params = self._physics_params()
        if self.solver_type == 'nbody':
            n = self.num_active
            ax, ay = self.nbody_solver.solve(self.pos[:n], self.masses[:n], 'gravity', params)
            self._apply_pending_orbits(lambda s, e: (ax[s:e], ay[s:e]))
        else:
            self.pm_solver.solve_field(self.particles, 'gravity', params)
            self._apply_pending_orbits(self._field_at)

    def _set_orbital_velocities(self, start, end, world_x, world_y, vel_mult, ax, ay):
        """
        Gives particles start:end (a freshly spawned disk centred on world_x, world_y) the circular speed of the
        field they actually feel (AUDIT 2.12): v = sqrt(r * a_inward), clockwise, times vel_mult. (ax, ay) is the
        field acceleration at those particles from a real field evaluation (the step's PM solve or direct N-body),
        including the new disk itself, existing particles, softening and force-range screening.
        """
        dx = self.pos[start:end, 0] - float(world_x)    # Python scalars: a tensor of them would wait for the GPU
        dy = self.pos[start:end, 1] - float(world_y)
        r = torch.hypot(dx, dy).clamp_(min=1e-6)
        a_inward = -(ax * dx + ay * dy) / r
        speed = torch.sqrt((a_inward * r).clamp_(min=0.0)) * vel_mult
        # Clockwise tangent (sin(theta), -cos(theta)) = (dy, -dx) / r
        self.vel[start:end, 0] = dy / r * speed
        self.vel[start:end, 1] = -dx / r * speed

    def _free_slots(self, wanted):
        """How many of `wanted` particles may be added. If not all, this first drops the ones that have left the mesh."""
        if self.num_active + wanted > self.capacity():
            self._flush_pending_orbits()    # dropping particles would invalidate their index ranges
        return self.particles.free_slots(self.capacity(), wanted)

    def add_galaxy(self, world_x, world_y, world_radius, count=5000, vel_mult=0.0):
        count = self._free_slots(int(count))
        if count <= 0:
            return

        if self.uniform_spawn:
            r = torch.sqrt(torch.rand(count, device=self.device)) * world_radius
        else:
            r = torch.rand(count, device=self.device) * world_radius

        theta = torch.rand(count, device=self.device) * 2 * math.pi

        new_pos = torch.zeros((count, 2), device=self.device)
        new_pos[:, 0] = world_x + r * torch.cos(theta)
        new_pos[:, 1] = world_y + r * torch.sin(theta)

        if self.potential_type == 'gravity':
            new_vel = torch.zeros((count, 2), device=self.device)  # set from the measured field below
        else:
            # Thermal velocities; vel_mult = 1 (the slider default) gives the same spread as before
            new_vel = (torch.rand((count, 2), device=self.device) - 0.5) * THERMAL_SPEED * vel_mult
        # Spawns outside the physics mesh would be deleted on the next step anyway. Counting them waits for the GPU, so
        # only look for them if the brush reaches over an edge.
        if not self.particles.contains_disk(world_x, world_y, world_radius):
            inside = self.particles.inside(new_pos)
            new_pos, new_vel = new_pos[inside], new_vel[inside]
            count = len(new_pos)
            if count == 0:
                return

        start, end = self.particles.append(new_pos, new_vel, self._new_masses(count))
        self._field_dirty = True
        if self.potential_type == 'gravity' and vel_mult != 0.0:
            self._pending_orbits.append((start, end, world_x, world_y, vel_mult))

    def remove_particles(self, world_x, world_y, world_radius):
        """Erase the particles in a disk. With fused PM steps they are parked, which never waits for the GPU; num_active
        then still counts them until the next sort (live_count does not)."""
        if self.num_active == 0:
            return
        self._flush_pending_orbits()   # a compaction would invalidate their index ranges, and parked ones have no speed
        if self._parks:
            self.particles.park_disk(world_x, world_y, world_radius)
            self._field_dirty = True
            return
        p = self.pos[:self.num_active]
        dx = p[:, 0] - float(world_x)
        dy = p[:, 1] - float(world_y)
        if self.particles.keep(dx.mul_(dx).add_(dy.mul_(dy)) > float(world_radius) ** 2):
            self._field_dirty = True

    def load_particles_from_array(self, np_coords):
        """
        Seeds particle coordinates from a NumPy array.
        """
        if np_coords is None or len(np_coords) == 0:
            return
        coords = torch.from_numpy(np_coords[:self._free_slots(len(np_coords))]).to(self.device)
        coords = coords[self.particles.inside(coords)]
        if len(coords) == 0:
            return
        self.particles.append(coords, torch.zeros_like(coords), self._new_masses(len(coords)))
        self._field_dirty = True

    def step(self, dt, window=None):
        """
        Advance the simulation by dt. window: the part of the world on screen (view_state.ViewWindow), if the caller
        wants to draw the particles. Returns their counts per render cell, (window.width, window.height), when the
        step's own particle pass could draw them (PM with fused kernels), else None: use kernels.splat_view then.
        """
        if self._kernel_dirty_since is not None and time.perf_counter() - self._kernel_dirty_since >= KERNEL_REBUILD_DELAY:
            self.precompute_kernel()
        if self.num_active == 0:
            self.crowding.reset()
            return None

        # Uniform background gravity, folded into the kick of either solver
        uniform = (0.0, 0.0)
        if self.uniform_gravity_mag > 0:
            uniform = self.pot_manager.get_uniform_gravity_forces(self.uniform_gravity_mag, self.uniform_gravity_angle)
        # Exponential friction decay: stays in (0, 1] for any friction * dt, so it never flips a velocity's sign
        damping = math.exp(-self.friction * dt)

        counts = None
        if self.solver_type == 'nbody':
            self._step_nbody(dt, damping, uniform)
        elif self.solver_type == 'pm':
            counts = self._step_pm(dt, damping, uniform, window)
        self.step_count += 1
        if self.potential_type == 'lennard_jones':
            self.crowding.poll()

        # Open boundary: particles that drifted off the mesh are gone. The fused PM pass has parked them already.
        if self._parks:
            self.particles.tick()
        elif self.particles.drop_outside():
            self._field_dirty = True
        return counts

    def _step_nbody(self, dt, damping, uniform):
        n = self.num_active
        ax, ay = self.nbody_solver.solve(self.pos[:n], self.masses[:n], self.potential_type, self._physics_params())
        if self._pending_orbits:
            self._apply_pending_orbits(lambda s, e: (ax[s:e], ay[s:e]))
        self.vel[:n, 0] = (self.vel[:n, 0] + (ax + uniform[0]) * dt) * damping
        self.vel[:n, 1] = (self.vel[:n, 1] + (ay + uniform[1]) * dt) * damping
        self.pos[:n].add_(self.vel[:n], alpha=dt)

    def _step_pm(self, dt, damping, uniform, window):
        self._tidy_particles()
        if self.num_active == 0:
            return None
        recompute = (self._field_dirty or self.field_interval <= 1 or self.step_count % self.field_interval == 0)
        hook = None
        if self._pending_orbits:
            hook = lambda solver: self._apply_pending_orbits(self._field_at)
        counts = self.pm_solver.step(
            self.particles,
            self.potential_type,
            self._physics_params(),
            Push(dt, damping, use_charge=self.potential_type == 'coulomb', uniform=uniform),
            pressure=Pressure(self.pressure_model, self.pressure_strength, self.gamma),
            recompute_field=recompute,
            before_gather=hook,
            window=window
        )
        self._field_dirty = False
        if hook is not None:
            self._tidy_particles()      # the pending speeds held it up: while painting, that is in every step
        return counts


# View toggles, colour ranges and theme live in engine.view (a ViewState); engine.<name> forwards to it
for _name in VIEW_FIELDS:
    setattr(SimulationEngine, _name, _forward_to_view(_name))
