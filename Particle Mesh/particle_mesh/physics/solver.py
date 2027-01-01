"""
What the engine asks of a solver, which moves the particles by the forces they feel. There are two: ParticleMeshSolver
(pm_solver), whose forces come from a grid, and DirectNBodySolver (nbody_solver), which adds up all pairs. make_solver() is the
only place that knows which one a setting means; everybody else asks the solver what it has.
"""
import dataclasses
from collections.abc import Iterator, Mapping
from typing import NamedTuple, Protocol

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.convolution import make_convolution
from particle_mesh.kernels.grid_ops import Corners
from particle_mesh.kernels.interface import Gas, ParticleKernels, Push
from particle_mesh.physics.orbits import Orbits
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.pins import Pins
from particle_mesh.physics.potentials import Crowding, PotentialsManager
from particle_mesh.physics.registry import ForceParams, Potential, Pressure
from particle_mesh.physics.sorting import SortSchedule
from particle_mesh.settings import MESH_SCENES, SCENE_KEYS, Settings
from particle_mesh.view_state import ViewWindow

# What each choice of Settings.solver is called
LABELS: Mapping[str, str] = {"pm": "Particle mesh", "nbody": "Exact forces"}


class Law(NamedTuple):
    """The forces between the particles, as they are set now."""
    potential: Potential
    params: ForceParams
    gas: Pressure


class Solver(Protocol):
    key: str                # "pm" or "nbody": for files and messages, never to be compared
    label: str
    has_field: bool         # a potential and a force on a mesh, for the views to show: it is a FieldSolver
    has_gas: bool           # gas pressure
    parks: bool             # its steps park the particles that leave the mesh, so parked ones are allowed in the arrays
    capacity: int           # the most particles
    faster_from: float      # from this many particles on, prepare_faster() pays; inf: there is nothing to prepare

    def warm_up(self, particles: ParticleStore, law: Law) -> Iterator[str]:
        """Compile every kernel that a step can launch, but for prepare_faster(): a part for each item, whose name it is. The
        first part is what the first steps with this law launch, the second what makes them faster."""

    def prepare_faster(self) -> None:
        """Get a faster way to solve for the field, which takes a second, or many if the machine has never done it. If that
        fails, the present one stays, and there is nothing to prepare any more."""

    def rebuild(self, law: Law) -> None:
        """Get everything ready for this law now, in one go: for the start, another potential or another mesh."""

    def is_ready(self, law: Law) -> bool:
        """Whether it has what rebuild(law) makes. Not if it is new, or if the parameters are others now."""

    def follow(self, law: Law) -> None:
        """Follow the parameters, a stage of the work per call. Call it once per frame."""

    def prepare_potential(self, potential: Potential, params: ForceParams) -> bool:
        """Get ready for a potential that is to be used soon, a stage per call. Returns whether that is done. For the one in
        use: forget about any other."""

    def step(self, particles: ParticleStore, law: Law, push: Push, orbits: Orbits, window: ViewWindow | None, step: int,
             sorting: SortSchedule) -> torch.Tensor | None:
        """
        Move the particles by push.dt, and see to those that have left the mesh. push: its strength and use_charge are set
        here. orbits: those who wait for the field get their speeds from it. step: the number of this one. sorting: when to
        sort. Returns the moved particles' counts per cell of window if the step could draw them, else None.
        """

    def refresh(self, particles: ParticleStore, law: Law, dt: float, orbits: Orbits, need_field: bool) -> None:
        """What a step does but move the particles, as far as anybody waits for it: orbits, or, with need_field, the views."""

    def apply_orbits(self, particles: ParticleStore, law: Law, orbits: Orbits) -> None:
        """Give those who wait their speeds now, at the price of a field evaluation of its own."""

    def pull_on(self, particles: ParticleStore, some: slice) -> tuple[torch.Tensor, torch.Tensor]:
        """(ax, ay) of these after a step: about, the mesh takes it where they are now. For a unit charge, and without a gas."""

    def settle(self, particles: ParticleStore) -> None:
        """Drop the particles that have left the mesh. Waits for the GPU."""

    def changed(self) -> None:
        """The particles are other ones, or fewer: what is known of their field is out of date."""

    def is_current(self, particles: ParticleStore) -> bool:
        """Whether added() can make use of what is known of these particles."""

    def added(self, particles: ParticleStore, start: int, end: int, was_current: bool) -> None:
        """Particles start:end are new. was_current: what is_current() said before."""

    def remove_disk(self, particles: ParticleStore, x: float, y: float, radius: float, charged: bool) -> int:
        """Delete the particles within radius of (x, y). charged: they may have charges. Returns how many that were, or -1 if
        only the GPU knows."""

    def release(self) -> None:
        """Let go of everything that is as large as the mesh. It cannot be used any more."""


class FieldSolver(Solver, Protocol):
    """One with has_field: what the views and the measurements read, after a step."""
    phi_scaled: torch.Tensor            # the potential, divided by phi_unit * strength
    phi_unit: float
    strength: float
    kernel_params: ForceParams | None   # of the kernel in use
    cic_deconvolve: bool
    sound_speed: tuple[float, float]    # of the gas in the last step, in world units: (used, asked for)
    gas: Gas | None

    def corners(self, positions: torch.Tensor) -> Corners:
        """What sample_forces needs to know about (M, 2) positions."""

    def gas_corners(self, positions: torch.Tensor) -> Corners | None:
        """The same for the grid of the gas, or None without gas."""

    def sample_forces(self, corners: Corners, gas_corners: Corners | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """(ax, ay) of the field at the positions behind corners()."""

    def measure(self, particles: ParticleStore, push: Push, middle: tuple[float, float], own: float,
                stride: int) -> torch.Tensor | None:
        """kernels.interface.FusedKernels.measure in the field of the last step, whose strength is filled in here. None: there is
        no such kernel for this device."""

    def density_is_current(self, particles: ParticleStore) -> bool:
        """Whether its density is that of these particles."""

    def stamp_density(self, particles: ParticleStore) -> None:
        """Declare it to be."""


def settings_for(settings: Settings, kind: str) -> Settings:
    """The same settings with another solver, a key of LABELS: with its capacity and its start values."""
    if settings.solver == kind:
        return settings
    # The scene of the start does not matter any more, but it has to be one that either solver can show
    scene = next(key for key in (settings.start_scene, *SCENE_KEYS) if key not in MESH_SCENES)
    return dataclasses.replace(settings, solver=kind, start_scene=scene)


def make_solver(kind: str, settings: Settings, grid: GridSpec, device: torch.device, kernels: ParticleKernels,
                crowding: Crowding, pins: Pins) -> Solver:
    """kind: a choice of Settings.solver. grid: the mesh in use, which may be coarser than that of the settings."""
    # Here, because both modules need the Law from above
    from particle_mesh.physics.nbody_solver import DirectNBodySolver
    from particle_mesh.physics.pm_solver import ParticleMeshSolver
    if kind == "nbody":
        # A fused Taichi kernel by default, tiled torch operations if NBODY_KERNEL is "torch"
        return DirectNBodySolver(device, crowding, use_taichi=settings.nbody_kernel != "torch", capacity=settings.capacity,
                                  pins=pins)
    # KERNEL_BACKEND "torch" asks for a run without Taichi kernels, so it also decides an "auto" FFT_KERNEL
    fft_kernel = settings.fft_kernel
    if fft_kernel == "auto" and kernels.name == "torch":
        fft_kernel = "torch"
    return ParticleMeshSolver(grid, device, PotentialsManager(grid, device), kernels, crowding,
                              cic_deconvolve=settings.cic_deconvolve, convolution=make_convolution(grid, device, fft_kernel),
                              capacity=settings.capacity, field_interval=settings.field_interval, pins=pins)
