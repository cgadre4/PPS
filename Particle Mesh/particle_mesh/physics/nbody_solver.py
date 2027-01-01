import math
from collections.abc import Iterator

import torch

from particle_mesh.kernels import Push, nbody_accel
from particle_mesh.kernels.interface import NO_FORCE, apply_tool, holding, reflect
from particle_mesh.physics.orbits import Orbits, turn_with
from particle_mesh.physics.particles import ParticleStore
from particle_mesh.physics.pins import Pins
from particle_mesh.physics.potentials import Crowding
from particle_mesh.physics.registry import POTENTIALS, ForceParams, Potential
from particle_mesh.physics.solver import LABELS, Law
from particle_mesh.physics.sorting import SortSchedule
from particle_mesh.view_state import ViewWindow

# Elements per (tile_rows x N) pairwise tensor. Memory is O(N * tile) instead of O(N^2) (AUDIT 3.5).
TILE_ELEMENTS = 1 << 22


def own_tile_count(pos: torch.Tensor, sigma: float) -> torch.Tensor:
    """
    How many particles share a particle's own sigma x sigma tile, itself included, on average: sum(c^2) / sum(c) over the
    tile counts c. Counts equal tile ids in a sorted list, which needs no array of tiles (sigma = 1 would take 67 million
    of them) and, unlike torch.bincount and torch.unique, no wait for the GPU.
    """
    tile = torch.floor(pos / sigma).long()
    ids = (tile[:, 1] * (1 << 32) + tile[:, 0]).sort().values
    return (torch.searchsorted(ids, ids, right=True) - torch.searchsorted(ids, ids)).float().mean()


class DirectNBodySolver:
    """
    A solver.Solver. O(N^2) work per step: with the fused Taichi kernel ~25k particles are interactive on the Arc B390 (10k ~5
    ms, 20k ~8-10 ms, 40k ~30 ms); the tiled torch fallback is ~30-100x slower.
    """
    key = "nbody"
    label = LABELS[key]
    has_field = has_gas = parks = False
    faster_from = math.inf

    def __init__(self, device: torch.device, crowding: Crowding | None = None, tile_elements: int = TILE_ELEMENTS,
                 use_taichi: bool = True, capacity: int = 0, pins: Pins | None = None):
        """crowding: potentials.Crowding, which the forces of crowded potentials are divided by; None: the plain pair law.
        capacity: for whom asks. pins: those of the engine."""
        self.device = device
        self.capacity = capacity
        self.crowding = crowding
        self.pins = Pins() if pins is None else pins         # not "or": without pins it is false
        self._pull = torch.zeros(2, 1, device=device).unbind()          # (ax, ay) of the last step
        self.tile_elements = tile_elements
        # Fused Taichi kernel (AUDIT §8 F36) unless disabled; the tiled torch path is the fallback/reference
        self.use_taichi = use_taichi

    def warm_up(self, particles: ParticleStore, law: Law) -> Iterator[str]:
        """The kernel for every potential, with and without screening. In one part: a frame for each would be four slow ones in
        the first half second."""
        if self.use_taichi:
            pos, masses = torch.zeros((1, 2), device=self.device), torch.ones(1, dtype=torch.int8, device=self.device)
            for potential in POTENTIALS.values():
                for inv_range in (0.0, 1.0) * (not potential.near):
                    nbody_accel(pos, masses, potential.taichi_kind, potential.uses_charge, 1.0, 1.0, 1.0, inv_range)
            yield "the forces"

    def prepare_faster(self) -> None:
        pass

    def solve(self, pos: torch.Tensor, masses: torch.Tensor, potential: Potential,
              params: ForceParams) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Computes exact O(N^2) pairwise accelerations (open boundary: plain displacements, no images).
        Returns (ax, ay), each (N,), on pos.device.
        """
        N = len(pos)
        if N <= 1:
            return torch.zeros(N, device=self.device), torch.zeros(N, device=self.device)
        solve = self._solve_taichi if self.use_taichi else self._solve_torch
        ax, ay = solve(pos, masses, potential, params)
        if potential.crowded and self.crowding is not None:
            sigma = params.sigma
            crowding = self.crowding.update(own_tile_count(pos, sigma), sigma)
            ax, ay = ax / crowding, ay / crowding
        return ax, ay

    def _solve_taichi(self, pos, masses, potential, params):
        """One fused Taichi kernel (one thread per target, no N x N temporaries), launched via kernels.nbody_accel."""
        return nbody_accel(pos, masses, potential.taichi_kind, potential.uses_charge, potential.strength(params, len(pos)),
                           params.sigma, params.softening_length ** 2, 1.0 / params.force_range)

    def _solve_torch(self, pos, masses, potential, params):
        """
        Pure PyTorch reference (any torch device): target particles in row tiles against all sources.
        Self-interaction needs no masking: its displacement is exactly 0 and every force is finite there, so the self
        term contributes factor * 0 = 0.
        """
        N = len(pos)
        px = pos[:, 0]
        py = pos[:, 1]
        m = masses.to(pos.dtype)
        shape, sources = params.unit(), m * potential.strength(params, N)
        ax = torch.empty(N, device=pos.device, dtype=pos.dtype)
        ay = torch.empty(N, device=pos.device, dtype=pos.dtype)
        block = max(1, self.tile_elements // N)
        for i0 in range(0, N, block):
            i1 = min(N, i0 + block)
            # Displacements dx[i, j] = px[j] - px[i] for this tile of targets i
            dx = px[None, :] - px[i0:i1, None]
            dy = py[None, :] - py[i0:i1, None]
            d = torch.hypot(dx, dy)
            factor = potential.attraction(shape, d).div_(d.clamp_(min=1e-12)).mul_(sources[None, :])
            ax[i0:i1] = (factor * dx).sum(1)
            ay[i0:i1] = (factor * dy).sum(1)
        if potential.uses_charge:
            ax.mul_(m)
            ay.mul_(m)
        return ax, ay

    # ------------------------------------------------------------------ what the engine asks for

    def _solve_for(self, particles, law, orbits, dt=0.0):
        """(ax, ay) of every particle, and the orbit speeds of those who wait for them. dt: of the step it is for."""
        n = particles.num_active
        ax, ay = self.solve(particles.pos[:n], particles.masses[:n], law.potential, law.params)
        if self.pins:
            pull = self.pins.pull(particles.pos[:n], law.potential, law.params, law.potential.strength(law.params, n),
                                  particles.grid.cell_size, dt)
            if law.potential.uses_charge:
                pull = (a * particles.masses[:n] for a in pull)
            ax, ay = map(torch.add, (ax, ay), pull)
        if orbits:
            orbits.apply(turn_with(particles, lambda where: (ax[where], ay[where])), dt)
        return ax, ay

    def step(self, particles: ParticleStore, law: Law, push: Push, orbits: Orbits, window: ViewWindow | None, step: int,
             sorting: SortSchedule) -> torch.Tensor | None:
        """Those that have left the mesh may pull for a few steps more, because the wait would take a fifth of a frame."""
        n, dt = particles.num_active, push.dt
        ax, ay = self._pull = self._solve_for(particles, law, orbits, dt)
        pos, vel = particles.pos[:n], particles.vel[:n]
        with holding(pos, vel, particles.held_from):
            vel[:, 0] = (vel[:, 0] + (ax + push.uniform[0]) * dt) * push.damping
            vel[:, 1] = (vel[:, 1] + (ay + push.uniform[1]) * dt) * push.damping
            if push.tool is not NO_FORCE:
                apply_tool(pos, vel, push.tool, dt)
            pos.add_(vel, alpha=dt)
            if push.walls is not None:
                reflect(pos, vel, push.walls)
        particles.drop_outside_soon()
        return None

    def refresh(self, particles: ParticleStore, law: Law, dt: float, orbits: Orbits, need_field: bool) -> None:
        if orbits.due:
            self._solve_for(particles, law, orbits, dt)

    def apply_orbits(self, particles: ParticleStore, law: Law, orbits: Orbits) -> None:
        self._solve_for(particles, law, orbits)

    def pull_on(self, particles: ParticleStore, some: slice) -> tuple[torch.Tensor, torch.Tensor]:
        new = max(particles.num_active - len(self._pull[0]), 0)         # nothing has pulled on those yet
        ax, ay = (torch.nn.functional.pad(a, (0, new)) for a in self._pull)
        return ax[some], ay[some]

    def settle(self, particles: ParticleStore) -> None:
        particles.drop_outside()

    def remove_disk(self, particles: ParticleStore, x: float, y: float, radius: float, charged: bool) -> int:
        return particles.delete_disk(x, y, radius)

    # It keeps nothing from one step to the next, and builds nothing

    def rebuild(self, law: Law) -> None:
        pass

    def is_ready(self, law: Law) -> bool:
        return True

    def follow(self, law: Law) -> None:
        pass

    def prepare_potential(self, potential: Potential, params: ForceParams) -> bool:
        return True

    def changed(self) -> None:
        pass

    def is_current(self, particles: ParticleStore) -> bool:
        return False

    def added(self, particles: ParticleStore, start: int, end: int, was_current: bool) -> None:
        pass

    def release(self) -> None:
        pass
