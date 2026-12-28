import torch

from particle_mesh.kernels import nbody_accel
from particle_mesh.physics.potentials import Crowding
from particle_mesh.physics.registry import POTENTIALS, ForceParams, Potential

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
    has_field = False       # see ParticleMeshSolver
    has_gas = False

    def __init__(self, device: torch.device, crowding: Crowding | None = None, tile_elements: int = TILE_ELEMENTS,
                 use_taichi: bool = True):
        """crowding: potentials.Crowding, which the forces of crowded potentials are divided by; None: the plain pair law."""
        self.device = device
        self.crowding = crowding
        self.tile_elements = tile_elements
        # Fused Taichi kernel (AUDIT §8 F36) unless disabled; the tiled torch path is the fallback/reference
        self.use_taichi = use_taichi

    def warm_up(self) -> None:
        """Compile the kernel for every potential, with and without screening."""
        if self.use_taichi:
            pos, masses = torch.zeros((1, 2), device=self.device), torch.ones(1, dtype=torch.int8, device=self.device)
            for potential in POTENTIALS.values():
                for inv_range in (0.0, 1.0):
                    nbody_accel(pos, masses, potential.taichi_kind, potential.uses_charge, 1.0, 1.0, 1.0, inv_range)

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
