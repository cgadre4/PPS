"""
When the particles are sorted: see particles.ParticleStore.begin_sort.
"""
import math
from typing import Protocol

from particle_mesh.physics.particles import ParticleStore

# Steps between clean-ups of particles that left the mesh, when no sort does it (SORT_INTERVAL 0)
PARKED_CLEANUP_INTERVAL = 50
# From this many particles on, SORT_INTERVAL_GAS pays: gas looks at a second grid, so the order counts for more
SORT_GAS_FROM = 50_000_000


class DensityStamp(Protocol):
    """What a sort needs of the solver that keeps a density of the particles."""
    def density_is_current(self, particles: ParticleStore) -> bool: ...
    def stamp_density(self, particles: ParticleStore) -> None: ...


class SortSchedule:
    """When the particles are sorted, so that the deposit and the gather hit the memory coherently."""

    def __init__(self, interval: int, gas_interval: int = 0):
        self.interval = interval        # steps from one sort to the next; 0: never
        self.gas_interval = gas_interval        # the same for SORT_GAS_FROM particles and more that are a gas; 0: no other
        self.last = 0                   # the step in which the last sort began; -inf: never were they, on this mesh

    def interval_for(self, count: int, gas: bool) -> int:
        """Steps from one sort to the next, for so many particles. gas: whether they are one that
        Pressure.wants_order."""
        return min(self.interval, self.gas_interval) if gas and self.gas_interval and count >= SORT_GAS_FROM else self.interval

    def tidy(self, particles: ParticleStore, step: int, orbits_wait: bool, solver: DensityStamp, gas: bool = False) -> None:
        """Sort when it is due, or at least drop the particles that have left the mesh. Never while new disks still wait for
        their orbit speeds (orbits_wait), because those are stored as index ranges. Call it once per step. solver: whose
        density stays valid, as the order does not matter to it. gas: see interval_for."""
        if orbits_wait:
            return
        if self.interval > 0:
            if particles.sorting:
                self._finish(particles, solver)
            elif step - self.last >= self.interval_for(particles.num_active, gas):
                # The first sort on another mesh is worth waiting for: the order is of no use at all until then. Any
                # other one is spread over two steps or more, half of its work in each, and never waits
                first = self.last == -math.inf
                self.last = step
                particles.begin_sort()
                if first or not particles.kernels.fused:
                    self._finish(particles, solver, wait=True)
        elif step % PARKED_CLEANUP_INTERVAL == 0 and particles.live_count < particles.num_active:
            particles.drop_parked()

    @staticmethod
    def _finish(particles, solver, wait=False):
        density_is_current = solver.density_is_current(particles)
        if particles.finish_sort(wait) and density_is_current:
            solver.stamp_density(particles)

    def soon(self, step: int) -> None:
        """The particles are not in the order of the last sort any more: begin another one in the next step."""
        self.last = min(self.last, step - self.interval)

    def restart(self, step: int) -> None:
        """They are in order now."""
        self.last = step

    def forget_order(self) -> None:
        """Their tiles are different ones now."""
        self.last = -math.inf
