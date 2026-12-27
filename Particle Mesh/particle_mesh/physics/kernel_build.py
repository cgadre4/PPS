"""
Building the field kernel of the PM solver in stages. On the 8192 mesh that takes 17 ms in all, too much for one frame, so
while a parameter is being dragged every frame does one stage (4 to 6 ms) and the solves go on with the old kernel.
"""
import torch

from particle_mesh.physics.potentials import PotentialsManager
from particle_mesh.physics.registry import ForceParams, Potential


class KernelBuild:
    """One kernel on its way. advance() does the next stage; `kernel` is the result, None until the last one is done."""

    def __init__(self, manager: PotentialsManager, potential: Potential, params: ForceParams, scale: float = 1.0,
                 max_gain: float | None = None):
        """params: for the strengths of the finished kernel as well. scale: a factor on top. max_gain: divide by the CIC
        window squared, at most by this much (PotentialsManager.deconvolve); None: do not."""
        self.potential, self.params, self.deconvolved = potential, params, max_gain is not None
        self.kernel: torch.Tensor | None = None
        self._stages = _stages(manager, potential, params, scale, max_gain)

    def advance(self) -> bool:
        """Do the next stage. Returns whether that was the last one."""
        if self.kernel is None:
            self.kernel = next(self._stages)
        return self.kernel is not None

    def finish(self) -> torch.Tensor:
        """Do all the stages that are left. Returns the kernel."""
        while not self.advance():
            pass
        return self.kernel


def _stages(manager, potential, params, scale, max_gain):
    """Yields None after each stage but the last, and then the kernel. Not a method: its frame would hold on to the
    KernelBuild, and one that is dropped halfway would keep its grids (0.5 GB at 8192^2) until Python looks for cycles."""
    half = manager.isolated_size // 2 + 1
    table = manager.radial_potential(potential, params)
    rows = torch.empty((half, half), device=manager.device)
    manager.sample_rows(table, rows, 0, half // 2)
    yield None
    manager.sample_rows(table, rows, half // 2, half)
    yield None
    kernel = manager.transform_columns(rows)
    del rows
    yield None
    kernel.mul_(scale)
    if max_gain is not None:
        manager.deconvolve(kernel, max_gain)
    yield kernel
