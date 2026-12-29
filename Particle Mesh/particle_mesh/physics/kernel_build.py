"""
Building the field kernel of the PM solver in stages. On the 8192 mesh that takes 17 ms in all, too much for one frame, so
while a parameter is being dragged, or another force has been chosen, every frame does one stage (2 to 3 ms) and the solves
go on with the old kernel.
"""
import torch

from particle_mesh.physics.potentials import PotentialsManager
from particle_mesh.physics.registry import ForceParams, Potential

STAGES = 7              # calls of KernelBuild.advance


class KernelBuild:
    """One kernel on its way. advance() does the next stage; `kernel` is the result, None until the last one is done."""

    def __init__(self, manager: PotentialsManager, potential: Potential, params: ForceParams, scale: float = 1.0,
                 max_gain: float | None = None):
        """params: for the strengths of the finished kernel as well. scale: a factor on top. max_gain: divide by the CIC
        window squared, at most by this much (PotentialsManager.deconvolve); None: do not."""
        self.potential, self.params, self.deconvolved = potential, params, max_gain is not None
        self.kernel: torch.Tensor | None = None
        self._stages = _stages(manager, potential, params, scale, max_gain)

    def is_for(self, potential: Potential, params: ForceParams, deconvolved: bool) -> bool:
        """Whether it makes the kernel of this force law, in its present shape."""
        return (self.potential.key, self.params, self.deconvolved) == (potential.key, potential.shape(params), deconvolved)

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


RESERVE_IF_FREE = 8 << 30       # bytes


def reserve_memory(manager: PotentialsManager) -> None:
    """Makes torch ask the driver for the memory of a build now (1.5 GB for the 8192 mesh), and keep it: otherwise the first
    change of the force makes a frame 10 ms longer. Only on CUDA, and only if plenty is free."""
    if manager.device.type != "cuda" or torch.cuda.mem_get_info(manager.device)[0] < RESERVE_IF_FREE:
        return
    size, half = manager.isolated_size, manager.isolated_size // 2 + 1
    # The finished kernel and the rows it is made from: those of a build, and once more, because a second one may begin while
    # the convolution still has the first
    blocks = [torch.empty((rows, half), device=manager.device) for rows in (size, half, size, half)]
    del blocks


def _stages(manager, potential, params, scale, max_gain):
    """Yields None after each stage but the last, and then the kernel. Not a method: its frame would hold on to the
    KernelBuild, and one that is dropped halfway would keep its grids (0.5 GB at 8192^2) until Python looks for cycles."""
    size = manager.isolated_size
    half = size // 2 + 1
    table = manager.radial_potential(potential, params)         # takes the CPU as long as many rows take the GPU
    rows = torch.empty((half, half), device=manager.device)
    for start, end in ((0, half // 6), (half // 6, half * 2 // 3), (half * 2 // 3, half)):
        manager.sample_rows(table, rows, start, end)
        yield None
    kernel = torch.empty((size, half), device=manager.device)   # (ky, kx)
    for start, end in ((0, half // 2), (half // 2, half)):
        manager.transform_columns(rows, kernel, start, end)
        yield None
    del rows
    kernel.mul_(scale)
    if max_gain is not None:
        manager.deconvolve(kernel, max_gain)
    yield None
    yield kernel                # by itself, because the convolution makes a copy of its own in this frame
