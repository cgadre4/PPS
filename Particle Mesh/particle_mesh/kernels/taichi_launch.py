"""
Launching Taichi kernels on PyTorch tensors.

Taichi 1.7.4 never lets go of the arguments a kernel was compiled with: each specialisation's syntax-tree context holds
the tensors of its first launch (kernel_impl.Kernel.materialize). Compiling on the real arrays therefore pinned one
potential, one spectrum and one key array for the life of the process: 1.1 GB on the 8192^2 mesh.
"""
from collections.abc import Callable, Sequence

import torch

_COMPILED = set()


def is_compiled(kernel: Callable, templates: tuple = ()) -> bool:
    """Whether compile_kernel has nothing left to do for this specialisation."""
    return (kernel, templates) in _COMPILED


def mark_compiled(kernel: Callable, templates: tuple = ()) -> None:
    """Whoever cannot start one the way that compile_kernel does has done it."""
    _COMPILED.add((kernel, templates))


def compile_kernel(kernel: Callable, arrays: Sequence[torch.Tensor], scalars: tuple = (),
                   templates: tuple = ()) -> None:
    """Compile this specialisation of a kernel, if it has not been yet, by launching it for zero elements on one-element
    arrays. Signature and arguments as in launch()."""
    if not is_compiled(kernel, templates):
        tiny = [torch.zeros((1,) * a.dim(), dtype=a.dtype, device=a.device) for a in arrays]
        kernel(*tiny, 0, *scalars, *templates)
        _COMPILED.add((kernel, templates))


def launch(kernel: Callable, arrays: Sequence[torch.Tensor], count: int, scalars: tuple = (),
           templates: tuple = ()) -> None:
    """Run kernel(*arrays, count, *scalars, *templates). It must do nothing for count 0, and `templates` must hold all of
    its ti.template() arguments."""
    compile_kernel(kernel, arrays, scalars, templates)
    kernel(*arrays, count, *scalars, *templates)
