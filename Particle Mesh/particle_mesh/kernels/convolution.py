"""
The field solve's free-space convolution: phi = kernel * density on an open mesh (Hockney & Eastwood's zero-padded FFT).

Every implementation takes the density in a row-padded (H, S) buffer whose columns >= W are zero, S = 2 * max(W, H), and
returns a new contiguous (H, S) buffer of which only the columns < W are meaningful (the rest is circular-convolution
garbage or was never written; cropping it would cost a copy, and Taichi kernels need the contiguous base tensor anyway).
All transforms are unnormalised: the caller folds 1 / S^2 into the kernel.
"""
import math
from collections.abc import Iterator
from typing import Protocol

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels import taichi_fft
from particle_mesh.kernels.taichi_launch import compile_kernel, is_compiled, launch
from particle_mesh.runtime.device import taichi_shares_memory

# From this many particles on, TaichiConvolution4096 is worth its kernel: with fewer the GPU is not what a frame waits for
COLUMNS_FROM = 8_000_000


class Convolution(Protocol):
    """The interface of a field convolution (test_protocols.py checks the implementations)."""
    name: str
    faster_from: float              # from this many particles on, prepare_faster() pays; inf: there is nothing to prepare

    def set_kernel(self, kernel: torch.Tensor) -> None:
        """kernel: real float32 (S, S // 2 + 1) in rfft2 layout, even in ky. The caller may free it afterwards."""

    def solve(self, row_pad: torch.Tensor) -> torch.Tensor:
        """(H, S) float32 density, columns >= W zero -> new (H, S) float32; only the columns < W are meaningful."""

    def warm_up(self) -> Iterator[str]:
        """Do the expensive one-time work (kernel compilation) before a solve needs it: a part for each item, whose name it
        is. solve() works after the first one."""

    def prepare_faster(self) -> None:
        """Get a faster way to solve, which takes seconds. If that fails, the present one stays."""


class TorchConvolution:
    """
    Pure PyTorch, any device and mesh size. The column transforms run over a transposed, contiguous (M, S) buffer:
    1.3 of 9.5 ms faster at 8192^2 on an RTX 5090 than transforming along dim 0 of a row-major one, because the
    kernel multiply then walks both operands in memory order. It also lowers the peak memory by about 1 GB.
    """
    name = "torch"
    faster_from = math.inf

    def __init__(self, grid: GridSpec):
        self._grid_h = grid.height
        self._size = grid.isolated_size
        self._kernel = None        # (M, S), transposed like the columns
        self._columns = None       # (M, S) complex64; the padding [:, H:] is never written, so it stays zero

    def set_kernel(self, kernel: torch.Tensor) -> None:
        self._kernel = kernel.t().contiguous()

    def solve(self, row_pad: torch.Tensor) -> torch.Tensor:
        h, s = self._grid_h, self._size
        if self._columns is None:
            self._columns = torch.zeros((s // 2 + 1, s), dtype=torch.complex64, device=row_pad.device)
        self._columns[:, :h].copy_(torch.fft.rfft(row_pad, dim=1).t())
        spectrum = torch.fft.fft(self._columns, dim=1).mul_(self._kernel)
        rows = torch.fft.ifft(spectrum, dim=1, norm="forward")[:, :h].t()
        del spectrum
        return torch.fft.irfft(rows, n=s, dim=1, norm="forward")

    def warm_up(self) -> Iterator[str]:
        return iter(())

    def prepare_faster(self) -> None:
        pass


class TaichiConvolution4096(TorchConvolution):
    """
    4096 x 4096 mesh on CUDA: torch's way, until prepare_faster() has loaded a Taichi kernel for the columns
    (taichi_fft.column_conv_4096). That takes about 15 s once per machine, so it is not part of warm_up().
    """

    def __init__(self, grid: GridSpec, device: torch.device, faster_from: float = COLUMNS_FROM):
        super().__init__(grid)
        self._from, self._device = faster_from, device
        self._twiddles = None           # these make it the faster way
        if is_compiled(taichi_fft.column_conv_4096):
            self._twiddles = taichi_fft.twiddles(device)

    @staticmethod
    def supports(grid: GridSpec, device: torch.device) -> bool:
        return grid.width == grid.height == taichi_fft.POINTS and device.type == "cuda" and taichi_shares_memory(device)

    @property
    def name(self) -> str:
        return "torch" if self._twiddles is None else "taichi"

    @property
    def faster_from(self) -> float:
        return self._from if self._twiddles is None else math.inf

    def set_kernel(self, kernel: torch.Tensor) -> None:
        if self._twiddles is None:
            super().set_kernel(kernel)
        else:
            self._kernel = taichi_fft.thread_kernel(kernel)

    def solve(self, row_pad: torch.Tensor) -> torch.Tensor:
        if self._twiddles is None:
            return super().solve(row_pad)
        rows = torch.fft.rfft(row_pad, dim=1)
        if self._columns is None:
            self._columns = torch.zeros((rows.shape[1], self._grid_h), dtype=torch.complex64, device=row_pad.device)
        launch(taichi_fft.column_conv_4096, (rows.view(torch.int64), self._kernel, self._columns.view(torch.int64),
                                             self._twiddles), rows.shape[1])
        del rows
        return torch.fft.irfft(self._columns.t(), n=self._size, dim=1, norm="forward")

    def prepare_faster(self) -> None:
        if self._twiddles is not None:
            return
        self._from = math.inf           # not again, if it fails
        columns, twiddles = torch.zeros((1, 1), dtype=torch.int64, device=self._device), taichi_fft.twiddles(self._device)
        compile_kernel(taichi_fft.column_conv_4096, (columns, torch.zeros((1, 1, 1), device=self._device), columns, twiddles))
        self._columns = None            # either way makes its own, and this one may take the memory that is missing below
        kernel = None if self._kernel is None else taichi_fft.thread_kernel(self._kernel.t())
        self._kernel, self._twiddles = kernel, twiddles                 # both or none: see above


class TaichiConvolution:
    """
    8192 x 8192 mesh on CUDA only: torch transforms the rows, one fused Taichi kernel does the whole column half
    (taichi_fft.column_conv), so the padded columns are never stored, and another one transforms the rows back
    (inverse_rows). The spectrum buffer is half the size of TorchConvolution's, and the results agree to float32 rounding.
    """
    name = "taichi"
    faster_from = math.inf

    def __init__(self, device: torch.device):
        self._size = taichi_fft.SIZE
        self._cols = taichi_fft.SIZE // 2 + 1
        self._kernel = None        # (M, 4, 4096) float32, in the kernel's thread order
        self._columns = torch.zeros((self._cols, taichi_fft.ROWS), dtype=torch.complex64, device=device)
        self._twiddles = taichi_fft.twiddles(device)

    @staticmethod
    def supports(grid: GridSpec, device: torch.device) -> bool:
        """The kernel is written for one size, and Taichi has to see torch's memory on the same GPU."""
        return (grid.width == grid.height == taichi_fft.ROWS and device.type == "cuda"
                and taichi_shares_memory(device))

    def set_kernel(self, kernel: torch.Tensor) -> None:
        self._kernel = taichi_fft.thread_kernel(kernel)

    def solve(self, row_pad: torch.Tensor) -> torch.Tensor:
        rows = torch.fft.rfft(row_pad, dim=1)
        launch(taichi_fft.column_conv, (rows.view(torch.int64), self._kernel, self._columns.view(torch.int64),
                                        self._twiddles), self._cols)
        del rows
        if not self.inverse_ready:
            return torch.fft.irfft(self._columns.t(), n=self._size, dim=1, norm="forward")
        phi = torch.empty((taichi_fft.ROWS, self._size), device=row_pad.device)
        launch(taichi_fft.inverse_rows, (self._columns.view(torch.int64), phi.view(torch.int64), self._twiddles), len(phi))
        return phi

    @property
    def inverse_ready(self) -> bool:
        """Whether inverse_rows has been loaded. Until then torch transforms the rows back: 0.4 ms slower, but it is there."""
        return is_compiled(taichi_fft.inverse_rows)

    def warm_up(self) -> Iterator[str]:
        """The rows go back with torch until the second part is done."""
        columns = self._columns.view(torch.int64)
        if not is_compiled(taichi_fft.column_conv):
            print("[Kernels] Preparing the FFT kernel (about 25 s the first time on this machine)", flush=True)
            compile_kernel(taichi_fft.column_conv, (columns, torch.zeros((1, 1, 1), device=columns.device), columns,
                                                    self._twiddles))
        yield "the columns of the field"
        compile_kernel(taichi_fft.inverse_rows, (columns, columns, self._twiddles))
        yield "the rows of the field"

    def prepare_faster(self) -> None:
        pass


def make_convolution(grid: GridSpec, device: torch.device, choice: str = "auto") -> Convolution:
    """choice (simulation.FFT_KERNEL): "auto" (the Taichi kernels where they run and pay, else torch) | "torch" | "taichi"."""
    choice = (choice or "auto").lower()
    if choice not in ("auto", "torch", "taichi"):
        raise ValueError(f'Unknown FFT_KERNEL {choice!r}: use "auto", "torch" or "taichi"')
    large, medium = TaichiConvolution.supports(grid, device), TaichiConvolution4096.supports(grid, device)
    if choice == "taichi" and not (large or medium):
        raise ValueError(f'FFT_KERNEL "taichi" needs a mesh of 8192 x 8192 or 4096 x 4096 with torch and Taichi both on CUDA, '
                         f'not {grid.width} x {grid.height} on {device}. Use "auto".')
    if large and choice != "torch":
        return TaichiConvolution(device)
    if medium and choice != "torch":
        return TaichiConvolution4096(grid, device, 0 if choice == "taichi" else COLUMNS_FROM)
    return TorchConvolution(grid)
