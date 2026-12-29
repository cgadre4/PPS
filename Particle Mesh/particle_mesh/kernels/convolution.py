"""
The field solve's free-space convolution: phi = kernel * density on an open mesh (Hockney & Eastwood's zero-padded FFT).

Every implementation takes the density in a row-padded (H, S) buffer whose columns >= W are zero, S = 2 * max(W, H), and
returns a new contiguous (H, S) buffer of which only the columns < W are meaningful (the rest is circular-convolution
garbage or was never written; cropping it would cost a copy, and Taichi kernels need the contiguous base tensor anyway).
All transforms are unnormalised: the caller folds 1 / S^2 into the kernel.
"""
from typing import Protocol

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels import taichi_fft
from particle_mesh.kernels.taichi_launch import compile_kernel, is_compiled, launch
from particle_mesh.runtime.device import taichi_shares_memory


class Convolution(Protocol):
    """The interface of a field convolution (test_protocols.py checks the implementations)."""
    name: str

    def set_kernel(self, kernel: torch.Tensor) -> None:
        """kernel: real float32 (S, S // 2 + 1) in rfft2 layout, even in ky. The caller may free it afterwards."""

    def solve(self, row_pad: torch.Tensor) -> torch.Tensor:
        """(H, S) float32 density, columns >= W zero -> new (H, S) float32; only the columns < W are meaningful."""

    def warm_up(self) -> None:
        """Do the expensive one-time work now (kernel compilation) rather than in the first solve."""


class TorchConvolution:
    """
    Pure PyTorch, any device and mesh size. The column transforms run over a transposed, contiguous (M, S) buffer:
    1.3 of 9.5 ms faster at 8192^2 on an RTX 5090 than transforming along dim 0 of a row-major one, because the
    kernel multiply then walks both operands in memory order. It also lowers the peak memory by about 1 GB.
    """
    name = "torch"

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

    def warm_up(self) -> None:
        pass


class TaichiConvolution:
    """
    8192 x 8192 mesh on CUDA only: torch transforms the rows, one fused Taichi kernel does the whole column half
    (taichi_fft.column_conv), so the padded columns are never stored, and another one transforms the rows back
    (inverse_rows). The spectrum buffer is half the size of TorchConvolution's, and the results agree to float32 rounding.
    """
    name = "taichi"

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

    def warm_up(self) -> None:
        """Compile both kernels."""
        columns = self._columns.view(torch.int64)
        if not is_compiled(taichi_fft.column_conv):
            print("[Kernels] Preparing the FFT kernel (about 25 s the first time on this machine)", flush=True)
            compile_kernel(taichi_fft.column_conv, (columns, torch.zeros((1, 1, 1), device=columns.device), columns,
                                                    self._twiddles))
        compile_kernel(taichi_fft.inverse_rows, (columns, columns, self._twiddles))


def make_convolution(grid: GridSpec, device: torch.device, choice: str = "auto") -> Convolution:
    """choice (simulation.FFT_KERNEL): "auto" (the Taichi kernel where it runs, else torch) | "torch" | "taichi"."""
    choice = (choice or "auto").lower()
    if choice not in ("auto", "torch", "taichi"):
        raise ValueError(f'Unknown FFT_KERNEL {choice!r}: use "auto", "torch" or "taichi"')
    supported = TaichiConvolution.supports(grid, device)
    if choice == "taichi" and not supported:
        n = taichi_fft.ROWS
        raise ValueError(f'FFT_KERNEL "taichi" needs a {n} x {n} mesh with torch and Taichi both on CUDA, not '
                         f'{grid.width} x {grid.height} on {device}. Use "auto".')
    if supported and choice != "torch":
        return TaichiConvolution(device)
    return TorchConvolution(grid)
