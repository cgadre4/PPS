"""
The field solve's free-space convolution: phi = kernel * density on an open mesh (Hockney & Eastwood's zero-padded FFT).

Every implementation takes the density in a row-padded (H, S) buffer whose columns >= W are zero, S = 2 * max(W, H), and
returns a new contiguous (H, S) buffer of which only the columns < W are meaningful (the rest is circular-convolution
garbage; cropping it would cost a copy, and Taichi kernels need the contiguous base tensor anyway). All transforms are
unnormalised: the caller folds 1 / S^2 into the kernel.
"""
from typing import Protocol

import torch


class Convolution(Protocol):
    """The interface of a field convolution (documentation; the implementations are duck-typed)."""
    name: str

    def set_kernel(self, kernel):
        """kernel: real float32 (S, S // 2 + 1) in rfft2 layout, even in ky. The caller may free it afterwards."""

    def solve(self, row_pad):
        """(H, S) float32 density, columns >= W zero -> new (H, S) float32; only the columns < W are meaningful."""

    def warm_up(self):
        """Do the expensive one-time work now (kernel compilation) rather than in the first solve."""


class TorchConvolution:
    """
    Pure PyTorch, any device and mesh size. The column transforms run over a transposed, contiguous (M, S) buffer:
    1.3 of 9.5 ms faster at 8192^2 on an RTX 5090 than transforming along dim 0 of a row-major one, because the
    kernel multiply then walks both operands in memory order. It also lowers the peak memory by about 1 GB.
    """
    name = "torch"

    def __init__(self, grid_w, grid_h):
        self._grid_h = grid_h
        self._size = 2 * max(grid_w, grid_h)
        self._kernel = None        # (M, S), transposed like the columns
        self._columns = None       # (M, S) complex64; the padding [:, H:] is never written, so it stays zero

    def set_kernel(self, kernel):
        self._kernel = kernel.t().contiguous()

    def solve(self, row_pad):
        h, s = self._grid_h, self._size
        if self._columns is None:
            self._columns = torch.zeros((s // 2 + 1, s), dtype=torch.complex64, device=row_pad.device)
        self._columns[:, :h].copy_(torch.fft.rfft(row_pad, dim=1).t())
        spectrum = torch.fft.fft(self._columns, dim=1).mul_(self._kernel)
        rows = torch.fft.ifft(spectrum, dim=1, norm="forward")[:, :h].t()
        del spectrum
        return torch.fft.irfft(rows, n=s, dim=1, norm="forward")

    def warm_up(self):
        pass


def make_convolution(grid_w, grid_h, device, choice="auto"):
    """The field convolution for this mesh and device."""
    return TorchConvolution(grid_w, grid_h)
