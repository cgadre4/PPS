import math

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.physics.registry import ForceParams, Potential
from particle_mesh.runtime.device import AsyncCounter, host_buffer

# Radial potential tables are integrated on this many samples per physics cell
_TABLE_SAMPLES_PER_CELL = 16
# Elements per chunk of the work on a whole kernel (bounds the temporaries, int64 indices among them)
_SAMPLE_CHUNK = 1 << 22


class Crowding:
    """
    How many other particles share a particle's sigma-sized tile, on average and at least 1: the largest value since the
    last reset. Dense Lennard-Jones scenes divide their force by it, because hundreds of particles within one sigma would
    otherwise blow each other off the mesh. The value is held while the scene spreads out: following the density down
    would let the force grow again and lose particles after all. Never waits for the GPU.
    """

    def __init__(self, device: torch.device):
        self._tile = None               # side of the tiles _held was measured with
        self._held = torch.ones((), device=device)
        self._rounded = torch.ones(1, dtype=torch.int32, device=device)
        self._seen = AsyncCounter(self._rounded)

    @property
    def value(self) -> int:
        """The held number, rounded, as of some recent poll(): what the user is told."""
        return max(1, self._seen.value)

    def update(self, own: torch.Tensor, tile: float) -> torch.Tensor:
        """own: 0-dim tensor, the average number of particles in a particle's own tile, itself included; 0 if there are
        no particles, which starts again from 1. tile: the side of the tiles, sigma or what the mesh allows. Another one
        starts again as well: counts of larger tiles say nothing about these. Returns the held value, 0-dim."""
        if tile != self._tile:
            self._tile = tile
            self._held = torch.ones_like(self._held)
        self._held = torch.maximum(self._held, own - 1.0).masked_fill_(own == 0, 1.0)
        self._rounded.copy_(self._held.round())
        return self._held

    def reset(self) -> None:
        self._tile = None
        self._held = torch.ones_like(self._held)
        self._rounded.fill_(1)
        self._seen.reset()

    def save(self) -> tuple[float | None, torch.Tensor, int]:
        """Its state, for restore()."""
        return self._tile, self._held, self._seen.value         # update() replaces _held and never writes to it

    def restore(self, saved: tuple[float | None, torch.Tensor, int]) -> None:
        self._tile, self._held, seen = saved
        self._rounded.copy_(self._held.round())
        self._seen.reset(seen)

    def poll(self) -> None:
        """Call once per step: lets `value` follow the held one, without a sync."""
        self._seen.poll()


class PotentialsManager:
    def __init__(self, grid: GridSpec, device: torch.device):
        """grid: the mesh (geometry.GridSpec)."""
        self.cell_size = grid.cell_size
        self.device = device
        # The boundary is open (no periodic images): every field solve zero-pads the grid to one square S x S FFT,
        # S = 2 * max(W, H), so every pair offset inside the mesh maps to a unique kernel cell and the kernel
        # reaches equally far along both axes (Hockney & Eastwood's free-space convolution).
        self.isolated_size = grid.isolated_size

    def deconvolve(self, kernel: torch.Tensor, max_gain: float = math.inf) -> None:
        """
        Multiply a kernel, in place, by 1 / W(k)^2, W = sinc^2(f_x) sinc^2(f_y) the Fourier transform of the CIC
        assignment (f in cycles per cell; torch.sinc is sin(pi f) / (pi f); bin m of the padded grid is f = m / S).
        The deposit and the gather each smooth the field by W, so dividing the kernel by W^2 undoes both (Hockney &
        Eastwood; Gadget's PM does the same). Gain 1 at k = 0, (pi/2)^4 ~ 6.1 at the Nyquist frequency of one
        axis, ~37 at the corner; clamped to max_gain.
        """
        s = self.isolated_size
        fy, fx = (torch.sinc(f(s, device=self.device, dtype=torch.float64)).pow(-4).to(torch.float32)
                  for f in (torch.fft.fftfreq, torch.fft.rfftfreq))
        rows = max(1, _SAMPLE_CHUNK // s)
        for part, factor in zip(kernel.split(rows), fy.split(rows), strict=True):
            part.mul_((factor[:, None] * fx).clamp_(max=max_gain))

    def _offsets(self, n):
        """Signed offsets of the cells of a padded FFT axis of n cells from cell 0 (i > n/2 wraps to i - n, the
        negative offsets of the circular convolution), in world units."""
        i = torch.arange(n, device=self.device, dtype=torch.float32)
        return torch.where(i > n / 2.0, i - n, i) * self.cell_size

    def radial_potential(self, potential: Potential, params: ForceParams) -> tuple[torch.Tensor, float]:
        """
        V(d) = -integral_d^r_max a(s) ds on a fine radial table that covers the padded grid (float64, trapezoid rule), so
        that a = -dV/dd reproduces the N-body force law. V is zero at r_max: large constant offsets would cost float32
        precision in phi. Returns (float32 table on the device, sample spacing). Summed on the CPU, 1 to 2 ms, because
        cumsum on CUDA rounds differently every time, and uploaded from pinned memory, which does not wait for the GPU.
        """
        h = self.cell_size / _TABLE_SAMPLES_PER_CELL
        r_max = self.cell_size * math.hypot(self.isolated_size / 2, self.isolated_size / 2)
        d = torch.arange(int(math.ceil(r_max / h)) + 2, dtype=torch.float64) * h
        a = potential.attraction(params, d)
        cum = torch.nn.functional.pad(torch.cumsum((a[1:] + a[:-1]) * (0.5 * h), 0), (1, 0))
        table = host_buffer(len(cum), torch.float32).copy_(cum - cum[-1])
        return table.to(self.device, non_blocking=self.device.type == "cuda"), h

    def _interpolate(self, table, dy, dx_squared):
        """The radial table, linearly interpolated at the distance of every cell of the rows dy: (len(dy), S)."""
        values, spacing = table
        u = torch.sqrt(dy[:, None] ** 2 + dx_squared).div_(spacing)
        i0 = u.floor()
        frac = u.sub_(i0)
        i0 = i0.long()
        v0 = values[i0]
        return v0.add_(values[i0 + 1].sub_(v0).mul_(frac))

    # The kernel in Fourier space, per unit source mass per cell: rfft2 of the real-space potential V of the force law
    # (Potential.attraction), sampled at the signed-offset distance of every cell of the padded (S, S) grid
    # (S = isolated_size) from cell (0, 0). Layout (S, S//2 + 1), real float32. Free-space convolution (Hockney &
    # Eastwood): no k = 0 removal, the full sum is the physics.
    #
    # V is even along both axes (V[i] = V[S - i]), and so the transform along each of them is real and even again. Hence
    # only the rows 0..S/2 are sampled, only real parts are kept (half the kernel's memory, and a real x complex multiply
    # per step), and the other half of the result is a mirror image. In chunks, which also bounds the memory: 0.9 GB
    # instead of the 3.2 of one rfft2 at S = 16384, and 13 ms instead of 20.

    def sample_rows(self, table: tuple[torch.Tensor, float], along_x: torch.Tensor, start: int, end: int) -> None:
        """Rows start:end of the sampled grid, transformed along x, into the (S//2 + 1, S//2 + 1) grid along_x. table: of
        radial_potential."""
        offsets = self._offsets(self.isolated_size)
        dx_squared = offsets[None, :] ** 2
        chunk = max(1, _SAMPLE_CHUNK // self.isolated_size)
        for j in range(start, end, chunk):
            stop = min(j + chunk, end)
            along_x[j:stop] = torch.fft.rfft(self._interpolate(table, offsets[j:stop], dx_squared), dim=1).real

    def transform_columns(self, along_x: torch.Tensor) -> torch.Tensor:
        """The kernel from all the rows of sample_rows."""
        s = self.isolated_size
        half = s // 2 + 1
        chunk = max(1, _SAMPLE_CHUNK // s)
        kernel = torch.empty((s, half), device=self.device)                 # (ky, kx)
        for i in range(0, half, chunk):
            columns = along_x[:, i:i + chunk].t()
            columns = torch.cat((columns, columns[:, 1:-1].flip(1)), dim=1)
            columns = torch.fft.rfft(columns, dim=1).real.t()
            kernel[:half, i:i + chunk] = columns
            kernel[half:, i:i + chunk] = columns[1:-1].flip(0)
        return kernel

    def get_uniform_gravity_forces(self, magnitude: float, angle_deg: float) -> tuple[float, float]:
        """
        Computes uniform background gravity vector.

        magnitude: acceleration rate
        angle_deg: direction in degrees (0 = right, 90 = up, 180 = left, 270 = down)
        """
        angle_rad = math.radians(angle_deg)
        gx = magnitude * math.cos(angle_rad)
        gy = magnitude * math.sin(angle_rad)
        return gx, gy
