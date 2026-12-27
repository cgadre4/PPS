import math
from collections.abc import Callable

import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels.interface import LJ_CORE
from particle_mesh.runtime.device import AsyncCounter

# Radial potential tables are integrated on this many samples per physics cell
_TABLE_SAMPLES_PER_CELL = 16
# Elements per chunk when sampling a radial table onto a grid (bounds the int64 index temporaries)
_SAMPLE_CHUNK = 1 << 22


def attraction(potential_type: str, params: dict, d: torch.Tensor) -> torch.Tensor:
    """
    Radial acceleration a(d) of a target towards a unit source at distance d (positive = pulled towards it): the
    direct N-body force law (nbody_solver, taichi_impl.nbody_accel_kernel), so the PM kernels built from it match
    N-body by construction. Plummer softening r = sqrt(d^2 + eps^2) and exponential force-range screening.
    Coulomb is gravity with the opposite sign (the gather multiplies by the target's own charge). Lennard-Jones keeps
    its force constant within LJ_CORE sigma; it is linear in epsilon.
    params: what engine._physics_params returns. There are no defaults, so that a forgotten one cannot go unnoticed.
    """
    eps2 = params['softening_length'] ** 2
    inv_range = 1.0 / params['force_range']
    r2 = d * d + eps2
    r = torch.sqrt(r2)
    screen = torch.exp(-r * inv_range)
    if potential_type in ('gravity', 'coulomb'):
        sign = 1.0 if potential_type == 'gravity' else -1.0
        return sign * params['G'] * screen * d / r2          # |a| = G * m / r: the 2D law
    if potential_type == 'harmonic':
        return params['spring_k'] * screen * d                # mean-field 1/N applied by the solver
    if potential_type == 'lennard_jones':
        sigma = params['sigma']
        rf = r.clamp(min=LJ_CORE * sigma)
        s6 = (sigma / rf) ** 6
        repulsion = 24.0 * params['epsilon'] / rf * (2.0 * s6 * s6 - s6)
        return -repulsion * screen * d / r
    raise ValueError(f"Unknown potential type: {potential_type}")


def unit_params(params: dict) -> dict:
    """params with G, spring_k and epsilon = 1: the shape of the force law, which the Fourier kernel is built from."""
    return {**params, 'G': 1.0, 'spring_k': 1.0, 'epsilon': 1.0}


def strength(potential_type: str, params: dict, count: int) -> float:
    """
    The scalar in front of the force law, applied to the gathered field: changing it needs no kernel rebuild. Harmonic
    springs use mean-field scaling (force per unit total mass, as in the N-body solver), hence 1 / count.
    """
    if potential_type in ('gravity', 'coulomb'):
        return params['G']
    if potential_type == 'harmonic':
        return params['spring_k'] / max(count, 1)
    return params['epsilon']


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
        """The held number, rounded, as of some recent poll(): what the panel shows."""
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

    def padded_axes(self, fn: Callable[[torch.Tensor], torch.Tensor]) -> torch.Tensor:
        """A separable factor on the padded (S, S//2 + 1) rfft2 layout: fn(frequency in cycles per cell) evaluated
        per axis (float64), then the outer product row (S, 1) x column (1, S//2 + 1) as a float32 grid."""
        s = self.isolated_size
        fy = fn(torch.fft.fftfreq(s, device=self.device, dtype=torch.float64)).to(torch.float32)
        fx = fn(torch.fft.rfftfreq(s, device=self.device, dtype=torch.float64)).to(torch.float32)
        return fy[:, None] * fx[None, :]

    def cic_deconvolution(self, max_gain: float = math.inf) -> torch.Tensor:
        """
        1 / W(k)^2 in the padded kernel's rfft2 layout, W = sinc^2(f_x) sinc^2(f_y) the Fourier transform of the CIC
        assignment (f in cycles per cell; torch.sinc is sin(pi f) / (pi f); bin m of the padded grid is f = m / S).
        The deposit and the gather each smooth the field by W, so dividing the kernel by W^2 undoes both (Hockney &
        Eastwood; Gadget's PM does the same). Gain 1 at k = 0, (pi/2)^4 ~ 6.1 at the Nyquist frequency of one
        axis, ~37 at the corner; clamped to max_gain. Not cached: it is only needed while the kernel is rebuilt.
        """
        return self.padded_axes(lambda f: torch.sinc(f).pow(-4)).clamp_(max=max_gain)

    def _offsets(self, n):
        """Signed offsets of the cells of a padded FFT axis of n cells from cell 0 (i > n/2 wraps to i - n, the
        negative offsets of the circular convolution), in world units."""
        i = torch.arange(n, device=self.device, dtype=torch.float32)
        return torch.where(i > n / 2.0, i - n, i) * self.cell_size

    def _radial_potential(self, potential_type, params, r_max):
        """
        V(d) = -integral_d^r_max a(s) ds on a fine radial table (float64 on the CPU, trapezoid rule), so that
        a = -dV/dd reproduces the N-body force law. V is zero at r_max: large constant offsets would cost float32
        precision in phi. Returns (float32 table on the device, sample spacing).
        """
        h = self.cell_size / _TABLE_SAMPLES_PER_CELL
        d = torch.arange(int(math.ceil(r_max / h)) + 2, dtype=torch.float64) * h
        a = attraction(potential_type, params, d)
        cum = torch.cat([torch.zeros(1, dtype=torch.float64), torch.cumsum((a[1:] + a[:-1]) * (0.5 * h), 0)])
        return (cum - cum[-1]).to(device=self.device, dtype=torch.float32), h

    def _sample_rows(self, table, spacing, dy, dx_squared):
        """The radial table, linearly interpolated at the distance of every cell of the rows dy: (len(dy), S)."""
        u = torch.sqrt(dy[:, None] ** 2 + dx_squared).div_(spacing)
        i0 = u.floor()
        frac = u.sub_(i0)
        i0 = i0.long()
        v0 = table[i0]
        return v0.add_(table[i0 + 1].sub_(v0).mul_(frac))

    def _sampled_kernel(self, potential_type, params):
        """
        rfft2 of the radial potential V, sampled at the signed-offset distance of every cell of the (S, S) grid from cell
        (0, 0), as real float32. V is even along both axes (V[i] = V[S - i]), and so the transform along each of them is
        real and even again. Hence only the rows 0..S/2 are sampled, only real parts are kept (half the kernel's memory,
        and a real x complex multiply per step), and the other half of the result is a mirror image. In chunks, which
        also bounds the memory: 0.9 GB instead of the 3.2 of one rfft2 at S = 16384, and 13 ms instead of 20.
        """
        s = self.isolated_size
        half = s // 2 + 1
        offsets = self._offsets(s)
        dy, dx_squared = offsets[:half], offsets[None, :] ** 2
        table, spacing = self._radial_potential(potential_type, params, self.cell_size * math.hypot(s / 2, s / 2))
        chunk = max(1, _SAMPLE_CHUNK // s)
        along_x = torch.empty((half, half), device=self.device)             # (y, kx)
        for j in range(0, half, chunk):
            samples = self._sample_rows(table, spacing, dy[j:j + chunk], dx_squared)
            along_x[j:j + chunk] = torch.fft.rfft(samples, dim=1).real
        kernel = torch.empty((s, half), device=self.device)                 # (ky, kx)
        for i in range(0, half, chunk):
            columns = along_x[:, i:i + chunk].t()
            columns = torch.cat((columns, columns[:, 1:-1].flip(1)), dim=1)
            columns = torch.fft.rfft(columns, dim=1).real.t()
            kernel[:half, i:i + chunk] = columns
            kernel[half:, i:i + chunk] = columns[1:-1].flip(0)
        return kernel

    def get_fourier_kernel(self, potential_type: str, params: dict) -> torch.Tensor:
        """
        The 2D Fourier-space interaction kernel K_k for the selected potential, per unit source mass per cell: the
        real-space potential of the N-body force law (attraction()) sampled on the zero-padded square (S, S) grid
        (S = isolated_size) and FFT'd, in rfft2 layout (S, S//2 + 1), real float32. Free-space convolution (Hockney &
        Eastwood): no k = 0 removal, the full sum is the physics.

        potential_type: 'gravity', 'lennard_jones', 'harmonic', 'coulomb'
        params: dict containing sliders (G, epsilon, sigma, spring_k, force_range, softening_length);
                force_range = inf means no screening.
        """
        if potential_type not in ('gravity', 'coulomb', 'harmonic', 'lennard_jones'):
            raise ValueError(f"Unknown potential type: {potential_type}")
        return self._sampled_kernel(potential_type, params)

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
