import torch
import math

from particle_mesh.physics.grid_ops import neg_gradient


LJ_FORCE_CLAMP = 500000.0
# Radial potential tables are integrated on this many samples per physics cell
_TABLE_SAMPLES_PER_CELL = 16
# Elements per chunk when sampling a radial table onto a grid (bounds the int64 index temporaries)
_SAMPLE_CHUNK = 1 << 22


def attraction(potential_type, params, d):
    """
    Radial acceleration a(d) of a target towards a unit source at distance d (positive = pulled towards it): the
    direct N-body force law (nbody_solver, taichi_impl.nbody_accel_kernel), so the PM kernels built from it match
    N-body by construction. Plummer softening r = sqrt(d^2 + eps^2) and exponential force-range screening.
    Coulomb is gravity with the opposite sign (the gather multiplies by the target's own charge).
    """
    eps2 = params.get('softening_length', 1.5) ** 2
    inv_range = 1.0 / params.get('force_range', math.inf)
    r2 = d * d + eps2
    r = torch.sqrt(r2)
    screen = torch.exp(-r * inv_range)
    if potential_type in ('gravity', 'coulomb'):
        sign = 1.0 if potential_type == 'gravity' else -1.0
        return sign * params.get('G', 1.0) * screen * d / r2          # |a| = G * m / r: the 2D law
    if potential_type == 'harmonic':
        return params.get('spring_k', 0.1) * screen * d                # mean-field 1/N applied by the solver
    if potential_type == 'lennard_jones':
        s6 = (params.get('sigma', 40.0) / r) ** 6
        epsilon = params.get('epsilon', 1000.0)
        repulsion = (24.0 * epsilon / r * (2.0 * s6 * s6 - s6)).clamp(-LJ_FORCE_CLAMP, LJ_FORCE_CLAMP)
        return -repulsion * screen * d / r
    raise ValueError(f"Unknown potential type: {potential_type}")


class PotentialsManager:
    def __init__(self, grid_w, grid_h, cell_size, device):
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.cell_size = cell_size
        self.device = device
        # The boundary is open (no periodic images): every field solve zero-pads the grid to one square S x S FFT,
        # S = 2 * max(W, H), so every pair offset inside the mesh maps to a unique kernel cell and the kernel
        # reaches equally far along both axes (Hockney & Eastwood's free-space convolution).
        self.isolated_size = 2 * max(grid_w, grid_h)

        # |k|^2 in rfft2 layout (H, W//2 + 1) of the unpadded grid: the band-pass view of the density spectrum
        kx = torch.fft.rfftfreq(grid_w, d=cell_size, device=device) * 2 * math.pi
        ky = torch.fft.fftfreq(grid_h, d=cell_size, device=device) * 2 * math.pi
        self.k_sq = ky[:, None] ** 2 + kx[None, :] ** 2

    def padded_axes(self, fn):
        """A separable factor on the padded (S, S//2 + 1) rfft2 layout: fn(frequency in cycles per cell) evaluated
        per axis (float64), then the outer product row (S, 1) x column (1, S//2 + 1) as a float32 grid."""
        s = self.isolated_size
        fy = fn(torch.fft.fftfreq(s, device=self.device, dtype=torch.float64)).to(torch.float32)
        fx = fn(torch.fft.rfftfreq(s, device=self.device, dtype=torch.float64)).to(torch.float32)
        return fy[:, None] * fx[None, :]

    def padded_k_sq(self):
        """|k|^2 on the padded (S, S//2 + 1) rfft2 layout, in the same units as k_sq (bin m of S is k = 2 pi m /
        (S cell_size)). Not cached: only the band-pass view needs it, once per slider change."""
        s = self.isolated_size
        ky = torch.fft.fftfreq(s, d=self.cell_size, device=self.device) * 2 * math.pi
        kx = torch.fft.rfftfreq(s, d=self.cell_size, device=self.device) * 2 * math.pi
        return ky[:, None] ** 2 + kx[None, :] ** 2

    def cic_deconvolution(self, max_gain=math.inf):
        """
        1 / W(k)^2 in the padded kernel's rfft2 layout, W = sinc^2(f_x) sinc^2(f_y) the Fourier transform of the CIC
        assignment (f in cycles per cell; torch.sinc is sin(pi f) / (pi f); bin m of the padded grid is f = m / S).
        The deposit and the gather each smooth the field by W, so dividing the kernel by W^2 undoes both (Hockney &
        Eastwood; Gadget's PM does the same). Gain 1 at k = 0, (pi/2)^4 ~ 6.1 at the Nyquist frequency of one
        axis, ~37 at the corner; clamped to max_gain. Not cached: it is only needed while K_eff is rebuilt.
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

    def _sampled_kernel(self, potential_type, params, size_h, size_w):
        """rfft2 of the sampled radial potential, as real float32. The sample grid is even (signed offsets:
        V[i] = V[n - i]), so its transform is real up to rounding; keeping only the real part halves the kernel's
        memory and makes the per-step multiply real x complex (AUDIT §9)."""
        return torch.fft.rfft2(self._sample_radial(potential_type, params, size_h, size_w)).real.contiguous()

    def _sample_radial(self, potential_type, params, size_h, size_w):
        """The radial potential at the signed-offset distance of every cell of a (size_h, size_w) grid from cell
        (0, 0), linearly interpolated from the table. Built in row chunks to bound memory."""
        dx, dy = self._offsets(size_w), self._offsets(size_h)
        r_max = math.hypot(float(dx.abs().max()), float(dy.abs().max()))
        table, h = self._radial_potential(potential_type, params, r_max)
        out = torch.empty((size_h, size_w), device=self.device)
        rows = max(1, _SAMPLE_CHUNK // size_w)
        for r0 in range(0, size_h, rows):
            u = torch.sqrt(dy[r0:r0 + rows, None] ** 2 + dx[None, :] ** 2).div_(h)
            i0 = u.floor()
            frac = u.sub_(i0)
            i0 = i0.long()
            v0 = table[i0]
            out[r0:r0 + rows] = v0.add_(table[i0 + 1].sub_(v0).mul_(frac))
        return out

    def get_fourier_kernel(self, potential_type, params):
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
        s = self.isolated_size
        return self._sampled_kernel(potential_type, params, s, s)

    def compute_pressure_forces(self, density, pressure_strength, gamma, density_floor, out_x, out_y):
        """
        Polytropic gas pressure acceleration a = -grad(P) / rho with P = K * rho^gamma (AUDIT 2.9), written into
        out_x / out_y. For gamma = 1 (isothermal) this is -K * grad(ln rho): it depends on the density *profile*,
        not its amplitude, so dense clumps no longer get explosive kicks.

        density: smoothed number density per unit area (H, W), >= 0
        pressure_strength: K
        gamma: polytropic index (1.0 = isothermal, 1.4 = air, 1.67 = monatomic gas)
        density_floor: rho used in the denominator is at least this (keeps near-empty cells finite)
        """
        if pressure_strength <= 1e-5:
            out_x.zero_()
            out_y.zero_()
            return out_x, out_y

        p = density if gamma == 1.0 else density ** gamma          # no pow pass when isothermal (AUDIT §8 F22)
        # Central differences of P / K, slices (no roll copies); the 1 / (2 dx) rides on the 1 / rho scale below
        neg_gradient(p, out_x, out_y, self.cell_size, prescaled=True)
        scale = density.clamp(min=density_floor).reciprocal_().mul_(pressure_strength * 0.5 / self.cell_size)
        return out_x.mul_(scale), out_y.mul_(scale)

    def get_uniform_gravity_forces(self, magnitude, angle_deg):
        """
        Computes uniform background gravity vector.

        magnitude: acceleration rate
        angle_deg: direction in degrees (0 = right, 90 = up, 180 = left, 270 = down)
        """
        angle_rad = math.radians(angle_deg)
        gx = magnitude * math.cos(angle_rad)
        gy = magnitude * math.sin(angle_rad)
        return gx, gy
