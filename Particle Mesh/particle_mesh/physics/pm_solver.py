import torch
import math

from particle_mesh.physics.grid_ops import neg_gradient

# CIC deconvolution gain cap. The full 1 / W(k)^2 reaches ~37 at the spectrum's corner; on a coarse mesh (4 world
# units per cell) that amplified aliasing into 8-12% force direction errors at 5-10 cells. Capped at 4x, the far
# field stays within ~1% while the 2-cell force bias on the 8k mesh still halves (-14% -> -5%).
CIC_DECONV_MAX_GAIN = 4.0
# Potentials the deconvolution applies to. Not Lennard-Jones: its sampled kernel has a huge, steep core, and the
# boosted high frequencies ring that core out past sigma; on the 2048^2 / cell-4 mesh the attractive tail at
# 1.2-1.5 sigma turned repulsive and the force at 2 sigma came out ~10x too strong.
CIC_DECONV_POTENTIALS = ('gravity', 'coulomb', 'harmonic')


class ParticleMeshSolver:
    def __init__(self, grid_w, grid_h, cell_size, device, potentials_manager, kernels, cic_deconvolve=False):
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.cell_size = cell_size
        self.device = device
        self.pot_manager = potentials_manager
        self.kernels = kernels  # particle deposit/gather backend (kernels.make_backend)
        # Divide the cached kernel by the (capped) CIC window squared (deposit + gather smoothing); see
        # PotentialsManager.cic_deconvolution. Part of the K_eff cache key, so toggling it applies on the next solve.
        self.cic_deconvolve = cic_deconvolve

        # Grid allocations. fx/fy come from the backend: for the torch backend they are the interiors of a padded
        # buffer the fused CIC gather reads directly; for Taichi they are plain contiguous grids.
        self.density_grid = torch.zeros((self.grid_h, self.grid_w), device=self.device)
        # The solve produces phi / phi_unit (phi_scaled): the central-difference 1 / (2 dx) is folded into the cached
        # kernel, so the force pass needs no scaling of its own (AUDIT §9 B1). phi (property) is the true potential.
        self.phi_unit = 2.0 * cell_size
        self.phi_scaled = torch.zeros((self.grid_h, self.grid_w), device=self.device)
        self.fx, self.fy = kernels.force_buffers(self.grid_h, self.grid_w, self.device)
        self._px = torch.zeros((self.grid_h, self.grid_w), device=self.device)       # pressure acceleration
        self._py = torch.zeros((self.grid_h, self.grid_w), device=self.device)
        self._number = None                                                          # Coulomb: |mass| deposit
        self._pressure_accel = None    # (px, py) gathered without the charge factor (Coulomb + pressure)
        self._rho_k_padded = None  # padded spectrum of the last deposited density (kept for rho_k and pressure)
        self._rho_k = None         # its unpadded rfft2 (see the rho_k property)
        self.field_valid = False

        # |k|^2 in rfft2 layout (H, W//2 + 1), shared with the potentials manager (band-pass view)
        self.k_sq = potentials_manager.k_sq
        # Every solve is isolated (open boundary): zero-padded square FFT of side S (potentials.PotentialsManager)
        self.isolated_size = s = potentials_manager.isolated_size
        # Zero padding to S = 2 * max(W, H) keeps every S / H-th row and S / W-th column of the padded spectrum equal
        # to the unpadded rfft2, so rho_k needs no FFT of its own when both divide S (always for a square mesh)
        self._spectrum_stride = (s // grid_h, s // grid_w) if s % grid_h == 0 and s % grid_w == 0 else None

        self.K_k = None
        self.active_potential_type = None
        self._kernel_version = 0   # bumped on every rebuild; part of the K_eff cache key (id() can be reused)
        # K_k * 1/N (* CIC deconvolution), in padded rfft2 layout; rebuilt only when the kernel or N (harmonic) changes
        self._K_eff = None
        self._K_eff_key = None
        # Gaussian / N used to smooth the number density for pressure; rebuilt when the smoothing length changes
        self._smooth = None
        self._smooth_key = None

    @property
    def phi(self):
        """The potential of the last solve (a new tensor; the renderer samples phi_scaled and rescales the view)."""
        return self.phi_scaled * self.phi_unit

    @property
    def rho_k(self):
        """rfft2 of the last deposited density, (H, W//2 + 1), for the FFT minimap and the band-pass view: a strided
        view of the solve's padded spectrum (no extra FFT), or an rfft2 when the mesh does not divide the padding."""
        if self._rho_k is None and self.field_valid:
            if self._spectrum_stride is not None and self._rho_k_padded is not None:
                sy, sx = self._spectrum_stride
                self._rho_k = self._rho_k_padded[::sy, ::sx]
            else:
                self._rho_k = torch.fft.rfft2(self.density_grid)
        return self._rho_k

    def filtered_density(self, padded_mask):
        """The last deposited density filtered by a real mask on the padded spectrum layout (the band-pass view),
        (H, W). Zero padding makes it a linear convolution: mass near one edge never shows up at the other."""
        s = self.isolated_size
        return self._padded_irfft(self._rho_k_padded * padded_mask).mul_(1.0 / (s * s))

    def update_kernel(self, potential_type, params):
        """Retrieves the updated (zero-padded, free-space) Fourier kernel from potentials.py."""
        self.active_potential_type = potential_type
        self.K_k = self.pot_manager.get_fourier_kernel(potential_type, params)
        self._kernel_version += 1

    def _padded_rfft(self, grid):
        """rfft2 of `grid` zero-padded to S x S: rows (only the H non-zero ones) padded to S, then columns padded
        to S. The same layout as rfft2 at size (S, S), without transforming the empty padding rows."""
        s = self.isolated_size
        return torch.fft.fft(torch.fft.rfft(grid, n=s, dim=1), n=s, dim=0)

    def _padded_irfft(self, spectrum):
        """The (H, W) mesh part of the inverse of a padded (S, S//2 + 1) spectrum, unnormalised (norm='forward';
        the 1/N rides in the cached kernels): columns first, then only the H rows inside the mesh."""
        rows = torch.fft.ifft(spectrum, dim=0, norm='forward')[:self.grid_h]
        return torch.fft.irfft(rows, n=self.isolated_size, dim=1, norm='forward')[:, :self.grid_w]

    def _compute_field(self, stencil, pos, masses, num_active, potential_type, params):
        """
        Deposit -> FFT -> kernel -> inverse FFT -> central differences, on the grid zero-padded to an S x S square
        (open boundary: no periodic images). Updates self.density_grid, self.phi, self.fx, self.fy (the force per
        unit mass/charge) and the density spectrum (rho_k).
        """
        if self.K_k is None or self.active_potential_type != potential_type:
            self.update_kernel(potential_type, params)

        # Release the previous spectrum before the new FFT allocates its own
        self._rho_k_padded = self._rho_k = None

        # Scatter masses (the backend overwrites density_grid)
        self.kernels.deposit(stencil, pos, masses, num_active, self.density_grid, self.cell_size)
        rho_k = self._padded_rfft(self.density_grid)
        self._rho_k_padded = rho_k

        # Kernel times the inverse-FFT 1/N and the central-difference 1/(2 dx) (cached product). Harmonic springs
        # use mean-field scaling, force per unit total mass as in the N-body solver: that 1/N rides in the cached
        # kernel too (rebuilt when N changes), not a per-step pass.
        s = self.isolated_size
        harmonic_n = num_active if potential_type == 'harmonic' else None
        deconvolve = self.cic_deconvolve and potential_type in CIC_DECONV_POTENTIALS
        key = (self._kernel_version, harmonic_n, deconvolve)
        if self._K_eff_key != key:
            scale = 1.0 / (s * s) / self.phi_unit
            if harmonic_n is not None:
                scale /= harmonic_n
            self._K_eff = self.K_k * scale
            if deconvolve:
                self._K_eff.mul_(self.pot_manager.cic_deconvolution(CIC_DECONV_MAX_GAIN))
            self._K_eff_key = key

        self.phi_scaled = self._padded_irfft(rho_k * self._K_eff)

        # Forces F = -grad(phi), central differences written straight into the force buffers (already scaled)
        neg_gradient(self.phi_scaled, self.fx, self.fy, self.cell_size, prescaled=True)
        self.field_valid = True

    def _apply_pressure(self, stencil, pos, masses, num_active, potential_type, params, pressure_model,
                        pressure_strength, gamma):
        """
        Gas pressure: a = -grad(P)/rho on a smoothed NUMBER density (AUDIT 2.9). Added into fx/fy, except in
        Coulomb mode, where it is kept separate (self._pressure_accel) and gathered without the charge factor.
        The Gaussian smoothing runs on the zero-padded spectrum, so mass near one edge never leaks onto the other.
        """
        gamma_val = gamma if pressure_model == 'polytropic' else 1.0
        if potential_type == 'coulomb':
            # density_grid holds charge here; pressure acts on particles, so deposit |mass| separately
            if self._number is None:
                self._number = torch.zeros_like(self.density_grid)
            self.kernels.deposit(stencil, pos, masses[:num_active].abs(), num_active, self._number, self.cell_size)
            number_k = self._padded_rfft(self._number)
        else:
            number_k = self._rho_k_padded
        smooth_len = max(params.get('softening_length', 1.5), self.cell_size)
        if self._smooth_key != smooth_len:
            s = self.isolated_size
            # exp(-k^2 sigma^2 / 2) with k = 2 pi f / cell_size, separable per axis; times the inverse-FFT 1/N
            c = -0.5 * (2.0 * math.pi * smooth_len / self.cell_size) ** 2
            self._smooth = self.pot_manager.padded_axes(lambda f: torch.exp(c * f * f)).mul_(1.0 / (s * s))
            self._smooth_key = smooth_len
        area = self.cell_size ** 2
        rho_smooth = self._padded_irfft(number_k * self._smooth)
        rho_smooth.clamp_(min=0.0).div_(area)
        self.pot_manager.compute_pressure_forces(
            rho_smooth, pressure_strength, gamma_val, 0.05 / area, self._px, self._py
        )
        if potential_type == 'coulomb':
            self._pressure_accel = (self._px, self._py)   # charge-independent
        else:
            self._pressure_accel = None
            self.fx.add_(self._px)
            self.fy.add_(self._py)

    def sample_forces(self, positions):
        """
        Field acceleration at the given (M, 2) positions: bilinear interpolation of fx/fy, i.e. exactly the CIC gather
        of either kernel backend, including within half a cell of the mesh edge (edge-replicated: clamped CIC).
        """
        padded = torch.nn.functional.pad(torch.stack((self.fx, self.fy))[None], (1, 1, 1, 1), mode='replicate')
        # Same coordinates as the torch backend's CIC stencil on the one-cell padded grid
        wp, hp = self.grid_w + 2, self.grid_h + 2
        a = torch.tensor([2.0 / (self.cell_size * wp), 2.0 / (self.cell_size * hp)], device=positions.device,
                         dtype=positions.dtype)
        b = torch.tensor([2.0 / wp - 1.0, 2.0 / hp - 1.0], device=positions.device, dtype=positions.dtype)
        coords = torch.addcmul(b, positions, a).view(1, 1, -1, 2)
        acc = torch.nn.functional.grid_sample(padded, coords, mode='bilinear', padding_mode='border',
                                              align_corners=False)[0, :, 0]
        return acc[0], acc[1]

    def accelerations_at(self, pos, masses, num_active, start, end, potential_type, params):
        """
        Field acceleration (no pressure, no integration) felt by particles start:end, from all num_active
        particles, via a field-only solve. Overwrites the solver's field state (the next solve() recomputes it).
        The normal spawn path avoids this second solve (engine applies orbit speeds inside step(); AUDIT §8 F04);
        this remains for the case where particles must be erased before the next step.
        """
        stencil = self.kernels.prepare(pos, num_active, self.cell_size, self.grid_w, self.grid_h)
        self._compute_field(stencil, pos, masses, num_active, potential_type, params)
        return self.sample_forces(pos[start:end])

    def solve(self, pos, vel, masses, num_active, potential_type, params, dt, friction, pressure_model, pressure_strength, gamma,
              uniform_accel=(0.0, 0.0), recompute_field=True, before_gather=None):
        """
        Runs Particle-Mesh solver:
        1. Deposits mass to grid (CIC) and solves the Poisson equation with FFTs (skipped when recompute_field is
           False and a field for this potential exists: opt-in multi-rate updates, AUDIT §8 F32).
        2. Calls before_gather(solver), if given, with the fresh field-only forces (used for spawn orbit speeds).
        3. Adds gas pressure, gathers forces back to the particles and integrates them.
        """
        if num_active == 0:
            return

        # The deposit and the gather both use this step's positions, so the CIC stencil is built once
        stencil = self.kernels.prepare(pos, num_active, self.cell_size, self.grid_w, self.grid_h)

        pressure_on = pressure_model != 'none' and pressure_strength > 1e-5
        if recompute_field or not self.field_valid or potential_type != self.active_potential_type:
            self._compute_field(stencil, pos, masses, num_active, potential_type, params)
            if before_gather is not None:
                before_gather(self)
            if pressure_on:
                self._apply_pressure(stencil, pos, masses, num_active, potential_type, params, pressure_model,
                                     pressure_strength, gamma)
            else:
                self._pressure_accel = None
        accel_x, accel_y = self._pressure_accel if (pressure_on and self._pressure_accel is not None) else (None, None)

        # Exponential friction decay: stays in (0, 1] for any friction * dt, unlike (1 - friction * dt)
        damping = math.exp(-friction * dt)

        # Force gathering, kick (incl. uniform gravity), drift
        self.kernels.gather_integrate(
            stencil, pos, vel, masses, num_active,
            self.fx, self.fy, self.cell_size, dt, damping,
            potential_type == 'coulomb', accel_x, accel_y, uniform_accel
        )
