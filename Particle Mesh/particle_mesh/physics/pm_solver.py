"""
Particle-Mesh field solve and step: deposit -> free-space convolution (kernels.convolution) -> forces -> gather, kick,
drift.

The convolution works with the unit-strength force law (G = 1, spring_k = 1). Everything that merely scales the field
(potentials.strength: G, the Coulomb constant, spring_k / N) multiplies the gathered force instead, so changing it
takes effect on the next step without rebuilding a kernel.
"""
import math
from typing import NamedTuple

import torch

from particle_mesh.kernels.convolution import make_convolution
from particle_mesh.kernels.grid_ops import (
    cic_corners, gaussian_smooth, gaussian_weights, neg_gradient, sample_gradient, sample_grid,
)
from particle_mesh.physics.potentials import strength, unit_params

# CIC deconvolution gain cap. The full 1 / W(k)^2 reaches ~37 at the spectrum's corner; on a coarse mesh (4 world
# units per cell) that amplified aliasing into 8-12% force direction errors at 5-10 cells. Capped at 4x, the far
# field stays within ~1% while the 2-cell force bias on the 8k mesh still halves (-14% -> -5%).
CIC_DECONV_MAX_GAIN = 4.0
# Potentials the deconvolution applies to. Not Lennard-Jones: its sampled kernel has a huge, steep core, and the
# boosted high frequencies ring that core out past sigma; on the 2048^2 / cell-4 mesh the attractive tail at
# 1.2-1.5 sigma turned repulsive and the force at 2 sigma came out ~10x too strong.
CIC_DECONV_POTENTIALS = ('gravity', 'coulomb', 'harmonic')
# Gas pressure: the density used in the denominator is at least this many particles per cell
PRESSURE_DENSITY_FLOOR = 0.05


class Pressure(NamedTuple):
    """Gas pressure settings: P = strength * rho^gamma (gamma is 1 for the isothermal model)."""
    model: str = 'none'
    strength: float = 0.0
    gamma: float = 1.0

    @property
    def active(self):
        return self.model != 'none' and self.strength > 1e-5


class ParticleMeshSolver:
    def __init__(self, grid_w, grid_h, cell_size, device, potentials_manager, kernels, cic_deconvolve=False,
                 convolution=None):
        self.grid_w = grid_w
        self.grid_h = grid_h
        self.cell_size = cell_size
        self.device = device
        self.pot_manager = potentials_manager
        self.kernels = kernels  # particle deposit/gather backend (kernels.make_backend)
        self.convolution = convolution or make_convolution(grid_w, grid_h, device)
        # Divide the kernel by the (capped) CIC window squared (deposit + gather smoothing); see
        # PotentialsManager.cic_deconvolution. Toggling it applies on the next solve.
        self.cic_deconvolve = cic_deconvolve

        # Every solve is isolated (open boundary): zero-padded square FFT of side S (potentials.PotentialsManager)
        self.isolated_size = s = potentials_manager.isolated_size

        # The deposit lands in a persistent row-padded (H, S) buffer whose columns >= W are always zero, and
        # density_grid is its (H, W) view: the row FFT then needs no padding pass (AUDIT §11).
        self._row_pad = torch.zeros((grid_h, s), device=device)
        self.density_grid = self._row_pad[:, :grid_w]

        # The solve produces phi / (phi_unit * strength): the central-difference 1 / (2 dx) is folded into the kernel
        # (AUDIT §9 B1) and the strength is applied to the gathered force. phi (property) is the true potential.
        self.phi_unit = 2.0 * cell_size
        self.strength = 1.0
        self.phi_pad = torch.zeros((grid_h, s), device=device)      # last convolution output; columns >= W unused
        self.phi_scaled = self.phi_pad[:, :grid_w]
        self.field_valid = False
        # -grad(phi_scaled): field per unit strength. The buffers come from the backend: for torch they are the
        # interiors of a padded buffer its gather reads directly, for Taichi plain contiguous grids.
        self._fx, self._fy = kernels.force_buffers(grid_h, grid_w, device)

        # What the convolution's kernel was built for: (potential, deconvolved). kernel_version counts the builds.
        self._kernel_key = None
        self.kernel_version = 0

        # Gas pressure, allocated on first use
        self._px = self._py = None         # pressure acceleration grids
        self._number = None                # Coulomb: |charge| deposit (density_grid holds the charge there)
        self._smooth_sigma = self._smooth_weights = None
        self._pressure_accel = None        # (px, py) while pressure is on; kept for steps that skip the field solve

    @property
    def phi(self):
        """The potential of the last solve (a new tensor; the renderer samples phi_scaled and rescales the view)."""
        return self.phi_scaled * (self.phi_unit * self.strength)

    # ------------------------------------------------------------------ kernel

    def _deconvolves(self, kind):
        return self.cic_deconvolve and kind in CIC_DECONV_POTENTIALS

    def effective_kernel(self, kind, params):
        """The (S, S // 2 + 1) kernel the convolution multiplies with: the unit-strength force law, times the inverse
        FFT's 1 / S^2 and the central difference's 1 / (2 dx), times the CIC deconvolution where it applies."""
        kernel = self.pot_manager.get_fourier_kernel(kind, unit_params(params))
        kernel.mul_(1.0 / (self.isolated_size ** 2) / self.phi_unit)
        if self._deconvolves(kind):
            kernel.mul_(self.pot_manager.cic_deconvolution(CIC_DECONV_MAX_GAIN))
        return kernel

    def update_kernel(self, kind, params):
        """Rebuild the convolution kernel. Needed when a parameter of the force law's shape changes (force range,
        softening, epsilon, sigma); a new potential or cic_deconvolve value is picked up by the next solve."""
        self.convolution.set_kernel(self.effective_kernel(kind, params))
        self._kernel_key = (kind, self._deconvolves(kind))
        self.kernel_version += 1
        self.field_valid = False

    def _kernel_is_current(self, kind):
        return self._kernel_key == (kind, self._deconvolves(kind))

    # ------------------------------------------------------------------ field

    def _stencil(self, pos, num_active):
        return self.kernels.prepare(pos, num_active, self.cell_size, self.grid_w, self.grid_h)

    def solve_field(self, pos, masses, num_active, kind, params, stencil=None):
        """
        Deposit the particles and solve for the field on the open mesh. Updates density_grid, phi_scaled, strength
        and the force grids. stencil: the backend's CIC stencil for these positions, if the caller already has it.
        """
        if not self._kernel_is_current(kind):
            self.update_kernel(kind, params)
        self.strength = strength(kind, params, num_active)
        if stencil is None:
            stencil = self._stencil(pos, num_active)
        self.kernels.deposit(stencil, pos, masses, num_active, self._row_pad, self.cell_size)
        # Release the previous potential before the convolution allocates the next one (0.5 GB at 8192^2)
        self.field_valid = False
        self.phi_pad = self.phi_scaled = None
        self.phi_pad = self.convolution.solve(self._row_pad)
        self.phi_scaled = self.phi_pad[:, :self.grid_w]
        neg_gradient(self.phi_scaled, self._fx, self._fy, self.cell_size, prescaled=True)
        self.field_valid = True

    def sample_forces(self, positions, include_pressure=False):
        """
        (ax, ay) of the field at the given (M, 2) positions, strength included: exactly what the particle gather of
        either backend gives there, mesh edges included. For a unit charge in Coulomb mode. include_pressure adds the
        gas pressure acceleration of the last step.
        """
        corners = cic_corners(positions, self.cell_size, self.grid_w, self.grid_h)
        ax, ay = (a.mul_(self.strength) for a in sample_gradient(self.phi_scaled, corners))
        if include_pressure and self._pressure_accel is not None:
            px, py = self._pressure_accel
            ax.add_(sample_grid(px, corners))
            ay.add_(sample_grid(py, corners))
        return ax, ay

    def _pressure_acceleration(self, stencil, pos, masses, num_active, kind, params, pressure):
        """
        Gas pressure acceleration grids (px, py): a = -grad(P) / rho on a Gaussian-smoothed number density (AUDIT
        2.9). They do not depend on charge or strength, so they are gathered separately from the field. The smoothing
        runs in real space with zeros around the mesh, so mass near one edge never leaks onto the other.
        """
        if self._px is None:
            self._px, self._py = (torch.zeros((self.grid_h, self.grid_w), device=self.device) for _ in range(2))
        number = self.density_grid
        if kind == 'coulomb':
            # density_grid holds charge here; pressure acts on particles, so deposit |charge| separately
            if self._number is None:
                self._number = torch.zeros((self.grid_h, self.grid_w), device=self.device)
            self.kernels.deposit(stencil, pos, masses[:num_active].abs(), num_active, self._number, self.cell_size)
            number = self._number
        sigma = max(params.get('softening_length', 1.5), self.cell_size) / self.cell_size
        if self._smooth_sigma != sigma:
            # Applied once per axis, so 1 / cell_size here turns counts per cell into a density per unit area
            self._smooth_weights = gaussian_weights(sigma, self.device).div_(self.cell_size)
            self._smooth_sigma = sigma
        density = gaussian_smooth(number, self._smooth_weights)
        gamma = pressure.gamma if pressure.model == 'polytropic' else 1.0
        return self.pot_manager.compute_pressure_forces(
            density, pressure.strength, gamma, PRESSURE_DENSITY_FLOOR / self.cell_size ** 2, self._px, self._py)

    # ------------------------------------------------------------------ step

    def step(self, pos, vel, masses, num_active, kind, params, dt, friction, pressure=Pressure(),
             uniform_accel=(0.0, 0.0), recompute_field=True, before_gather=None):
        """
        One Particle-Mesh step:
        1. Solve for the field, unless recompute_field is False and a field for this potential exists (opt-in
           multi-rate updates, AUDIT §8 F32).
        2. Call before_gather(solver), if given, once the fresh field is known (used for spawn orbit speeds).
        3. Add gas pressure, gather the accelerations at the particles, kick and drift.
        """
        # The deposit and the gather both use this step's positions, so the CIC stencil is built once
        stencil = self._stencil(pos, num_active)
        if recompute_field or not self.field_valid or not self._kernel_is_current(kind):
            self.solve_field(pos, masses, num_active, kind, params, stencil)
            if before_gather is not None:
                before_gather(self)
            self._pressure_accel = (self._pressure_acceleration(stencil, pos, masses, num_active, kind, params,
                                                                pressure) if pressure.active else None)
        else:
            self.strength = strength(kind, params, num_active)
        accel_x, accel_y = self._pressure_accel if pressure.active and self._pressure_accel else (None, None)

        # Exponential friction decay: stays in (0, 1] for any friction * dt, unlike (1 - friction * dt)
        damping = math.exp(-friction * dt)
        self.kernels.gather_integrate(stencil, pos, vel, masses, num_active, self._fx, self._fy, self.cell_size, dt,
                                      damping, kind == 'coulomb', self.strength, accel_x, accel_y, uniform_accel)
