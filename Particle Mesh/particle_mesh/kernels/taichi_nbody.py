"""The Taichi kernel that adds up the forces between all pairs of particles: see taichi_grid."""
import taichi as ti

from particle_mesh.kernels.interface import LJ_CORE

GRAVITY, COULOMB, HARMONIC, LENNARD_JONES = range(4)        # `kind` of nbody_accel_kernel: Potential.taichi_kind


@ti.kernel
def nbody_accel_kernel(
    pos: ti.types.ndarray(), mass: ti.types.ndarray(), acc: ti.types.ndarray(), num_active: ti.i32,
    strength: ti.f32, sigma: ti.f32, soft2: ti.f32, inv_range: ti.f32,
    kind: ti.template(), charged: ti.template(), screened: ti.template()
):
    """
    Exact pairwise accelerations, one thread per target particle, same force laws as physics.registry.POTENTIALS
    (kind: Potential.taichi_kind; charged: Potential.uses_charge; strength: Potential.strength). Fused: no N x N temporaries
    at all.
    The self term needs no special case: its displacement is exactly 0 and every force is finite there.
    kind, charged and screened (inv_range > 0) are compile-time constants: one specialised kernel per
    combination, with no per-pair branches, no exp when unscreened (the default), one rsqrt and no divisions.
    """
    for i in range(num_active):
        xi = pos[i, 0]
        yi = pos[i, 1]
        max_inv_rf = 1.0 / (LJ_CORE * sigma)
        ax = 0.0
        ay = 0.0
        for j in range(num_active):
            dx = pos[j, 0] - xi
            dy = pos[j, 1] - yi
            r2 = dx * dx + dy * dy + soft2
            inv_r = ti.rsqrt(r2)
            screen = 1.0
            if ti.static(screened):
                screen = ti.exp(-(r2 * inv_r) * inv_range)
            mj = ti.cast(mass[j], ti.f32)
            f = 0.0
            if ti.static(kind == GRAVITY):
                f = strength * mj * screen * inv_r * inv_r
            elif ti.static(kind == COULOMB):
                f = -strength * mj * screen * inv_r * inv_r
            elif ti.static(kind == HARMONIC):
                f = strength * mj * screen
            else:
                ti.static_assert(kind == LENNARD_JONES, "no such force law: see Potential.taichi_kind")
                inv_rf = ti.min(inv_r, max_inv_rf)          # the force stays constant inside the core
                s = sigma * inv_rf
                s6 = s * s * s * s * s * s
                # Repulsive -dV/dr: pushes the target away from the source, along -(dx, dy)
                force_mag = 24.0 * strength * inv_rf * (2.0 * s6 * s6 - s6)
                f = -force_mag * inv_r * mj * screen
            ax += f * dx
            ay += f * dy
        if ti.static(charged):
            q = ti.cast(mass[i], ti.f32)
            ax *= q
            ay *= q
        acc[i, 0] = ax
        acc[i, 1] = ay
