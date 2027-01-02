"""
Particle-kernel backend selection. Both backends implement kernels.interface.ParticleKernels, used by the PM solver, the
particle store and the renderers.

"taichi": Taichi kernels on shared memory (torch CUDA + Taichi CUDA, or torch CPU + Taichi CPU). Fastest there. Fused:
          one pass over the particles does the whole step, the deposit for the next field solve and the frame's splat.
"torch":  pure PyTorch on the torch device (fused grid_sample CIC), one pass per task. Used for Intel XPU, where Taichi
          (Vulkan) cannot see torch memory.
"""
import itertools
import math
from collections.abc import Iterator
from types import SimpleNamespace

import taichi as ti
import torch

from particle_mesh.geometry import GridSpec
from particle_mesh.kernels import taichi_grid, taichi_nbody, taichi_particles
from particle_mesh.kernels import torch_impl as KT
from particle_mesh.kernels.grid_ops import gaussian_smooth, neg_gradient, pressure_acceleration, pressure_of
from particle_mesh.kernels.interface import PARKED, SUMS, Gas, ParticleKernels, Particles, Push, holding, moving, reflect
from particle_mesh.kernels.taichi_launch import launch
from particle_mesh.runtime.device import taichi_shares_memory
from particle_mesh.view_state import ViewWindow


def nbody_accel(pos: torch.Tensor, masses: torch.Tensor, kind: int, charged: bool, strength: float, sigma: float,
                soft2: float, inv_range: float) -> tuple[torch.Tensor, torch.Tensor]:
    """
    Direct N-body accelerations with the fused Taichi kernel (taichi_nbody.nbody_accel_kernel); returns (ax, ay)
    on pos.device. Zero-copy where Taichi shares memory with torch (CUDA, CPU). Otherwise (torch XPU + Taichi
    Vulkan) it hops through small CPU tensors: N-body counts are small (8 bytes of position per particle), so
    that hop is cheap, unlike the PM grids. This module is the only place particle Taichi kernels are launched.
    """
    N = len(pos)
    shared = taichi_shares_memory(pos.device)
    p = pos.contiguous() if shared else pos.to('cpu').contiguous()
    m = masses.contiguous() if shared else masses.to('cpu').contiguous()
    acc = torch.empty((N, 2), dtype=torch.float32, device=p.device)
    # These select a specialised kernel (Taichi template arguments, each compiled once)
    launch(taichi_nbody.nbody_accel_kernel, (p, m, acc), N, (strength, sigma, soft2, inv_range),
           (int(kind), int(charged), int(inv_range > 0.0)))
    if not shared:
        acc = acc.to(pos.device)
    return acc[:, 0], acc[:, 1]


class TorchBackend:
    name = "torch"
    fused = False

    def __init__(self):
        self.release_buffers()

    def warm_up(self, particles: Particles, gas: bool) -> Iterator[str]:
        return iter(())             # nothing to compile

    def release_buffers(self) -> None:
        self._buffers = KT.Buffers()
        self._stencil = None        # (positions, their version, other arguments, CICStencil) of the last deposit

    def _stencil_for(self, pos, n, cell_size, grid_w, grid_h):
        """The CIC stencil of these positions. A step's deposits and its gather share one: it is kept until advance()
        and reused as long as nobody wrote to the positions."""
        args = (n, cell_size, grid_w, grid_h)
        if self._stencil is not None:
            known, version, known_args, stencil = self._stencil
            if known is pos and version == pos._version and known_args == args:
                return stencil
        stencil = KT.cic_stencil(pos, *args)
        self._stencil = (pos, pos._version, args, stencil)
        return stencil

    def deposit(self, pos: torch.Tensor, mass: torch.Tensor, n: int, density: torch.Tensor, cell_size: float,
                grid_w: int, tile: int | None = None) -> None:
        KT.deposit(self._buffers, self._stencil_for(pos, n, cell_size, grid_w, density.shape[0]), mass, n, density)

    def smooth(self, density: torch.Tensor, grid_w: int, weights: torch.Tensor, stride: int = 1) -> torch.Tensor:
        return gaussian_smooth(density[:, :grid_w], weights, stride)

    def advance(self, particles: Particles, phi_pad: torch.Tensor, density: torch.Tensor, cell_size: float, push: Push,
                gas: Gas | None = None, window: ViewWindow | None = None) -> torch.Tensor | None:
        n, w, h, device = particles.num_active, particles.grid.width, particles.grid.height, phi_pad.device
        buffers = self._buffers
        fx, fy = buffers.force_grids(h, w, device)
        neg_gradient(phi_pad[:, :w], fx, fy, cell_size, prescaled=True)
        stencil = self._stencil_for(particles.pos, n, cell_size, w, h)
        pressure = None
        if gas is not None:
            gas_h, gas_w = gas.density.shape
            pressure = (*pressure_acceleration(gas, *buffers.force_grids(gas_h, gas_w, device, "accel")),
                        stencil if gas_w == w and gas_h == h
                        else KT.cic_stencil(particles.pos, n, gas.cell_size, gas_w, gas_h))
        with holding(particles.pos[:n], particles.vel[:n], particles.held_from):
            KT.gather_integrate(buffers, stencil, particles.pos, particles.vel, particles.masses, n, fx, fy, push.dt,
                                push.damping, push.use_charge, push.strength, pressure, push.uniform, push.tool)
            if push.walls is not None:
                reflect(particles.pos[:n], particles.vel[:n], push.walls)
        self._stencil = None

    def hold(self, particles: Particles, what: int, x: float, y: float, radius: float = 0.0) -> None:
        KT.hold(particles.pos[:particles.num_active], particles.vel[:particles.num_active], what, x, y, radius)

    def mark_occupied(self, pos: torch.Tensor, n: int, spacing: float, reach: float, occupied: torch.Tensor) -> None:
        KT.mark_occupied(pos, n, spacing, reach, occupied)

    def splat_view(self, pos: torch.Tensor, n: int, window: ViewWindow) -> torch.Tensor:
        return KT.splat_view(pos, n, *window)

    def splat_sums(self, particles: Particles, window: ViewWindow, what: str, stride: int = 1) -> torch.Tensor:
        vel = particles.vel
        if what not in ("charge", "body"):
            vel = moving(vel[:particles.num_active], particles.held_from)
        own = particles.ties if what == "body" else particles.masses
        return KT.splat_sums(particles.pos, vel, own, particles.num_active, *window, what, stride)

    def sort_keys(self, pos: torch.Tensor, n: int, tile_size: float, tiles_x: int, tiles_y: int) -> torch.Tensor:
        return KT.sort_keys(pos, n, tile_size, tiles_x, tiles_y)


class TaichiBackend:
    name = "taichi"
    fused = True

    def __init__(self, block_local: bool | None = None):
        """block_local: deposit through shared memory (taichi_grid.BLOCK; CUDA only). None: wherever it runs."""
        self._block_local = block_local
        self._dummies = {}

    def release_buffers(self) -> None:
        pass                        # it keeps none

    def warm_up(self, particles: Particles, gas: bool) -> Iterator[str]:
        """Launch every kernel once, in every specialisation that a step or a frame can ask for, on one parked particle and
        a mesh of one cell, what is needed soonest first. A new kernel or template argument belongs in here."""
        device = particles.pos.device

        def cells():
            return torch.zeros((1, 1), device=device)
        parked = SimpleNamespace(
            pos=torch.full((1, 2), PARKED, device=device), vel=torch.zeros((1, 2), device=device),
            masses=torch.ones(1, dtype=torch.int8, device=device), num_active=1,
            escaped=torch.zeros(1, dtype=torch.int32, device=device), grid=GridSpec(1, 1, 1.0), tile=particles.tile,
            held_from=math.inf)
        phi, density, window = cells(), cells(), ViewWindow(0.0, 0.0, 1.0, 1, 1)

        def advance(gamma, view):
            pressure = None if gamma is None else Gas(cells(), 1.0, 1.0, gamma=gamma)
            self.advance(parked, phi, density, 1.0, Push(0.0), pressure, view)

        def smooth():
            self.smooth(density, 1, torch.ones(1, device=device))
        if gas:
            smooth()
        self.deposit(parked.pos, parked.masses, 1, density, 1.0, 1, parked.tile)
        advance(1.0 if gas else None, window)
        self.splat_view(parked.pos, 1, window)
        yield "the first step"
        self.add_deposit(parked.pos, parked.masses, density, 1.0, 1)
        yield "new particles"
        for grid in (None, density):
            self.park_disk(parked, 0.0, 0.0, 1.0, grid)
            yield "the eraser" if grid is None else "the eraser, and its field"
        self.sort_keys(parked.pos, 1, 1.0, 1, 1)
        yield "sorting"
        for with_gas, (where, centre) in itertools.product((False, True), (
                (slice(0, 1), (0.0, 0.0)), (torch.zeros(1, dtype=torch.int64, device=device), parked.pos))):
            self.set_orbits(parked, phi, 1.0, Gas(cells(), 1.0, 1.0) if with_gas else None, where, centre, 1.0)
            yield f"orbits{'' if isinstance(where, slice) else ' of some'}{', with gas' * with_gas}"
        smooth()
        yield "smoothing"
        for gamma, view in itertools.product((None, 1.0, 2.0), (window, None)):
            advance(gamma, view)
            yield f"steps: gamma {gamma}{'' if view else ', drawing nothing'}"
        self.measure(parked, phi, Push(0.0), (0.0, 0.0), 0.0)
        yield "what is conserved"

    def _uses_block_local(self, tile):
        if self._block_local is not None:
            return self._block_local
        return ti.lang.impl.current_cfg().arch == ti.cuda and tile <= taichi_grid.MAX_LOCAL_TILE

    def deposit(self, pos: torch.Tensor, mass: torch.Tensor, n: int, density: torch.Tensor, cell_size: float,
                grid_w: int, tile: int | None = None) -> None:
        # density may be wider than the mesh (contiguous (H, >= W) buffer; Taichi needs contiguous ndarrays): the
        # kernel only indexes columns < grid_w, so only those are cleared and the padding columns stay zero
        density[:, :grid_w].zero_()
        kernel, scalars = taichi_grid.deposit_kernel, (grid_w, density.shape[0], float(cell_size))
        if tile is not None and self._uses_block_local(tile):
            kernel = taichi_grid.deposit_local_kernel
            scalars += (tile,)
        launch(kernel, (pos, mass, density), n, scalars)

    def add_deposit(self, pos: torch.Tensor, mass: torch.Tensor, density: torch.Tensor, cell_size: float, grid_w: int) -> None:
        launch(taichi_grid.deposit_kernel, (pos, mass, density), len(pos), (grid_w, density.shape[0], float(cell_size)))

    def park_disk(self, particles: Particles, x: float, y: float, radius: float, density: torch.Tensor | None = None,
                  lowest: float = 0.0) -> None:
        w, h, cell = particles.grid.width, particles.grid.height, float(particles.grid.cell_size)
        subtract = density is not None
        launch(taichi_particles.park_disk_kernel, (particles.pos, particles.vel, particles.masses, particles.escaped,
                                      density if subtract else self._dummy(torch.float32, particles.pos.device)),
               particles.num_active, (float(x), float(y), float(radius), w, h, cell), (subtract,))
        if not subtract:
            return
        x, y, radius = x / cell - 0.5, y / cell - 0.5, radius / cell        # in cells, as the kernel wants them
        columns, rows = (range(min(max(math.floor(at - radius) - 1, 0), size), min(max(math.ceil(at + radius) + 2, 0), size))
                         for at, size in ((x, w), (y, h)))
        if len(rows) and len(columns):
            # A particle reaches the centres of cells up to sqrt(2) of them away
            launch(taichi_grid.tidy_disk_kernel, (density,), len(rows),
                   (len(columns), rows.start, columns.start, float(x), float(y), radius - 1.5, float(lowest)))

    def set_orbits(self, particles: Particles, phi_pad: torch.Tensor, strength: float, gas: Gas | None,
                   where: slice | torch.Tensor, centre: tuple[float, float] | torch.Tensor, vel_mult: float,
                   drift: tuple[float, float] = (0.0, 0.0), kick: float = 0.0) -> None:
        grid, device, indexed = particles.grid, particles.pos.device, isinstance(where, torch.Tensor)
        if indexed:
            slots, centres, first, count, centre = where[:, None], centre, 0, len(where), (0.0, 0.0)
        else:
            slots, centres = self._dummy(torch.int64, device), self._dummy(torch.float32, device)
            first, count = where.start, where.stop - where.start
        rho, pressure, gas_scalars = self._pressure(gas, device)
        launch(taichi_particles.orbit_kernel, (particles.pos, particles.vel, phi_pad, slots, centres, rho, pressure), count,
               (first, grid.width, grid.height, float(grid.cell_size), float(strength), float(centre[0]), float(centre[1]),
                float(vel_mult), float(drift[0]), float(drift[1]), float(kick), particles.held_from, *gas_scalars),
               (indexed, gas is not None))

    def measure(self, particles: Particles, phi_pad: torch.Tensor, push: Push, middle: tuple[float, float], own: float,
                stride: int = 1) -> torch.Tensor:
        grid, sums = particles.grid, torch.zeros(7, dtype=torch.float64, device=phi_pad.device)
        launch(taichi_particles.measure_kernel, (particles.pos, particles.vel, particles.masses, phi_pad, sums),
               -(-particles.num_active // stride),
               (stride, grid.width, grid.height, float(grid.cell_size), float(push.dt), float(push.damping), float(push.strength),
                int(push.use_charge), *map(float, (*push.uniform, *middle, own, particles.held_from))))
        return sums

    def mark_occupied(self, pos: torch.Tensor, n: int, spacing: float, reach: float, occupied: torch.Tensor) -> None:
        launch(taichi_particles.mark_occupied_kernel, (pos, occupied), n, (*occupied.shape, float(spacing), float(reach)))

    def smooth(self, density: torch.Tensor, grid_w: int, weights: torch.Tensor, stride: int = 1) -> torch.Tensor:
        grid_h, taps = density.shape[0], len(weights)
        cols = grid_w // stride
        for along_x, rows, size in ((True, grid_h, grid_w), (False, grid_h // stride, grid_h)):
            smoothed = torch.empty((rows, cols), device=density.device)
            launch(taichi_grid.smooth_kernel, (density, smoothed, weights), rows, (cols, size, taps, stride), (along_x,))
            density = smoothed
        return density

    def _dummy(self, dtype, device):
        """
        A 1 x 1 array for a kernel argument that the launched specialisation never touches: Taichi needs a real one. It
        must not share memory with another argument. Where Taichi copies the arrays in and out, the copy of the untouched
        one would overwrite what the kernel wrote to the other.
        """
        key = (dtype, str(device))
        if key not in self._dummies:
            self._dummies[key] = torch.zeros((1, 1), dtype=dtype, device=device)
        return self._dummies[key]

    def _pressure(self, gas, device):
        """(density, pressure, scalars) of a Gas for a kernel. Without one, something in their place."""
        if gas is None:
            unused = self._dummy(torch.float32, device)
            return unused, unused, (1, 1, 1.0, 0.0, 0.0)
        # The pressure is a grid of its own, because a power for each of the 12 cells that a particle reads took 8 ms more at
        # 100M particles
        rho = gas.density
        return rho, pressure_of(gas, rho), (rho.shape[1], rho.shape[0], 1.0 / gas.cell_size,
                                            gas.strength / (2.0 * gas.cell_size), float(gas.floor))

    def advance(self, particles: Particles, phi_pad: torch.Tensor, density: torch.Tensor, cell_size: float, push: Push,
                gas: Gas | None = None, window: ViewWindow | None = None) -> torch.Tensor | None:
        w, h, device = particles.grid.width, particles.grid.height, phi_pad.device
        density[:, :w].zero_()
        rho, pressure, gas_scalars = self._pressure(gas, device)
        counts, view = self._dummy(torch.int32, device), (0.0, 0.0, 1.0, 1, 1)
        if window is not None:
            counts = torch.zeros((window.width, window.height), dtype=torch.int32, device=device)
            view = window
        cam_x, cam_y, scale, view_w, view_h = view
        kernel = taichi_particles.advance_kernel
        scalars = (w, h, float(cell_size), float(push.dt), float(push.damping), float(push.strength),
                   int(push.use_charge), float(push.uniform[0]), float(push.uniform[1]), *gas_scalars, *map(float, push.tool),
                   *map(float, push.walls or (0.0, 0.0, w * cell_size, h * cell_size, -1.0)), particles.held_from,
                   float(cam_x), float(cam_y), float(scale), view_w, view_h)
        if self._uses_block_local(particles.tile):
            kernel = taichi_particles.advance_local_kernel
            scalars += (particles.tile,)
        launch(kernel, (particles.pos, particles.vel, particles.masses, phi_pad, rho, pressure, density,
                        particles.escaped, counts), particles.num_active, scalars, (gas is not None, window is not None))
        return counts if window is not None else None

    def hold(self, particles: Particles, what: int, x: float, y: float, radius: float = 0.0) -> None:
        launch(taichi_particles.hold_kernel, (particles.pos, particles.vel), particles.num_active,
               (what, float(x), float(y), float(radius)))

    def splat_view(self, pos: torch.Tensor, n: int, window: ViewWindow) -> torch.Tensor:
        counts = torch.zeros((window.width, window.height), device=pos.device, dtype=torch.int32)
        if n > 0:
            launch(taichi_grid.splat_view_kernel, (pos, counts), n, (float(window.cam_x), float(window.cam_y),
                                                             float(window.scale), window.width, window.height))
        return counts

    def splat_sums(self, particles: Particles, window: ViewWindow, what: str, stride: int = 1) -> torch.Tensor:
        pos, own = particles.pos, particles.masses
        if what == "body":
            own = self._dummy(torch.int32, pos.device) if particles.ties is None else particles.ties
        sums = torch.zeros((SUMS[what], window.width, window.height), device=pos.device)
        launch(taichi_grid.splat_sums_kernel, (pos, particles.vel, own, sums), -(-particles.num_active // stride),
               (stride, float(window.cam_x), float(window.cam_y), float(window.scale), window.width, window.height,
                particles.held_from),
               (list(SUMS).index(what),))
        return sums

    def sort_keys(self, pos: torch.Tensor, n: int, tile_size: float, tiles_x: int, tiles_y: int) -> torch.Tensor:
        keys = torch.empty(n, dtype=torch.int16, device=pos.device)
        launch(taichi_grid.sort_keys_kernel, (pos, keys), n, (1.0 / tile_size, tiles_x, tiles_y))
        return keys


def make_backend(device: torch.device, choice: str = "auto") -> ParticleKernels:
    """choice: "auto" | "torch" | "taichi" (from simulation.KERNEL_BACKEND)."""
    choice = (choice or "auto").lower()
    if choice not in ("auto", "torch", "taichi"):
        raise ValueError(f'Unknown KERNEL_BACKEND {choice!r}: use "auto", "torch" or "taichi"')
    if choice == "auto":
        choice = "taichi" if taichi_shares_memory(device) else "torch"
    if choice == "taichi":
        if not taichi_shares_memory(device):
            print(f"[kernels] Warning: Taichi cannot share memory with torch device '{device}'; every kernel call "
                  "will copy through the host. Set KERNEL_BACKEND to \"auto\" or \"torch\".")
        return TaichiBackend()
    return TorchBackend()
