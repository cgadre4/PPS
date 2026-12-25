"""
Particle-kernel backend selection. Both backends implement kernels.interface.ParticleKernels, used by the PM solver, the
particle store and the renderers.

"taichi": Taichi kernels on shared memory (torch CUDA + Taichi CUDA, or torch CPU + Taichi CPU). Fastest there. Fused:
          one pass over the particles does the whole step, the deposit for the next field solve and the frame's splat.
"torch":  pure PyTorch on the torch device (fused grid_sample CIC), one pass per task. Used for Intel XPU, where Taichi
          (Vulkan) cannot see torch memory.
"""
import taichi as ti
import torch

from particle_mesh.kernels import torch_impl as KT
from particle_mesh.kernels import taichi_impl as KTI
from particle_mesh.kernels.grid_ops import gaussian_smooth, neg_gradient, pressure_acceleration
from particle_mesh.kernels.interface import Gas, ParticleKernels, Push  # noqa: F401  (re-exported)
from particle_mesh.kernels.taichi_launch import launch
from particle_mesh.runtime.device import taichi_shares_memory, to_taichi  # noqa: F401  (re-exported)


def nbody_accel(pos, masses, kind_id, strength, spring_k_over_n, epsilon, sigma, soft2, inv_range):
    """
    Direct N-body accelerations with the fused Taichi kernel (taichi_impl.nbody_accel_kernel); returns (ax, ay)
    on pos.device. Zero-copy where Taichi shares memory with torch (CUDA, CPU). Otherwise (torch XPU + Taichi
    Vulkan) it hops through small CPU tensors: N-body counts are small (8 bytes of position per particle), so
    that hop is cheap, unlike the PM grids. This module is the only place particle Taichi kernels are launched.
    """
    N = len(pos)
    shared = taichi_shares_memory(pos.device)
    p = pos.contiguous() if shared else pos.to('cpu').contiguous()
    m = masses.contiguous() if shared else masses.to('cpu').contiguous()
    acc = torch.empty((N, 2), dtype=torch.float32, device=p.device)
    # kind and screened select a specialised kernel (Taichi template arguments, each compiled once)
    KTI.nbody_accel_kernel(p, m, acc, N, int(kind_id), strength, spring_k_over_n, epsilon, sigma, soft2, inv_range,
                           int(inv_range > 0.0))
    if not shared:
        acc = acc.to(pos.device)
    return acc[:, 0], acc[:, 1]


def _with_eager_fallback(fn, compiled):
    """Call the torch.compile'd version; if compilation fails (e.g. no C compiler for Triton), fall back to eager."""
    state = {"fn": compiled}

    def call(*args, **kwargs):
        try:
            return state["fn"](*args, **kwargs)
        except Exception as e:
            if state["fn"] is fn:
                raise
            print(f"[kernels] torch.compile unavailable ({type(e).__name__}: {str(e).splitlines()[0][:120]}); "
                  "using eager PyTorch")
            state["fn"] = fn
            return fn(*args, **kwargs)
    return call


class TorchBackend:
    name = "torch"
    fused = False

    def __init__(self, use_compile=False):
        self._build_stencil = KT.cic_stencil
        self._gather = KT.gather_integrate
        self._splat = KT.splat_view
        if use_compile:
            self._build_stencil = _with_eager_fallback(KT.cic_stencil, torch.compile(KT.cic_stencil, dynamic=True))
            self._gather = _with_eager_fallback(KT.gather_integrate, torch.compile(KT.gather_integrate, dynamic=True))
            self._splat = _with_eager_fallback(KT.splat_view, torch.compile(KT.splat_view, dynamic=True))
            self.name = "torch+compile"
        self._stencil = None        # (positions, their version, other arguments, CICStencil) of the last deposit

    def _stencil_for(self, pos, n, cell_size, grid_w, grid_h):
        """The CIC stencil of these positions. A step's deposits and its gather share one: it is kept until advance()
        and reused as long as nobody wrote to the positions."""
        args = (n, cell_size, grid_w, grid_h)
        if self._stencil is not None:
            known, version, known_args, stencil = self._stencil
            if known is pos and version == pos._version and known_args == args:
                return stencil
        stencil = self._build_stencil(pos, *args)
        self._stencil = (pos, pos._version, args, stencil)
        return stencil

    def deposit(self, pos, mass, n, density, cell_size, grid_w, tile=None):
        KT.deposit(self._stencil_for(pos, n, cell_size, grid_w, density.shape[0]), mass, n, density)

    def smooth(self, density, grid_w, weights):
        return gaussian_smooth(density[:, :grid_w], weights)

    def advance(self, particles, phi_pad, density, cell_size, push, gas=None, window=None):
        n, w, h = particles.num_active, particles.grid_w, particles.grid_h
        fx, fy = KT.force_buffers(h, w, phi_pad.device)
        neg_gradient(phi_pad[:, :w], fx, fy, cell_size, prescaled=True)
        accel_x = accel_y = None
        if gas is not None:
            accel_x, accel_y = pressure_acceleration(gas, cell_size, *KT.force_buffers(h, w, phi_pad.device, "accel"))
        self._gather(self._stencil_for(particles.pos, n, cell_size, w, h), particles.pos, particles.vel,
                     particles.masses, n, fx, fy, push.dt, push.damping, push.use_charge, push.strength, accel_x,
                     accel_y, push.uniform)
        self._stencil = None

    def splat_view(self, pos, n, window):
        return self._splat(pos, n, *window)

    def sort_keys(self, pos, n, tile_size, tiles_x, tiles_y):
        return KT.sort_keys(pos, n, tile_size, tiles_x, tiles_y)


class TaichiBackend:
    name = "taichi"
    fused = True

    def __init__(self, block_local=None):
        """block_local: deposit through shared memory (taichi_impl.BLOCK; CUDA only). None: wherever it runs."""
        self._block_local = block_local
        self._dummies = {}

    def _uses_block_local(self, tile):
        if self._block_local is not None:
            return self._block_local
        return ti.lang.impl.current_cfg().arch == ti.cuda and tile <= KTI.MAX_LOCAL_TILE

    def deposit(self, pos, mass, n, density, cell_size, grid_w, tile=None):
        # density may be wider than the mesh (contiguous (H, >= W) buffer; Taichi needs contiguous ndarrays): the
        # kernel only indexes columns < grid_w, so only those are cleared and the padding columns stay zero
        density[:, :grid_w].zero_()
        kernel, scalars = KTI.deposit_kernel, (grid_w, density.shape[0], float(cell_size))
        if tile is not None and self._uses_block_local(tile):
            kernel = KTI.deposit_local_kernel
            scalars += (tile,)
        launch(kernel, (pos, mass, density), n, scalars)

    def park_disk(self, particles, x, y, radius):
        launch(KTI.park_disk_kernel, (particles.pos, particles.vel, particles.escaped), particles.num_active,
               (float(x), float(y), float(radius)))

    def smooth(self, density, grid_w, weights):
        rows, radius = density.shape[0], len(weights) // 2
        for along_x in (True, False):
            smoothed = torch.empty((rows, grid_w), device=density.device)
            launch(KTI.smooth_kernel, (density, smoothed, weights), rows, (grid_w, radius), (along_x,))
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

    def advance(self, particles, phi_pad, density, cell_size, push, gas=None, window=None):
        w, h, device = particles.grid_w, particles.grid_h, phi_pad.device
        density[:, :w].zero_()
        gas_model, rho, gas_scalars = KTI.NO_GAS, self._dummy(torch.float32, device), (0.0, 1.0, 0.0)
        if gas is not None:
            gas_model = KTI.ISOTHERMAL if gas.gamma == 1.0 else KTI.POLYTROPIC
            rho, gas_scalars = gas.density, (gas.strength / (2.0 * cell_size), float(gas.gamma), float(gas.floor))
        counts, view = self._dummy(torch.int32, device), (0.0, 0.0, 1.0, 1, 1)
        if window is not None:
            counts = torch.zeros((window.width, window.height), dtype=torch.int32, device=device)
            view = window
        cam_x, cam_y, scale, view_w, view_h = view
        kernel = KTI.advance_kernel
        scalars = (w, h, float(cell_size), float(push.dt), float(push.damping), float(push.strength),
                   int(push.use_charge), float(push.uniform[0]), float(push.uniform[1]), *gas_scalars, float(cam_x),
                   float(cam_y), float(scale), view_w, view_h)
        if self._uses_block_local(particles.tile):
            kernel = KTI.advance_local_kernel
            scalars += (particles.tile,)
        launch(kernel, (particles.pos, particles.vel, particles.masses, phi_pad, rho, density, particles.escaped,
                        counts), particles.num_active, scalars, (gas_model, window is not None))
        return counts if window is not None else None

    def splat_view(self, pos, n, window):
        counts = torch.zeros((window.width, window.height), device=pos.device, dtype=torch.int32)
        if n > 0:
            launch(KTI.splat_view_kernel, (pos, counts), n, (float(window.cam_x), float(window.cam_y),
                                                             float(window.scale), window.width, window.height))
        return counts

    def sort_keys(self, pos, n, tile_size, tiles_x, tiles_y):
        keys = torch.empty(n, dtype=torch.int16, device=pos.device)
        launch(KTI.sort_keys_kernel, (pos, keys), n, (1.0 / tile_size, tiles_x, tiles_y))
        return keys


def make_backend(device, choice="auto", use_compile=False):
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
    return TorchBackend(use_compile=use_compile)
