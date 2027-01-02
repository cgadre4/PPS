"""
Process bootstrap: the torch allocator environment and Taichi initialisation.

This is the only module that calls ti.init / ti.reset. init_taichi() is idempotent and must run before a
SimulationEngine (kernels.make_backend reads the active arch) is built.
"""
import os
from typing import Any

import taichi as ti
import torch

from particle_mesh.runtime import taichi_texts
from particle_mesh.runtime.device import torch_build_hint


def configure_torch_env() -> None:
    """Expandable segments reduce VRAM fragmentation on CUDA. Only set it for CUDA builds: newer PyTorch applies
    the same setting to Intel XPU, where it measured ~15-20% slower. The allocator reads it at its first allocation,
    so calling this after `import torch` but before any tensor still takes effect."""
    if torch.version.cuda:
        os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")


def is_initialized() -> bool:
    return bool(ti.lang.impl.get_runtime().prog)


def init_taichi(preferred: str | None = None) -> object:
    """Initialise Taichi on the best available arch (CUDA when torch sees CUDA, else Vulkan -> OpenGL -> CUDA -> CPU).
    preferred: the name of the one to try first (settings.taichi_backend). Returns the active arch; a no-op if Taichi is
    already initialised."""
    taichi_texts.shorten()
    if is_initialized():
        return ti.lang.impl.current_cfg().arch
    arch_map = {
        "cuda": ti.cuda,
        "vulkan": ti.vulkan,
        "opengl": ti.opengl,
        "cpu": ti.cpu
    }
    candidates = []
    if preferred and str(preferred).lower() in arch_map:
        candidates.append(arch_map[str(preferred).lower()])

    # Priority hierarchy:
    # If CUDA is detected, try CUDA first.
    # Otherwise (Intel Arc / Panther Lake B390 / AMD), try Vulkan GPU first!
    if torch.cuda.is_available():
        gpu_order = [ti.cuda, ti.vulkan, ti.opengl, ti.cpu]
    else:
        gpu_order = [ti.vulkan, ti.opengl, ti.cuda, ti.cpu]

    for arch in gpu_order:
        if arch not in candidates:
            candidates.append(arch)

    for arch in candidates:
        try:
            if arch == ti.cuda:
                # Taichi only holds small buffers here (particle state lives in torch), so a fixed 0.5 GB pool
                # instead of 15% of VRAM gives torch 1-3 GB back on CUDA cards (AUDIT §8 F41)
                ti.init(arch=arch, device_memory_GB=0.5)
            else:
                ti.init(arch=arch)

            actual_arch = ti.lang.impl.current_cfg().arch
            # Taichi internally falls back to CPU (x64) without raising an exception if CUDA driver is missing
            if arch != ti.cpu and actual_arch == ti.cpu:
                print(f"[Taichi] Requested {arch} but driver fell back to CPU. Trying next backend...")
                ti.reset()
                continue

            print(f"[Taichi] Successfully initialized GPU backend: {actual_arch}")
            return actual_arch
        except Exception as e:
            print(f"[Taichi] Failed to initialize {arch}: {e}")
            continue

    raise RuntimeError("[Taichi] Failed to initialize any backend")


def print_status(engine: Any) -> None:
    """Startup banner: Taichi arch, torch device/version and the particle-kernel backend in use. engine: a
    physics.engine.SimulationEngine, which this layer cannot import."""
    settings, grid = engine.settings, engine.grid
    print("=" * 65)
    print("                    HARDWARE & COMPUTE STATUS                     ")
    print("=" * 65)
    arch = ti.lang.impl.current_cfg().arch
    print(f"  Taichi Backend:   {arch}{'' if arch == ti.cpu else ' (GPU Accelerated)'}")
    print(f"  PyTorch Device:   {engine.device}")
    print(f"  PyTorch Version:  {torch.__version__}")
    xpu_ok = hasattr(torch, "xpu") and torch.xpu.is_available()
    print(f"  Intel XPU Active: {xpu_ok}")
    print(f"  Particle Kernels: {engine.kernels.name}")
    print(f"  Config Profile:   {settings.profile} (mesh {grid.width}x{grid.height}, window "
          f"{settings.width}x{settings.height}, max {settings.max_particles:,} particles)")
    if not xpu_ok and engine.device.type == "cpu":
        print("  [NOTE] PyTorch is performing FFTs on CPU cores.")
        print(f"         Mesh: {grid.width}x{grid.height} cells.")
        print("         Consider a larger PHYSICS_CELL_MULTIPLIER if CPU usage is too high.")
    hint = torch_build_hint(engine.device)
    if hint:
        print(f"  [WARNING] Running on CPU: {hint}")
    print("=" * 65)
