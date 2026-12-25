"""
Shared by the tools in this folder: the start-up the app does (same Taichi, torch and kernel selection), engine set-up,
GPU synchronisation, memory statistics and percentiles. Import it before anything from particle_mesh.
"""
import dataclasses
import math
import os
import sys

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PM_DIR)
os.chdir(PM_DIR)

from particle_mesh.runtime import bootstrap  # noqa: E402
from particle_mesh.settings import load_settings  # noqa: E402

SETTINGS = load_settings()      # this machine's
bootstrap.configure_torch_env()
bootstrap.init_taichi(SETTINGS.taichi_backend)

import torch  # noqa: E402
from particle_mesh.geometry import PHYSICS_MULTIPLIERS  # noqa: E402
from particle_mesh.physics import engine as E  # noqa: E402
from particle_mesh.physics.pm_solver import Pressure  # noqa: E402
from particle_mesh.runtime.device import get_torch_device  # noqa: E402


def add_scene_arguments(parser):
    """The options that scene_settings and build_engine take."""
    parser.add_argument("--potential", choices=E.POTENTIALS, default="gravity")
    parser.add_argument("--range", type=float, default=None, dest="force_range",
                        help="force range (default: the slider default, i.e. no screening)")
    parser.add_argument("--pressure", choices=E.PRESSURE_MODELS, default="none", help="gas pressure model")
    parser.add_argument("--physics-multiplier", type=int, choices=PHYSICS_MULTIPLIERS, help="cells of the physics mesh "
                        "this many times as large as configured (default: PHYSICS_CELL_MULTIPLIER)")


def scene_settings(args, **values):
    """This machine's settings, with those of args and with `values`; None leaves a value as it is."""
    values["physics_multiplier"] = args.physics_multiplier
    return dataclasses.replace(SETTINGS, **{name: value for name, value in values.items() if value is not None})


def particle_count(text, settings):
    """A count argument such as 1e6, capped at what the solver may hold."""
    return min(int(float(text)), settings.nbody_capacity if settings.solver == "nbody" else settings.max_particles)


def build_engine(n, args, settings):
    """The startup scene with n particles and the options of add_scene_arguments."""
    eng = E.SimulationEngine(dataclasses.replace(settings, initial_particles=n))
    if args.force_range is not None:
        eng.gravity_range = args.force_range
    eng.set_pressure_model(args.pressure)
    eng.set_potential(args.potential)          # also builds the kernel
    return eng


def describe(args, settings):
    grid = settings.grid
    return (f"device={get_torch_device()} grid={grid.width}x{grid.height} cell={grid.cell_size:g} "
            f"potential={args.potential} pressure={args.pressure} range={args.force_range or 'default'}")


def field_solve(eng):
    """A function that does one PM field solve of the engine's particles and, with gas pressure on, smooths their number
    density. The particles are deposited by the first call only, except that Coulomb with pressure also needs their number
    density, which every call deposits."""
    solver, kind, params = eng.pm_solver, eng.potential_type, eng._physics_params()
    pressure = Pressure(eng.pressure_model, eng.pressure_strength, eng.gamma)

    def solve():
        solver.solve_field(eng.particles, kind, params)
        solver.update_gas(eng.particles, kind, params, pressure)
    return solve


def _accelerator(device):
    """torch.cuda or torch.xpu; None on the CPU."""
    return None if device.type == "cpu" else getattr(torch, device.type)


def sync(device):
    if device.type != "cpu":
        _accelerator(device).synchronize()


def reset_peak_memory(device):
    if device.type != "cpu":
        _accelerator(device).reset_peak_memory_stats()


def peak_memory_gb(device):
    """Largest amount of torch memory in use since reset_peak_memory (nan on the CPU)."""
    return float("nan") if device.type == "cpu" else _accelerator(device).max_memory_allocated() / 1e9


def timing_events(device):
    """(start, end) timing events on the torch device, or None on the CPU."""
    if device.type == "cpu":
        return None
    return tuple(_accelerator(device).Event(enable_timing=True) for _ in range(2))


def percentile(values, q):
    """Nearest-rank percentile: of 100 values, 0.99 is the second largest."""
    return sorted(values)[math.ceil(q * len(values)) - 1]


def summary(milliseconds):
    """"median (p90, p99)" of a list of times."""
    median, p90, p99 = (percentile(milliseconds, q) for q in (0.5, 0.9, 0.99))
    return f"{median:6.2f} ms (p90 {p90:6.2f}, p99 {p99:6.2f})"
