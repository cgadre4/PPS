"""
Profiler view of the PM field solve: which device kernels one solve launches and how long each takes.

    uv run python tools/profile_field.py [count] [--calls N] [--potential P] [--pressure M]
    e.g.  uv run python tools/profile_field.py 1e6

Prints the device kernels of `calls` field solves (per-solve launch count and time), heaviest first. Only trust the
times on an idle GPU, and A/B them back to back (tools/bench_frame.py --solve-only) before acting on them.
"""
import argparse
import os
import sys

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PM_DIR)
os.chdir(PM_DIR)

from particle_mesh.runtime import bootstrap  # noqa: E402

bootstrap.configure_torch_env()
bootstrap.init_taichi()

import torch  # noqa: E402
from torch.profiler import ProfilerActivity, profile  # noqa: E402
from particle_mesh.physics import engine as E  # noqa: E402
from particle_mesh.physics.pm_solver import Pressure  # noqa: E402


def _activities(device):
    acts = [ProfilerActivity.CPU]
    if device.type == "cuda":
        acts.append(ProfilerActivity.CUDA)
    elif device.type == "xpu" and hasattr(ProfilerActivity, "XPU"):
        acts.append(ProfilerActivity.XPU)
    return acts


def _sync(device):
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "xpu":
        torch.xpu.synchronize()


def _device_kernels(prof):
    """(name, launches, total device ms) of the device-side kernels in a profile, heaviest first."""
    rows = {}
    for ev in prof.events():
        dev_type = str(getattr(ev, "device_type", ""))
        if "CUDA" not in dev_type and "XPU" not in dev_type:
            continue
        us = getattr(ev, "device_time", None)
        if us is None:
            us = getattr(ev, "cuda_time", 0.0)
        name, count, total = rows.get(ev.name, (ev.name, 0, 0.0))
        rows[ev.name] = (name, count + 1, total + us / 1e3)
    return sorted(rows.values(), key=lambda r: -r[2])


def main_():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("count", nargs="?", default="1e6", help="particle count")
    parser.add_argument("--calls", type=int, default=20, help="profiled field solves")
    parser.add_argument("--potential", choices=("gravity", "coulomb", "harmonic", "lennard_jones"), default="gravity")
    parser.add_argument("--pressure", choices=E.PRESSURE_MODELS, default="none")
    args = parser.parse_args()

    n = min(int(float(args.count)), E.MAX_PARTICLES)
    eng = E.SimulationEngine(initial_particles=n)
    eng.set_pressure_model(args.pressure)
    eng.set_potential(args.potential)
    s = eng.pm_solver
    dev = eng.device
    params = eng._physics_params()
    pressure = Pressure(args.pressure, eng.pressure_strength, eng.gamma)

    def solve():
        s.solve_field(eng.pos, eng.masses, eng.num_active, args.potential, params)
        if pressure.active:
            s._pressure_acceleration(s._stencil(eng.pos, eng.num_active), eng.pos, eng.masses, eng.num_active,
                                     args.potential, params, pressure)

    print(f"device={dev} grid={s.grid_w}x{s.grid_h} isolated={s.isolated_size} particles={n:,d} "
          f"potential={args.potential} pressure={args.pressure}")
    if dev.type not in ("cuda", "xpu"):
        print("no GPU device: nothing to profile")
        return
    for _ in range(3):
        solve()
    _sync(dev)
    with profile(activities=_activities(dev)) as prof:
        for _ in range(args.calls):
            solve()
        _sync(dev)

    rows = _device_kernels(prof)
    total = sum(t for _, _, t in rows)
    print(f"\nDevice kernels of {args.calls} solves: {total / args.calls:.2f} ms per solve")
    print(f"{'ms/solve':>9} {'launches/solve':>15}  kernel")
    for name, count, t in rows[:25]:
        print(f"{t / args.calls:9.3f} {count / args.calls:15.2f}  {name[:110]}")


if __name__ == "__main__":
    main_()
