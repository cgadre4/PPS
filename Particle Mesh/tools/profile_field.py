"""
Profiler view of the PM field solve: which device kernels one solve launches and how long each takes, plus the
FFT facts the FFT-path decisions in AUDIT.md §11 depend on.

    uv run python tools/profile_field.py [count] [--calls N] [--potential P] [--pressure M]
    e.g.  uv run python tools/profile_field.py 1e6

Prints:
- the device kernels of `calls` field solves (per-solve launch count, total and per-solve time), heaviest first;
- the memory layout (strides) of the padded spectrum, against the cached kernel K_eff's;
- how many device kernels one column FFT launches at length S (the isolated size) and at S / 2, i.e. the number of
  cuFFT passes: the even/odd column split only pays if the half length takes fewer passes.

Launch counts and strides do not depend on GPU load; the times do, so only trust them on an idle GPU and A/B
them back to back against master (tools/bench_frame.py --solve-only) before acting on them.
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


def _field_solver(solver):
    """solver._compute_field with keep_spectrum when this checkout's solver has it (master's does not), so the
    same tool can A/B a master worktree against a branch."""
    import inspect
    takes_keep = "keep_spectrum" in inspect.signature(solver._compute_field).parameters

    def call(*args, keep_spectrum=False):
        if takes_keep:
            return solver._compute_field(*args, keep_spectrum=keep_spectrum)
        return solver._compute_field(*args)
    return call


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


def _launches(device, fn, warmup=2):
    for _ in range(warmup):
        fn()
    _sync(device)
    with profile(activities=_activities(device)) as prof:
        fn()
        _sync(device)
    return sum(c for _, c, _ in _device_kernels(prof))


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
    pressure_on = args.pressure != "none" and eng.pressure_strength > 1e-5
    keep = pressure_on and args.potential != "coulomb"
    stencil = s.kernels.prepare(eng.pos, eng.num_active, s.cell_size, s.grid_w, s.grid_h)
    compute_field = _field_solver(s)

    def solve():
        compute_field(stencil, eng.pos, eng.masses, eng.num_active, args.potential, params, keep_spectrum=keep)
        if pressure_on:
            s._apply_pressure(stencil, eng.pos, eng.masses, eng.num_active, args.potential, params, args.pressure,
                              eng.pressure_strength, eng.gamma)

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

    sz, m = s.isolated_size, s.isolated_size // 2 + 1
    if hasattr(s, "_row_pad"):
        spectrum = s._padded_rfft(s._row_pad)
    else:                                     # master: the solver padded with n=
        spectrum = s._padded_rfft(s.density_grid)
    print(f"\npadded spectrum {tuple(spectrum.shape)} strides {spectrum.stride()};  "
          f"K_eff strides {s._K_eff.stride() if s._K_eff is not None else None}")
    del spectrum

    half = sz // 2
    full_in = torch.zeros((sz, m), dtype=torch.complex64, device=dev)
    half_in = torch.zeros((half, m), dtype=torch.complex64, device=dev)
    n_full = _launches(dev, lambda: torch.fft.fft(full_in, dim=0))
    n_half = _launches(dev, lambda: torch.fft.fft(half_in, dim=0))
    print(f"column fft launches: length {sz}: {n_full} kernel(s); length {half}: {n_half} kernel(s)")


if __name__ == "__main__":
    main_()
