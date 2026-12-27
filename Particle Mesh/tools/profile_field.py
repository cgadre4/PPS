"""
Profiler view of the PM field solve: which device kernels one solve launches and how long each takes.

    uv run python tools/profile_field.py [count] [--calls N] [--potential P] [--range R] [--pressure M]
                                         [--physics-multiplier M]
    e.g.  uv run python tools/profile_field.py 1e6

Heaviest kernels first, as time and launches per solve; Taichi's kernels are listed too, under their own names. Only trust
the times on an idle GPU, and A/B them back to back (tools/bench_frame.py --solve-only) before acting on them.
"""
import argparse

from torch.profiler import ProfilerActivity, profile

import _common as C  # first: starts Taichi and torch the way the app does


def _activities(device):
    acts = [ProfilerActivity.CPU]
    if device.type == "cuda":
        acts.append(ProfilerActivity.CUDA)
    elif device.type == "xpu" and hasattr(ProfilerActivity, "XPU"):
        acts.append(ProfilerActivity.XPU)
    return acts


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


def main(argv=None):
    """argv: the arguments; default: those of the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("count", nargs="?", default="1e6", help="particle count")
    parser.add_argument("--calls", type=int, default=20, help="profiled field solves")
    C.add_scene_arguments(parser)
    args = parser.parse_args(argv)

    settings = C.scene_settings(args, solver="pm")
    n = C.particle_count(args.count, settings)
    eng = C.build_engine(n, args, settings)
    print(f"{C.describe(args, settings)} particles={n:,d} convolution={eng.pm_solver.convolution.name}")
    if eng.device.type not in ("cuda", "xpu"):
        print("no GPU device: nothing to profile")
        return
    solve = C.field_solve(eng)
    for _ in range(3):
        solve()
    C.sync(eng.device)
    with profile(activities=_activities(eng.device)) as prof:
        for _ in range(args.calls):
            solve()
        C.sync(eng.device)

    rows = _device_kernels(prof)
    total = sum(t for _, _, t in rows)
    print(f"\nDevice kernels of {args.calls} solves: {total / args.calls:.2f} ms per solve")
    print(f"{'ms/solve':>9} {'launches/solve':>15}  kernel")
    for name, count, t in rows[:25]:
        print(f"{t / args.calls:9.3f} {count / args.calls:15.2f}  {name[:110]}")


if __name__ == "__main__":
    main()
