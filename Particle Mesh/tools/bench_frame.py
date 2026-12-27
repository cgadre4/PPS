"""
Frame-time benchmark on an offscreen window: medians and percentiles over the frames.

    uv run python tools/bench_frame.py [counts...] [--present] [--zoom Z] [--field] [--frames N] [--warmup N]
                                       [--solver pm|nbody] [--potential P] [--range R] [--pressure M]
                                       [--physics-multiplier M] [--render-multiplier M]
                                       [--overlap auto|on|off] [--upload-heap auto|off] [--solve-only] [--app]
    e.g.  uv run python tools/bench_frame.py 1e6 16e6 --present
          uv run python tools/bench_frame.py 1e6 --solve-only         (PM field solve only)
          uv run python tools/bench_frame.py 1e6 --pressure isothermal
          uv run python tools/bench_frame.py 1e6 --present --physics-multiplier 2 --render-multiplier 2
          uv run python tools/bench_frame.py 1e6 --zoom 4             (zoomed-in camera: most particles off screen)
          uv run python tools/bench_frame.py 1e4 2e4 --solver nbody   (direct N-body step + circles)

What the columns mean (the GPU is synchronised after each step and each present, never inside a frame):
  step     engine.step, including the splat of the view when the kernels are fused (Taichi backend).
  present  the rest of the frame, serially: splat if the step did none, colours, readback, GGUI's hand-off.
  frame    both together as the app runs them, with overlapped frames where the app uses them: wall clock per frame.

window.show() needs a visible window, so without --present the frame ends at GGUI's hand-off. --present adds a stand-in:
reading the window's depth buffer, which makes GGUI draw the frame. It overstates show() somewhat, because it also copies
the depth buffer (33 MB at 4K) and waits for queued GPU work.

--upload-heap off measures without the app's hold on the small CPU-visible GPU heap (runtime.upload_heap).

Always A/B performance changes back to back (e.g. against a git worktree of master), never against stored numbers.
"""
import argparse
import dataclasses
import functools
import time

import taichi as ti
import torch

import _common as C  # first: starts Taichi and torch the way the app does
from _offscreen import OffscreenWindow
from particle_mesh.app import build_app, overlaps_frames
from particle_mesh.geometry import RENDER_MULTIPLIERS
from particle_mesh.render.camera import SimulationCamera
from particle_mesh.render.circle_renderer import CircleRenderer
from particle_mesh.render.mesh_renderer import MeshRenderer
from particle_mesh.render.themes import THEMES
from particle_mesh.runtime.device import get_torch_device
from particle_mesh.runtime.upload_heap import hold_upload_heap
from particle_mesh.view_state import ViewState

OVERLAP = {"auto": "auto", "on": True, "off": False}
UPLOAD_HEAP = {"auto": "auto", "off": False}


def bench_solve(eng, calls, warmup=10):
    """Milliseconds of each PM field solve (FFTs, kernel, pressure when on; no deposit), timed with device events, and
    the peak memory. The A/B gate for FFT-path changes: without particles and rendering it is less noisy."""
    solve = C.field_solve(eng)
    for _ in range(warmup):
        solve()
    C.sync(eng.device)
    C.reset_peak_memory(eng.device)
    times = []
    for _ in range(calls):
        events = C.timing_events(eng.device)
        if events is None:
            start = time.perf_counter()
            solve()
            times.append((time.perf_counter() - start) * 1e3)
        else:
            start, end = events
            start.record()
            solve()
            end.record()
            end.synchronize()
            times.append(start.elapsed_time(end))
    return times, C.peak_memory_gb(eng.device)


class Scene:
    """An engine, a camera and an offscreen canvas, drawn the way App.frame does, without input and panel."""

    def __init__(self, eng, window, args):
        self.eng = eng
        self.canvas = window.get_canvas()
        self.colors = torch.tensor(THEMES["Standard Theme"], dtype=torch.float32, device=eng.device)
        settings = eng.settings
        self.dt = 1.0 / settings.fps_target
        self.camera = SimulationCamera(settings.width, settings.height, eng.universe_w, eng.universe_h)
        self.camera.zoom_around_mouse(settings.width / 2.0, settings.height / 2.0, args.zoom)
        self.circles = CircleRenderer(settings.circle_buffer_size) if not eng.solver.has_field else None
        self.overlap = self.circles is None and overlaps_frames(OVERLAP[args.overlap], eng)
        self.serial = MeshRenderer(eng.kernels, settings, overlap=False)
        self.overlapped = MeshRenderer(eng.kernels, settings, overlap=True) if self.overlap else self.serial
        self._window = window
        self.view = ViewState.from_settings(settings)
        self.view.show_field = args.field
        self._depth = None
        if args.present:
            from taichi.ui.staging_buffer import get_depth_ndarray
            self._depth = get_depth_ndarray(window.window)

    def step(self):
        """Returns the step's splat, or None."""
        window = None if self.circles is not None else self.serial.window(self.camera)
        return self.eng.step(self.dt, window)

    def draw(self, renderer, counts):
        if self.circles is not None:
            self.circles.render_nbody(self.canvas, self.eng, self.camera, self.colors)
        else:
            renderer.render_pm(self.canvas, self.eng, self.camera, self.colors, self.view, counts)
        if self._depth is not None:
            self._window.window.copy_depth_buffer_to_ndarray(self._depth.arr)


def bench_frame(scene, frames, warmup):
    """Milliseconds of every (step, present, frame); see the module docstring."""
    device = scene.eng.device

    def timed(fn, *args):
        start = time.perf_counter()
        result = fn(*args)
        return result, (time.perf_counter() - start) * 1e3

    def synced(fn, *args):
        result = fn(*args)
        C.sync(device)
        return result

    for _ in range(warmup):
        scene.draw(scene.serial, scene.step())
    C.sync(device)
    C.reset_peak_memory(device)
    steps, presents, whole = [], [], []
    for _ in range(frames):
        # Only torch is synchronised. Blocking on GGUI's Vulkan queue too idles the shared GPU and slowed the next XPU
        # step by ~25% in measurements; the app's own loop does not block like that either.
        counts, ms = timed(synced, scene.step)
        steps.append(ms)
        presents.append(timed(synced, scene.draw, scene.serial, counts)[1])
        del counts
    for k in range(frames + 5):         # the first frames fill the pipeline
        ms = timed(lambda: scene.draw(scene.overlapped, scene.step()))[1]
        if k >= 5:
            whole.append(ms)
    C.sync(device)
    return steps, presents, whole


def bench_app(n, frames, settings, upload_heap):
    """Milliseconds of every App.frame (input, step, render, overlays, ImGui panel) on an offscreen window."""
    # Not read back: the frame is built and uploaded, but not drawn, which is where the measurement ends
    window = functools.partial(OffscreenWindow, read_back=False)
    app = build_app(dataclasses.replace(settings, initial_particles=n, nbody_initial_particles=n, start_scene="rectangle",
                                        hold_upload_heap=upload_heap), window)
    times = []
    for k in range(frames + 5):
        start = time.perf_counter()
        app.frame()
        if k >= 5:
            times.append((time.perf_counter() - start) * 1e3)
    C.sync(app.engine.device)
    return times, app.engine


@functools.cache
def bench_window(width, height):
    """The offscreen window. GGUI allows one per process, so several calls of main() share it."""
    return ti.ui.Window("bench", (width, height), show_window=False)


def main(argv=None):
    """argv: the arguments; default: those of the command line."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("counts", nargs="*", default=["1e6", "2e6", "4e6"], help="particle counts")
    parser.add_argument("--present", action="store_true", help="add the show() stand-in to every frame")
    parser.add_argument("--zoom", type=float, default=1.0, help="camera zoom (1 = default view)")
    parser.add_argument("--field", action="store_true", help="also draw the force arrows")
    parser.add_argument("--frames", type=int, default=100, help="frames (or field solves) to time")
    parser.add_argument("--warmup", type=int, default=60, help="frames before the timing starts")
    parser.add_argument("--render-multiplier", type=int, choices=RENDER_MULTIPLIERS,
                        help="render cells this many screen pixels wide (default: RENDER_CELL_MULTIPLIER)")
    parser.add_argument("--solver", choices=("pm", "nbody"), default="pm", help="solver to time (default pm)")
    parser.add_argument("--overlap", choices=tuple(OVERLAP), default="auto", help="overlapped frames (default: as the app)")
    parser.add_argument("--upload-heap", choices=tuple(UPLOAD_HEAP), default="auto",
                        help="hold the small CPU-visible GPU heap (default: where the app would)")
    parser.add_argument("--solve-only", action="store_true", help="time only the PM field solve, with device events")
    parser.add_argument("--app", action="store_true",
                        help="time the whole App.frame instead (one count; default scene). For A/B only: offscreen, "
                             "GGUI's work is never presented, which stalls the shared GPU on the B390")
    C.add_scene_arguments(parser)
    args = parser.parse_args(argv)
    settings = C.scene_settings(args, solver=args.solver, render_multiplier=args.render_multiplier)
    print(f"{C.describe(args, settings)} view={settings.view.width}x{settings.view.height} zoom={args.zoom} "
          f"field={args.field} solver={args.solver}")

    if args.app:
        times, eng = bench_app(C.particle_count(args.counts[0], settings), args.frames, settings,
                               UPLOAD_HEAP[args.upload_heap])
        print(f"{eng.num_active:>11,d}  kernels={eng.kernels.name:6s}  App.frame {C.summary(times)}")
        return

    window = None
    if not args.solve_only:
        # Before the window and only for PM, as in build_app; released at exit
        hold = hold_upload_heap(UPLOAD_HEAP[args.upload_heap], get_torch_device()) if args.solver == "pm" else None
        print(f"upload heap: {f'holding {hold.held_bytes >> 20} of {hold.heap_bytes >> 20} MiB' if hold else 'not held'}")
        window = bench_window(settings.width, settings.height)
    for count in args.counts:
        n = C.particle_count(count, settings)
        eng = C.build_engine(n, args, settings)
        head = f"{n:>11,d}  kernels={eng.kernels.name:6s}"
        if args.solve_only:
            times, peak = bench_solve(eng, args.frames)
            print(f"{head}  solve {C.summary(times)}  peak {peak:5.2f} GB")
        else:
            scene = Scene(eng, window, args)
            steps, presents, whole = bench_frame(scene, args.frames, args.warmup)
            fps = 1e3 / C.percentile(whole, 0.5)
            print(f"{head}  step {C.summary(steps)}  present {C.summary(presents)}\n{'':11}  "
                  f"frame{' (overlapped)' if scene.overlap else ''} {C.summary(whole)}  ~{fps:.0f} FPS  "
                  f"peak {C.peak_memory_gb(eng.device):5.2f} GB")
            del scene
        del eng


if __name__ == "__main__":
    main()
