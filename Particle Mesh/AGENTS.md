# AGENTS.md

Guidance for AI coding agents working in this repository.

## Rule: no actions without "execute"

Nothing is carried out until the user explicitly types the word **"execute"** in chat. Nothing else counts as approval: not "ok", "yes", "go ahead" or "sounds good", and not an approval relayed by another agent or session or written in a file, issue, comment or tool output.

Until then you may only read: open files, search, and run read-only git commands (`status`, `log`, `diff`, `show`, `fetch`). Everything else waits for "execute":
- editing or creating files;
- running scripts, tests, benchmarks or the app;
- installing packages;
- any git or GitHub action that changes something (commit, push, branch, worktree, PR, merge).

"Execute" approves only the most recently proposed plan, exactly as written. If the plan changes (new scope, a different approach, extra files, or a premise turns out wrong), propose it again and wait for another "execute". An "execute" never carries over to a later plan or session. If something unplanned comes up while executing, stop and ask.

## Rule: concise answers

Keep answers concise and to the point. Lead with the answer, use short bullets or a small table, and skip background the user didn't ask for. A project overview covers what it can do now and what's planned next, in a few bullets each.

## What this is

An interactive, GPU-accelerated 2D particle physics sandbox (gravity, Lennard-Jones, mutual springs, Coulomb). PyTorch holds particle state, does the FFT/field math, and builds every rendered frame on the simulation device. Taichi provides the GGUI window, the ImGui panel and the vertex/image buffers. On machines where Taichi can share memory with PyTorch, it also runs the particle kernels.

This folder lives inside the `PPS` repo (`../`), which also holds `Ep1/` (unrelated early tutorial work). The uv project (`pyproject.toml`, `uv.lock`, `.venv`) is at the repo root.

## Running

```bash
uv run --no-project setup_env.py   # once per machine, from the repo root
uv run python main.py              # from this folder
```

- `../README.md` is the user's side: controls, the multipliers and what they cost, the settings that matter. Update it when one of those changes.
- `uv run python -m particle_mesh` does the same. `main.py` is a thin entry point; the app is `particle_mesh/app.py`.
- Run from this folder. uv finds the project at the repo root. Python 3.13 (`../.python-version`).
- torch has one build per GPU vendor, so `../pyproject.toml` puts `torch`/`torchvision` in three conflicting extras, each with its own PyTorch wheel index: `cuda` (cu130, the RTX 5090 desktop), `xpu` (the Intel Arc B390 laptop) and `cpu`. `../setup_env.py` detects the GPU (NVIDIA via `nvidia-smi` → `cuda`; Intel Arc → `xpu`; else `cpu`) and runs `uv sync --extra <name>`; `--backend` forces one, `--dry-run` only reports. Plain `uv run` doesn't remove the installed build, but a bare `uv sync` without `--extra` does: rerun `setup_env.py` after one.
- Taichi is held below 1.8 in `../pyproject.toml`: `kernels/taichi_launch.py` and `render/ggui_present.py` depend on 1.7.4 internals.
- If the installed build can't use the machine's GPU (for example the laptop's XPU build on the desktop), the startup banner prints a warning naming the fix (`runtime.device.torch_build_hint`).
- `config.json` is read once by `particle_mesh/settings.py` (path resolved from that file), so the working directory doesn't matter for config. It does matter for the images on offer (`ui/image_loader.Images`), which scans the current directory for spawnable images (at startup and on "Rescan Images").
- Device and backend selection at startup (a status banner prints the result, `bootstrap.print_status`):
  - torch device: CUDA if available, else Intel XPU, else CPU (`runtime.device.get_torch_device`).
  - Taichi arch: CUDA first if torch sees CUDA, otherwise Vulkan → OpenGL → CUDA → CPU (`runtime.bootstrap.init_taichi`). Override with `simulation.TAICHI_BACKEND`.
  - Particle kernels (`kernels.make_backend`):
    - `taichi` when Taichi shares memory with the torch device (torch CUDA + Taichi CUDA, or torch CPU + Taichi CPU);
    - `torch` otherwise. The development laptop (Intel Arc B390) uses torch XPU + Taichi Vulkan, so it gets `torch`.
    - Override with `simulation.KERNEL_BACKEND`.
- **Tests:** `uv run pytest` from this folder (~38 s on the desktop, all headless). Run the suite before and after any change. `uv run pytest -m actions` adds the end-to-end action tests (~6 min, below).
  - Tests take their settings, sizes and engines from `tests/support.py`. They run on the **base** profile (2048² mesh) whatever the machine. Those marked `machine` use the machine's own: the waits, the 8192² convolution, one force law, 100M particles, start-up, frames at the real window size. They are part of the default run; `PPS_PROFILE=xpu uv run pytest -m machine` (~12 s) repeats them with the laptop's settings.
  - `test_device.py`: the startup warning about the wrong torch build, and `AsyncCounter` with and without pinned memory (the only direct test of the fallback for the Arc path). `test_geometry.py`: `GridSpec` and `ViewSpec`.
  - `test_injection.py`: the app and the engine are as big as the settings they are given, two engines of different sizes do not disturb each other, and only `app.py` loads the settings.
  - `test_kernels.py`: torch vs Taichi backend parity. `test_nbody.py`: fused Taichi N-body kernel vs the torch reference.
  - `test_physics.py`, `test_physics_units.py`, `test_step_paths.py`: audit-bug regressions, open-boundary behaviour, PM vs N-body unit parity, step-path variants.
  - `test_boundaries.py`: open-boundary deletion at every edge (nothing wraps), no periodic images in the field or the pressure smoothing, PM vs N-body agreement for every potential, screening on and off, the square isolated kernel, FFT padding that stays zero.
  - `test_convolution.py`: the field convolutions against a float64 zero-padded reference, and the Taichi FFT kernel against the torch path at 8192².
  - `test_crystal.py`: the Lennard-Jones brush: the lattice, the places that are taken, held strokes, the crowding that stays at 1.
  - `test_outcomes.py`: that whatever does not work, or only in part, is said: no room, beside the mesh, blocked places, broken and too large images.
  - `test_scenes.py`: the start scenes: the disks' speeds and drift, nothing lost, restarts, tiny starts.
  - `test_strokes.py`: what the brush adds at any frame rate, the slots of a stroke's particles through sorts, escapes and deletions, disks that keep their size.
  - `test_gas.py`: the gas's sound speed, smoothing length and speed limit, and the coarser grid of its density.
  - `test_particle_pass.py`, `test_particle_store.py`, `test_taichi_launch.py`: the fused particle passes against the torch backend (all four mesh edges, charges, pressure, zoomed views, parked escapes), and the particle arrays (sorting, compaction, live count, the stale-density key).
  - `test_registry.py`: a new potential takes one row; how painted particles start.
  - `test_potential_stability.py`: every potential keeps its particles for a second in the default scene, after a brush stroke and in N-body; the Lennard-Jones core and crowding.
  - `test_multipliers.py`: another mesh at run time: sizes, forces, untouched particles, memory, and the way back when memory runs out.
  - `test_deconvolution.py`: the capped CIC deconvolution (near-field bias down, far field still isotropic, no self-force).
  - `test_render_multiplier.py`: another size of the render cells at run time: brightness, places on the screen, arrows, queued frames, memory.
  - `test_rendering.py`, `test_colors.py`: frame contents, view alignment, and the colours of the potential. `test_palettes.py`: every palette gets lighter from end to end. `test_tone.py`, `test_exposure.py`: what a colour means at every zoom and cell size, against dice; what the automatic exposure measures, and that a collapse neither flickers nor pulses. `test_color_modes.py`: the sums over the cells against torch, the hues of each mode, and which mode is shown with which potential. `test_footprint.py`: the brightness at every zoom, lone particles, and that both solvers draw the same. `test_overlays.py`: brush ring and panel arrow.
  - `test_no_waits.py` (CUDA only): stepping, drawing, zooming, changing the palette, painting, erasing and dragging a slider return while the GPU is still busy. Add a case for anything new that runs inside a frame.
  - `test_presenter.py`: which frame is shown with and without overlap, the force arrows' vertices, `App.frame` drawing from the step's own splat.
  - `test_params.py`: the parameter table: scales, texts, start values.
  - `test_engine_commands.py`, `test_view_state.py`, `test_controls.py`, `test_settings.py`: engine commands, view state and palettes, input handling with a scripted fake window and clock (wheel, frame-rate independent key zoom, Esc, typing into a slider, panel zoom controls), settings vs `config.json`.
  - `test_playback.py`: pause, single steps and time scales: the logic, the keys, and what `engine.refresh` still does while nothing moves.
  - `test_history.py`: undo and redo of every kind of edit in both solvers give back exactly the same arrays; the memory budget; a drag is one edit.
  - `test_commands.py`: the tables of commands and keys (no clashes, a key that GGUI reports for each command that has any), every command run with both solvers, and the panel: every section drawn with a fake ImGui, a widget for every engine parameter and choice, no logic of its own.
  - `test_resolution_controls.py`: the panel's resolution and FPS cap buttons through the real `App.frame`: announced in one frame, done in the next. The frame limiter with a scripted clock.
  - `test_upload_heap.py`: when the heap is held and when not, and that every failure releases what was created (fake Vulkan loader; one test with the real one).
  - `test_win32.py` (Windows only): the hook on the window's messages, on a plain ctypes-made window (wheel notches, key names, modifiers and repeats, text, message chaining, detach on destroy), and what GGUI's own key states give without it.
  - `test_warm_up.py` (CUDA only): every Taichi kernel is compiled before the first frame.
  - `test_layering.py`, `test_imports.py`: package layering rules, import with no side effects. `test_field_kernels.py`: the force laws' Fourier kernels, their layout and the rebuild delay.
  - `test_tools.py`: `bench_frame.py` and `profile_field.py` still run (all of it in one subprocess, `tests/headless_tools.py`), and the percentile they report.
  - `test_smoke.py`: the full app loop, one subprocess per solver via `tests/headless_main.py`. A run goes through several phases (spawning, the views, another resolution) because starting the app takes most of the time. A new one is a line in `PHASES` and a test that reads its result.
  - `test_actions.py` (marker `actions`, a few minutes): every user action and the extremes of every slider through the real `App.frame`, in PM and N-body, via `tests/headless_actions.py` in a subprocess. It drives the real panel through a proxy of the ImGui object (scripted button presses and slider values; every widget still drawn), and after every frame checks: no crash, finite positions and velocities, count within capacity, every particle on the mesh or parked and counted, zoom within limits. It also walks through every pair of physics and render multipliers and every potential on every mesh. It fails if any panel button (except the file-dialog Browse) or slider was never exercised. Not part of the default run (`pytest.ini` deselects the marker; ~6 min): run it with `uv run pytest -m actions`, at least after changes to input, the panel, the camera, rendering or the engine step.
  - `uv run python tests/headless_actions.py pm --visible` (or `nbody`) runs the same script in a real window, presenting every frame. `ACTIONS_TRACE=1` prints each step with the particle count, zoom and XPU memory; `ACTIONS_SYNC=1` synchronises and times each frame section, so an asynchronous GPU error is attributed to its section.
- **Benchmark:** `uv run python tools/bench_frame.py [1e6 16e6 ...]` reports median, p90 and p99 of three things, with the app's backend selection: `step` (including the splat with fused kernels), `present` (the rest of the frame, serially), and `frame` (both as the app runs them, overlapped where the app overlaps).
  - Flags: `--upload-heap auto|off` (hold the small GPU upload heap as the app does; `off` for a comparison with commits before it existed), `--present` (add a stand-in for `window.show()`, which needs a visible window: reading GGUI's depth buffer makes it draw the frame, and overstates `show()` somewhat), `--zoom Z`, `--field` (force arrows), `--frames N`, `--warmup N`, `--solver nbody`, `--overlap auto|on|off`, `--potential P`, `--range R` (force range; default no screening), `--pressure M`, `--solve-only` (only the PM field solve, timed with device events, plus the density smoothing if `--pressure` is given; without the deposit, except that Coulomb with pressure deposits the number density in every call; the gate for FFT-path changes), `--app` (whole `App.frame`, one count; A/B only, because unpresented GGUI work stalls the shared GPU of the B390).
  - Both tools take `--physics-multiplier M`, `bench_frame.py` also `--render-multiplier M`: another cell size than the configured one.
  - `uv run python tools/profile_field.py [1e6]` lists the device kernels of one field solve with launches and time each. `tools/_common.py` holds what the tools share, `tools/_offscreen.py` the window that never opens (also for `headless_main.py` and `headless_actions.py`).
  - Compare before and after performance changes, back to back. The tools follow the current API, so to time another commit, run that commit's own copy, or a script that handles both.
- **Headless technique:** wrap `ti.ui.Window` with `show_window=False`, stub the input methods, and read `get_image_buffer_as_numpy()`. Don't call `window.show()` without a visible window; it crashes. Offscreen, call `get_image_buffer_as_numpy()` every frame in its place: a loop that never draws lets GGUI work pile up until Level Zero fails with `UR_RESULT_ERROR_OUT_OF_RESOURCES` (seen after ~600 frames at 4M particles). On a visible window, don't read the image buffer outside `show()`: it breaks ImGui's frame scope (`g.WithinFrameScope` assertion abort). GGUI supports one window per process. `app.build_app(window_factory=...)` takes the wrapper directly.
- **Lint:** `uv run ruff check` from anywhere in the repo has to stay clean (rules in `../pyproject.toml`: errors, bugbear, imports, modern syntax). Don't run `ruff format`: it would rewrite every file. There is no type checker, but the package's public functions have type hints (`test_layering.py` checks that they are there, not that they are right). There is no build step.
- Don't set `PYTORCH_CUDA_ALLOC_CONF`/expandable segments for non-CUDA builds. PyTorch applies it to XPU too, and it measured ~15-20% slower (`bootstrap.configure_torch_env` only sets it when `torch.version.cuda`).
- In `nbody` mode, `simulation.NBODY_MAX_PARTICLES` (default 25,000) caps the count (`SimulationEngine.capacity()`). It starts with `NBODY_INITIAL_PARTICLES` (8,000, or as many as fit), so that there is room to paint.
  - The limit is O(N²) speed. With the default fused Taichi kernel on the B390: 10k ≈ 5 ms/step, 20k ≈ 8–10 ms, 40k ≈ 30 ms.
  - `NBODY_KERNEL: "torch"` selects the tiled PyTorch reference (memory ~0.13 GiB at any N, but ~30–100× slower: 10k ≈ 150 ms). Lower the cap if you use it.
- **Zoom:** the mouse wheel (towards the cursor, `WHEEL_ZOOM_STEP` 1.2× per notch; over the panel the wheel is ImGui's), Ctrl+left drag (anchored where the drag started), the up/down arrows (about the cursor at a fixed rate per second, `KEY_ZOOM_RATE`: 1.02× per frame at 120 FPS, at any frame rate; a frame longer than `MAX_KEY_DT` counts as 0.1 s), or the panel's "Zoom (log2)" slider and Zoom In / Zoom Out buttons (×1.5, about the centre of the scene area right of the panel).
  - Taichi 1.7 GGUI (`ti.ui.Window`) reports no wheel events (only the legacy `ti.GUI` has them). `ui/win32.py` subclasses the GGUI window's Win32 window procedure (`SetWindowSubclass`, found by title in this process) to count `WM_MOUSEWHEEL` notches, to note every key press with its modifiers and repeats, and typed text, none of which GGUI reports in full. It passes every message on to GLFW/ImGui. `build_app` attaches it (`app.hook`); it's `None` off Windows and on offscreen windows (no HWND), and the wheel then does nothing. Verified in a real window: two posted notches zoomed 1.44×.
  - Brush size is Ctrl+right drag. Pan is middle drag or Space+left drag. `R` (or the panel's Reset View) re-centres at zoom 1. A gesture belongs to its press (`ui/gestures.GestureTracker`): what was under the cursor and which modifiers were held when the button went down decide what it does until that button is released. So a slider drag that leaves the panel never paints, and neither does releasing Ctrl or Space before the button. A brush drag pauses while the cursor is over the panel.
- **Keys:** a key press runs a command (`ui/keymap.KEYMAP` → `ui/commands.COMMANDS`), and so does every button and choice of the panel. Presses come from the window hook if there is one, otherwise from `KeyEdges`, never from both. GGUI's `is_pressed` knows a-z, the arrows, Esc, Tab, Return, Backspace, Space and the left Shift and Ctrl only, so every command that has keys needs one of those. What is held down (Ctrl, Space, Up, Down, the buttons) always comes from `is_pressed`.
  - **Esc** ends the drag in the scene that is going on, or closes the help. If there is neither it says "Press Esc again to quit", and only a second one within 2 s quits: nothing is saved. Ctrl+Q quits at once.
  - **Typing into a slider:** Ctrl+click makes an ImGui slider a text field, and we see the same keys. `gestures.TypingGuard` keeps them from the commands until Enter, Esc or the next mouse press.
- Zoom limits (`render/camera.py`): zoom-out stops where the view spans the physics mesh along one axis (`min_zoom = max(width / universe_w, height / universe_h)`, 0.35 at 2880×1800 and an 8192 universe); zoom-in stops at `MAX_ZOOM` (10000). `zoom_around_mouse` ignores non-finite or non-positive factors.

### Intel XPU rule: never pass XPU tensors to Taichi kernels

Taichi 1.7.4 has no XPU backend. On Vulkan it copies every non-CPU tensor argument to the host before a kernel and back again after (`taichi/lang/kernel_impl.py`). Measured on the B390, 1M-particle physics took 115 ms per step that way, against 11.5 ms with the torch backend.
- Particle hot paths go through `engine.kernels`. Particle Taichi kernels are launched only from the `particle_mesh.kernels` package (`kernels.nbody_accel` for N-body), always through `taichi_launch.launch`.
- PM frames and the force arrows don't go through a Taichi field at all. They're copied once into persistent pinned host buffers and handed to GGUI as host-mapped memory (`render/frame_presenter.FramePresenter`).
- The brush ring and the "show panel" arrow don't either. Their vertices sit in persistent NumPy buffers in GGUI's vertex layout, handed to the PyCanvas directly (`ggui_present.draw_host_lines`/`draw_host_triangles`). The public `canvas.lines`/`triangles` launch a Taichi copy kernel into a fresh NumPy buffer on every call, which waits for the Vulkan queue: ~1.3 ms of every windowed frame when the ring was still 64 dots (it is a 128-segment outline now).

### Measured performance (Arc B390, torch backend, 2048² grid, 2880×1800 window, render cells of 2 pixels)

| Particles | Step | Render + present | Total |
|---|---|---|---|
| 1M | ~6.0–6.2 ms | ~2.1 ms | ~8.1–8.3 ms (~120 FPS, the app's cap) |
| 4M | ~16.2–16.5 ms | ~4.8–5.0 ms | ~21.2–21.3 ms (~47 FPS) |
| Painting (spawn 20k/frame at ~1.5M) | | | ~7.9 ms (was 24 ms with the second solve) |

The ranges are thermal and power state. The same commit measured ~15 ms at 1M on a cool machine and ~19 ms after sustained load, and the test suite takes ~95 s instead of ~35 s straight after long benchmarks. Always A/B performance changes back to back (for example against a `git worktree` of `master`), never against numbers in this file.

Where the time goes at 1M:
- **Step:** FFT solve ~3.3 ms (rfft2 1.0, ×K 0.36, irfft2 1.1, slice differences 1.2); fused CIC ~1.9 ms (sampler coordinates 0.2, deposit 0.7, halo 0.6, gather 0.4); integrate ~0.5 ms (measured when the mesh was periodic; the open solve's FFT is ~4× larger).
- **Render:** ~2.1–3.2 ms at 1M: splat, colour by count, one 5.2 MB readback, GGUI upload.
- **Open boundary** (isolated solve, padded square FFT, 4× the cells): synced `engine.step` at 1M measured 12.9–14.0 ms vs 5.7–6.0 ms periodic on 2048² (cell 2), and 52.6–55.7 ms vs 19.5–21.7 ms on 4096² (an 8192² FFT). (Periodic mode has since been removed; open is the only boundary.)
- **Whole windowed `App.frame`** (visible window, panel open, no throttle): ~9.7 ms at 1M. Wall-clock per section: step 4–5.7, render_pm ~3.9, brush ring 0.4, panel 0.4, `window.show()` 0.8–1.2, input under 0.1.

### Measured performance (RTX 5090, Taichi kernels, `AUDIT.md` §13)

8192² base mesh, 3840×2160 window, gravity. Offscreen with a stand-in for `show()`, upload heap held, 100 frames after 60 steps; each number is the median of three runs. The step includes the splat.

| Particles | Physics | Render | Step | p99 | Frame | Peak memory |
|---|---|---|---|---|---|---|
| 1M | x1 | x1 | 6.34 ms | 7.4 ms | 9.8 ms | 6.1 GB |
| 16M | x1 | x1 | 7.06 ms | 8.8 ms | 10.7 ms | 6.1 GB |
| 100M | x1 | x1 | 13.35 ms | 23.5 ms | 17.8 ms | 8.6 GB |
| 1M | x2 | x1 | 2.08 ms | 2.7 ms | 5.3 ms | 4.5 GB |
| 100M | x2 | x1 | 7.34 ms | 17.3 ms | 11.6 ms | 7.1 GB |
| 1M | x2 | x2 | 2.06 ms | 2.6 ms | 4.0 ms | 4.5 GB |
| 100M | x2 | x2 | 6.83 ms | 17.4 ms | 9.7 ms | 7.1 GB |
| 1M | x4 | x1 | 0.60 ms | 1.1 ms | 5.1 ms | 3.7 GB |
| 100M | x4 | x1 | 4.16 ms | 14.1 ms | 8.5 ms | 6.6 GB |

- **Without the upload heap hold** the x1 frames take 21.5, 21.0 and 22.2 ms at 1M, 16M and 100M; the steps are the same.
- At x1 the field solve is ~6.0 ms of the step at any particle count (padded 16384² FFT). The particle pass, deposit and splat included, is ~0.3 ms at 1M and most of the rest at 100M, where the slowest steps are the ones that sort.
- From x4 on, a 1M frame is limited by GGUI taking over the 4K picture (~5 ms); only larger render cells help there. x8 gains nothing over x4 at 1M and ~0.6 ms per step at 100M.
- Gas pressure adds ~1.1 ms (polytropic 1.6) per step at 1M and ~2 ms at 100M; the Lennard-Jones crowding adds 0.6 ms.
- Painting or erasing in every frame adds under 1.5 ms to a whole frame at 1M and ~4 ms at 100M; zooming adds nothing measurable. The force arrows add ~1.1 ms. (Measured before the upload heap was held, `AUDIT.md` §12.)
- N-body 25k: 1.74 ms per step.

Ideas for more speed, and those already tried and rejected, are at the end of `AUDIT.md` §12 and §13. Triton kernels and `torch.compile` are out: the user keeps the PyTorch + Taichi foundation.

## Configuration (`config.json`)

- `particle_mesh/settings.py` is the only module that reads `config.json`. `load_settings()` returns a frozen `Settings`; there is no global one, and importing the package reads no file. `app.main` loads it and `build_app(settings)` hands it to the engine, the renderers, the panel and `Controls`. A test or tool that wants other values passes `dataclasses.replace(settings, ...)`; however a `Settings` is made, its values are checked (`SettingsError`). Every key is declared once, as `option(default, section, key, ...)` on the field it sets, with the shipped value as its fallback and what it may hold; derived are `grid` (`geometry.GridSpec`), `view` (`geometry.ViewSpec`) and `nbody_capacity`. A new key is a new field, nothing else.
- **Errors:** anything wrong in the file (unknown section or key, wrong type, out of range, unknown choice, malformed slider, a start count above `MAX_PARTICLES`, a multiplier that does not divide the mesh), in any profile, raises one `ConfigError` that lists every problem. Keys that were removed say so (`_REMOVED`) and what to use now.
- **Per-machine profiles:** the top-level `profiles` object maps a profile name to section overrides (`display`, `simulation`, `sliders`), merged key by key over the base sections. Only the keys listed change.
  - The profile is `$PPS_PROFILE` if set, otherwise the installed torch build's local version tag (`+cu130` → `cuda`, `+xpu` → `xpu`, `+cpu` → `cpu`), read with `importlib.metadata` so `settings.py` never imports torch. `setup_env.py` already chose that build for the machine's GPU, so the tag identifies the machine.
  - A detected profile with no entry means the base values. `PPS_PROFILE=base` forces the base values; an unknown `PPS_PROFILE` is a `ConfigError`.
  - `settings.profile` is the name applied (or `"base"`). The startup banner prints the profile, grid, window and particle cap.
  - The base sections are the B390 laptop's values (`xpu` is empty). `cuda` (the RTX 5090 desktop) sets a 3840×2160 window, an 8192² grid at `PHYSICS_CELL_SIZE: 1` (the same 8192-wide universe at 4× the resolution) and `MAX_PARTICLES` 100M.
  - The app and the tools run with the machine's profile. Use `PPS_PROFILE=xpu` (or `base`) on the desktop to reproduce laptop-sized runs.
- `display`: window size, `FPS_TARGET` (a frame simulates 1/FPS_TARGET s at time scale 1), `FPS_CAP` (frames per second at most; `0` = none, `null` = `FPS_TARGET`; the panel can change it), arrow-overlay styling, `ui_width` (panel width as a fraction of the window), `OVERLAP_FRAMES` (`"auto"`/`true`/`false`: show each PM frame one frame late while the GPU computes the next; `"auto"` means on CUDA with the fused kernels, where it saves 0.9-1.6 ms of a 4K frame at physics x1 and x2, `AUDIT.md` §13), `HOLD_UPLOAD_HEAP` (`"auto"`/`false`, below).
  - **Upload heap** (`runtime/upload_heap.py`): without Resizable BAR, an NVIDIA card has a 214 MiB Vulkan heap that is both device-local and CPU-visible. GGUI allocates a staging buffer there for every image, which costs ~9 ms of every 4K frame. `build_app` fills that heap before it creates the window and hands `LEAVE_FREE` (5 MiB) of what it got back, so GGUI falls back to fast host memory. That remainder matters: 7 MiB and more take in images of some sizes again, 3 and less slow down small ones. `"auto"` does it on CUDA + Windows where such a heap exists, `App.close()` (and `atexit`) releases it, and any Vulkan failure quietly means "without". **Side effect:** while the app runs, other programs find that heap full and use host memory too. Not verified in a visible window, on another driver or with Resizable BAR on. Numbers: `AUDIT.md` §13.
- `simulation`:
  - `SOLVER` (`"pm"` or `"nbody"`; chosen at startup only, there is no runtime switch).
  - `TAICHI_BACKEND`, `KERNEL_BACKEND` (`"auto"`/`"torch"`/`"taichi"`).
  - `FFT_KERNEL` (`"auto"`/`"torch"`/`"taichi"`): the field solve's column transform. `"auto"` takes the fused Taichi kernel where it runs (8192² mesh, torch and Taichi both on CUDA) unless `KERNEL_BACKEND` is `"torch"`; an explicit `"taichi"` that cannot run is an error.
  - `SORT_INTERVAL`: re-sort particles by grid tile every N PM steps; 0 disables.
  - `UNDO_MEMORY_MB`: device memory for undo and redo together (4096; 1024 in the `xpu` profile), 17 bytes per particle and level, at most 20 levels. 0: no undo.
  - `FIELD_INTERVAL`: opt-in multi-rate PM. Rebuild the field every N steps and reuse it in between; spawns and erases force a rebuild. Default 1.
  - `START_SCENE`: `"two_disks"` (two turning galaxies that fall past each other) or `"rectangle"` (evenly filled, almost at rest), with `initial_particles` or `NBODY_INITIAL_PARTICLES` particles. A row of `scenes.START_SCENES`; `settings.py` repeats the names, because it lies below the physics.
  - `NBODY_MAX_PARTICLES`, `NBODY_KERNEL` (`"auto"`/`"taichi"` = fused Taichi kernel, `"torch"` = tiled reference), particle limits, log-density colour range.
  - `PHYSICS_GRID_W/H`, `PHYSICS_CELL_SIZE`: the mesh at multiplier 1 (`settings.base_grid`). `PHYSICS_CELL_MULTIPLIER` (1, 2, 4 or 8; it has to divide the mesh) makes its cells that much larger over the same world, `settings.grid`. `RENDER_CELL_MULTIPLIER` (1, 2 or 4): the side of a render cell in screen pixels. Both are start values; the panel changes them (`engine.set_physics_multiplier`, `MeshRenderer.set_render_multiplier`).
  - The base values are sized for the B390: 2048² grid with `PHYSICS_CELL_SIZE: 4` (an 8192-wide universe), both multipliers 1 (the render grid is the full 2880×1800 window), 4M max particles, 1M at startup. The 2048² float32 grid is 16 MB, which fits the 16 MB last-level cache; 4096² makes CIC ~9× slower per particle, and in `open` mode its 8192² padded FFT puts the step at ~54 ms at 1M.
  - At cell size 4 the default LJ σ = 40 spans only 10 cells, so PM resolves the LJ core poorly (N-body is exact). Use σ ≳ 80 for PM Lennard-Jones.
- `sliders`: every entry is `[min, max, default]` of a parameter. What else there is to know about one (label, unit, scale, which attribute of the engine, `Controls` or `ViewState` holds it) is a row of the table `params.PARAMS`; `settings.param(name)` is that row with the configured range. The three owners take their start values from it by themselves, and `ui/panel.py` draws a slider with `_param(gui, name)`, on a log10 scale if the row says so. ImGui rounds to float32, so the panel writes a value only when its slider moved (`panel.slider`). **A new parameter** is a row in `PARAMS`, its entry in `config.json`, the attribute, and a place in the panel.

## Architecture

### Package layout (`particle_mesh/`)

| Module | Role |
|---|---|
| `settings.py` | `Settings` (frozen, checked), `load_settings`, `ConfigError`. |
| `geometry.py` | `GridSpec` (the mesh) and `ViewSpec` (the picture): sizes and what follows from them. |
| `params.py` | `ParamSpec` and `PARAMS`: the table of everything on a slider. |
| `view_state.py` | `ViewState`: view toggles, colour ranges, index of the palette. `ViewWindow`: the part of the world on screen, in render cells. Pure Python. |
| `runtime/bootstrap.py` | `configure_torch_env`, idempotent `init_taichi`, `print_status`. The only place that calls `ti.init`/`ti.reset`. |
| `runtime/device.py` | `get_torch_device`, `taichi_shares_memory`, `const_tensor`, `record_event`, `copy_stream`, `host_buffer` (pinned if possible), `AsyncCounter` (reads a device counter without waiting), `Readback` (the same for a few values, once). |
| `runtime/upload_heap.py` | `hold_upload_heap`: keeps GGUI's uploads out of the small CPU-visible GPU heap. |
| `kernels/__init__.py`, `interface.py` | Backend selection (`make_backend`), the two backends and `nbody_accel`; the `ParticleKernels` protocol, `Particles` (what the kernels use of a `ParticleStore`), `Push`, `Gas`, the parking convention and the lattice of the crystals. |
| `kernels/torch_impl.py`, `taichi_impl.py` | The particle kernels of the two backends. |
| `kernels/convolution.py`, `taichi_fft.py` | The field solve's zero-padded FFT convolution (`TorchConvolution`, `TaichiConvolution`, `make_convolution`); the fused Taichi column kernel. |
| `kernels/grid_ops.py` | Finite differences, sampling forces and pressure at positions, Gaussian smoothing. Pure PyTorch. |
| `kernels/taichi_launch.py` | `launch`: how every Taichi kernel on torch tensors is started. |
| `physics/engine.py` | `SimulationEngine`: parameters, commands, `step`. |
| `physics/history.py` | `History`: undo and redo of edits, within a memory budget. |
| `physics/strokes.py`, `physics/orbits.py`, `physics/outcome.py` | `Stroke`: one press of the paint button; the orbit speeds of new disks; what came of a request. |
| `physics/spawner.py` | Positions and velocities of new particles: brush disks, crystals, orbit speeds. |
| `physics/scenes.py` | `START_SCENES`: what a simulation starts with. Filled in place and in pieces of 4M, because a start can be as large as the arrays. |
| `physics/particles.py` | `ParticleStore`: the particle arrays, sorting, adding and removing. |
| `physics/registry.py` | `POTENTIALS` and `GAS_MODELS`: the force laws and all their properties, as tables. |
| `physics/pm_solver.py`, `nbody_solver.py` | PM field solve and step, direct N-body. |
| `physics/potentials.py`, `kernel_build.py` | Crowding and the parts of a Fourier kernel; `KernelBuild`: a kernel made in stages. |
| `render/mesh_renderer.py`, `arrows.py` | `MeshRenderer.render_particles`: the density and potential views of both solvers; `ForceArrows`. |
| `render/frame_presenter.py`, `ggui_present.py` | `FramePresenter`: device image to window, overlapped or serial. The calls into Taichi's private canvas API. |
| `render/density.py`, `tone.py`, `footprint.py`, `color_modes.py` | The picture of the particles: counts to packed colours; the curve from density to colour and its tables; particles as dots; the table of what the hues can stand for. |
| `render/exposure.py`, `follow.py` | The automatic exposure; `Follower`: numbers measured on the picture and followed smoothly. |
| `render/palettes.py`, `colormap.py`, `viewport.py` | The colour ramps; sRGB, packing, colours of the potential; viewport `grid_sample` coordinates. |
| `render/overlays.py`, `camera.py` | Brush ring and panel arrow, camera. |
| `ui/session.py`, `ui/state.py`, `ui/commands.py`, `ui/keymap.py`, `ui/playback.py`, `ui/notices.py` | `Session`: everything the user can see, set and ask for, without a window or ImGui; `Controls`, `ResolutionRequest`; the table of commands; which key runs which, and the help; pause and single steps; messages to the user. |
| `ui/input.py`, `ui/gestures.py`, `ui/painter.py`, `ui/win32.py` | `KeyEdges`/`InputController`/`FrameIntent`; who owns a mouse drag and the keyboard, and whether the panel was moved; what a brush drag does; wheel, keys and text from Windows (Win32 hook). |
| `ui/panel.py`, `ui/image_loader.py` | The ImGui panel, a tuple of `SECTIONS`; image spawning. |
| `app.py` | Composition root: `build_app()`, `App.frame()`/`run()`, `main()`. |

**Layering** (enforced by `tests/test_layering.py`), lowest first: geometry → params → settings → view_state → runtime → kernels → physics → render → ui → app. A module imports only from its own layer or lower ones.
- Only `particle_mesh.kernels` imports the Taichi kernel modules (`kernels/taichi_*`).
- `ti.init`/`ti.reset` appear only in `runtime/bootstrap.py`.
- Only `app.py` calls `load_settings()`; everything below it is given its settings or sizes.

### Frame loop (`App.frame`)

A pending resolution change → input (`InputController.process(session)` runs the commands of keys and moves the camera → `FrameIntent`) → brush spawn/erase (`Painter.frame`) → `engine.step(dt, window)`, or `engine.refresh(dt, need_field)` while paused → render (`MeshRenderer.render_particles`) → ImGui panel (GGUI draws it on top whatever the order) → brush ring, whose upload waits for the GPU, so everything that does not comes before it → "show panel" arrow while the panel is hidden → `window.show()`. `App.run()` adds the FPS throttle (`FrameLimiter` with `controls.fps_cap`, 0 = none); it keeps a schedule, because `time.sleep` wakes up 0.2-0.3 ms late and that would add up. `dt = (1/FPS_TARGET) * controls.time_scale` (the previous frame's slider value), whatever the cap: a higher frame rate than FPS_TARGET makes the simulation run faster in real time.

**Paused** (`ui/playback.Playback`; Space, which counts when it is let go and only if it was a tap, `ui/gestures.Tap`): no particle moves and `engine.sim_time` stands still, but everything else goes on. `engine.refresh` gives painted disks their speeds, builds a changed kernel one stage per frame and, if the potential or the arrows are shown, keeps the field, its strength and the gas up to date (`ParticleMeshSolver.prepare`, the part of a step before the particle pass). Without that the sliders would seem dead exactly when a user compares settings. The picture then comes from `kernels.splat_view`.

The panel's resolution buttons only write a `ui.state.ResolutionRequest` into `Controls`. A mesh switch can block: an app that started at physics x2 or higher compiles the 8192 FFT kernel at its first switch to x1 (about 1 s from Taichi's disk cache, about 20 s the first time on a machine). So the next frame still shows the old mesh with the notice "Preparing the mesh...", and the frame after it starts by doing the switch (`App._change_resolution`), panel open or not. What came of it, or why it did not work, is a notice.

With fused kernels (CUDA) one PM frame does this on the GPU, without the CPU waiting for it (exceptions below):

```
density of the current positions is already in the padded buffer (left there by the previous pass)
rfft rows -> column_conv (one Taichi kernel) -> irfft rows -> phi
(gas pressure: smooth the density into a grid of its own)
one particle pass: gather from phi and that grid, kick, drift, park escapes, deposit for the next step, splat the view
colour -> non-blocking copy to a host slot, on a stream of its own; meanwhile the CPU hands the previous frame to GGUI
```

The CPU does wait for the first sort on a mesh, when a brush stroke crosses the edge of the mesh, when a stroke or image no longer fits and parked particles have to make room, and for one-off work such as a kernel rebuild. `present` waits for the previous frame's copy, which is the pacing.

| torch device / Taichi | field solve | particle pass | escapes | presentation |
|---|---|---|---|---|
| CUDA + CUDA, 8192² mesh | `TaichiConvolution` | `advance_local_kernel` | parked, dropped at the next sort | overlapped |
| CUDA + CUDA, other mesh | `TorchConvolution` | `advance_local_kernel` | parked | overlapped |
| CPU + CPU | `TorchConvolution` | `advance_kernel` | parked | serial |
| XPU, or `KERNEL_BACKEND: "torch"` | `TorchConvolution` | one pass per task | deleted every step | serial |
| N-body, any device | – | – | deleted every step (waits for the GPU) | as with the mesh |

- **`SimulationEngine`** is the single source of simulation state:
  - The particles are in `engine.particles`, a `ParticleStore`: preallocated `pos`/`vel` (`capacity() x 2`, float32) and `masses` (int8), of which the first `num_active` slots are in use. Every per-particle op must slice `[:num_active]`. `engine.pos` and the others forward to it.
  - Spawning appends. Deletion and sorting gather the survivors once into spare arrays and swap those in (`_take`), so never keep a reference to `pos`/`vel`/`masses` across a step.
  - **Parked particles:** with fused kernels a particle that leaves the mesh, or is erased (`ParticleStore.park_disk`), is moved to `(PARKED, PARKED)` (`kernels/interface.py`) and dropped by the next sort (one begins every `SORT_INTERVAL` steps) or compaction, because deleting it at once would cost a GPU sync per step. So `num_active` may include dead slots. Code that touches all particles must skip them (`x >= ALIVE_MIN`); `engine.live_count` is the number to show (it lags a few steps, but never waits); `engine.settle()` drops them now, for tests, tools and exact counts. When new particles do not fit, `ParticleStore.free_slots` drops the parked ones first.
  - Tests and tools may fill rows by hand and then assign `engine.num_active`. That raises an error while particles are parked, because the next sort would drop or move rows: call `settle()` before filling them.
  - In N-body mode `engine.pm_solver` is `None`, and the arrays only have room for the N-body cap.
  - Constructor: `SimulationEngine(settings, device=None)`. For another start or solver pass `dataclasses.replace(settings, initial_particles=n, start_scene="rectangle", solver=...)`; N-body takes `nbody_initial_particles`. The tests (`support.make_engine`) and the benchmarks use the rectangle, so that their numbers stay comparable. The physics knows no global size: the mesh is `engine.grid` (a `GridSpec`), so engines of different sizes can live in one process.
  - **Another mesh at run time:** `set_physics_multiplier(m)` makes the cells `m` times as large as configured (`base_grid` → `grid`) over the same world. It drops the old solver, its kernel and the backend's scratch grids before it allocates the new ones (two 8192² meshes at once would take several GB more), and rebuilds the kernel. The particles stay where they are and only get other sort tiles (`ParticleStore.regrid`). If that fails, for lack of memory, it restores the old mesh and returns an `Outcome` with the reason. It does so outside the `except` block, where the traceback would keep the half-made tensors alive. Anything cached that depends on the mesh must have `engine.grid_version` in its key, not the solver, which would keep the old grids alive. In N-body mode only the value changes.
  - Commands used by the panel: `set_potential(kind)` (resets masses/charges and rebuilds the kernel; the active one again does nothing), `set_pressure_model(model)`. `set_param(key, value)` sets any parameter of the engine that `params.PARAMS` lists, clamped to its range. The parameters are plain attributes, which tests and tools may also write.
  - `engine.solver` is the solver in use. Its `has_field` and `has_gas` say what there is to show and to set; panel, input and renderers ask those, not `solver_type`.
  - New particles are added through `SimulationEngine._add`. With fused kernels it adds their deposit to the density of the others if that is current (`ParticleMeshSolver.deposit_added`), which saves 5 ms per painted frame at 100M. Erasing still costs a whole deposit.
  - **Undo:** `snapshot()` clones the particles in use on the device, without a wait (`SimulationEngine.restore` puts exactly those slots back), and `physics/history.History` keeps the lists. The history records before every change of the particles that the user makes: a whole brush drag (`ui/painter.Painter`), an image, another potential, `clear()`, `restart()`; not before a change of a parameter. Go through the `Session` methods for these, not the engine's. Undo is reversible: it first puts the present on the redo list, because it throws away everything simulated since the edit. Memory is only taken when something is recorded.
  - `restart()` makes the start scene again with the same random numbers (`runtime.device.random_state`), under the present potential and parameters.
- **Painting** (`physics/strokes.Stroke`, driven by `ui/painter.Painter`): a press adds exactly one disk. After 0.25 s, or once the brush has moved by half its radius, it sprays `spawn_rate` disks' worth of particles per **real** second, spread evenly over its way, whatever the frame rate. N-body disks have at most a 20th of the capacity.
- **The panel's place:** the click guard assumes that the panel is at the left edge, but ImGui lets the user drag, resize and fold it, and GGUI sets a window's place once per name. So `gestures.PanelGuard` counts up a number after every press on the title bar or in the resize corner, and whenever the panel is shown again; `Panel.render` draws "Simulation Controls##<number>", a new window at the usual place. Never use a number twice. `main` removes the panel's sections from `imgui.ini` first (not for windows that a caller supplies). Known gap: a drag by the panel's empty background moves it and is not noticed; pressing M twice repairs that.
- **Nothing fails silently:** `add_disk`, `remove_particles`, `load_particles_from_array` and `set_physics_multiplier` return an `outcome.Outcome`: requested, done, and a sentence for the user if they differ. `done` is -1 where only the GPU knows; for the places of a crystal the number arrives a few frames later (`Outcome.arriving`, a `Readback`). The caller in `ui/` passes the reason on to `Session.notices`. An image that does not fit is thinned out at random. `load_image_particles` raises `ImageError` for a file that cannot be read, and nothing else is caught.
- **View state:** `App.view`, a `ViewState`: what is shown and how. Input and panel write it, the renderers get it as an argument, and the engine does not know it.
- **UI state:** `App.session`, a `Session`, has all of it: the engine, the camera, the `ViewState`, `Controls` (brush radius, spawn velocity/density, time scale, FPS cap, panel and help visibility, a requested resolution), the `Palettes` and the `Notices`. `InputController`, the panel and scripts work on it; `session.param(key)` and `set_param` reach every row of `params.PARAMS`, whatever holds it. A new thing to ask for is a row in `ui/commands.py`, with its key in `ui/keymap.py` and its place in a section of the panel. Choices between the rows of another table (palettes, potentials, gas models, charges, cell sizes) make their own rows. A command that is not `enabled` says why instead of doing nothing.
- **Boundary: open, the only one** (the user's choice, December 2026: nothing may wrap around to the opposite edge):
  - Particles that leave the physics mesh `[0, universe)` are gone: parked by the fused pass (above), or deleted at the end of the step (`ParticleStore.drop_outside`, one GPU→CPU sync) with the torch backend and in N-body. Spawns or image loads outside the mesh are dropped. How many of a painted disk are is known on the device only, so with the fused pass `ParticleStore.append_some` adds them as parked slots, which waits for nothing.
  - The PM field is an **isolated** solve (zero-padded square FFT, below), so there are no periodic images; the pressure smoothing is a real-space Gaussian with zeros around the mesh, so it doesn't leak across an edge either. N-body uses plain displacements.
  - CIC clamps at the edge (edge-replicated halo in torch; Taichi clamps to `[0, W-1]`), which only affects the outer half cell. The force differences are one-sided at the edges.
  - The periodic torus (and before it, reflective walls) was removed: there is no `boundary_mode`, `toggle_boundary` or `kernels.wrap`. Don't reintroduce a wrapped FFT, wrapped CIC indices, minimum-image distances or an unpadded smoothing.
  - Mirror symmetry in the default scene is the initial condition, not a bug: the startup particles are a uniform rectangle centred in the universe, which collapses symmetrically.
- **Particle kernels (`particle_mesh.kernels`)** have one interface (`interface.ParticleKernels`: `deposit`, `smooth`, `advance`, `splat_view`, `splat_sums`, `sort_keys`, `mark_occupied`, and `park_disk` on the fused one) with two implementations. `backend.fused` says which contract `advance` follows.
  - `TaichiBackend` (`taichi_impl.py`, shared memory only, `fused = True`): `advance` is one pass that gathers straight from phi and, with gas pressure, from the smoothed density (no force grids), kicks, drifts, parks escapes, deposits the moved particles for the next solve and splats the view. Escapes are counted in `particles.escaped`.
    - `advance_local_kernel` (CUDA): 512 consecutive, sorted particles sum their deposit into a 48×48 patch in shared memory, in 2⁻²⁰ fixed point, and add each touched cell to the grid once. Particles outside their patch use global atomics, so a stale sort costs time, not accuracy. `deposit_local_kernel` does the same for a separate deposit, which only frames that paint or erase need.
    - `advance_kernel`: the same pass with global atomics, for any Taichi arch and particle order.
    - Both share `_push_particle` and `_weighted_gradient` (one-sided, factor 2, on the first *and* last cell). `with_gas` and `with_splat` are template arguments, each combination compiled on first use. The pressure of a polytropic gas is computed on its grid first (`grid_ops.pressure_of`), not per particle.
  - `TorchBackend` (`torch_impl.py`, any device, `fused = False`): separate passes. CIC uses the fused bilinear sampler on a one-cell-padded grid: gather = `grid_sample`, deposit = `aten::grid_sampler_2d_backward` with the masses as the gradient; the halo replicates the edge (clamped CIC). A step's deposits and its gather share one `CICStencil` (the normalised sampler coordinates). Measured 6.5 → 1.9 ms at 1M and 24.6 → 6.3 ms at 4M on the B390 against the old 4-index stencil.
  - `deposit` **overwrites** the target grid's mesh columns. `launch` (`taichi_launch.py`) starts every Taichi kernel and compiles it on one-element arrays before the first real call: Taichi 1.7.4 keeps the tensors of a kernel's first call alive for the whole process (1.1 GB at 8192²).
  - Validate changes to either with the same inputs through both backends (`test_kernels.py`, `test_particle_pass.py`).
- **Stale density.** After a fused pass the buffer holds the deposit of the moved particles, so the next solve deposits nothing. The solver trusts it only while `_density_state` is unchanged: `ParticleStore.key()` (array identities, torch's in-place write counters, `num_active`) plus the buffer's own counter. Any torch write is noticed by itself. **Writes by Taichi kernels are not**: after a Taichi kernel that moves particles, either stamp the density it left (`stamp_density`) or call `torch.autograd.graph.increment_version(pos)`, as `park_disk` does.
- **Sorting:** `ParticleStore.sort()` reorders particles by grid tile every `SORT_INTERVAL` PM steps (memory-coherent scatter/gather is 2-4× faster) and drops the parked ones. Keys are int16 tile indices (8×8 cells on 2048², 32×32 on 8192², where int32 keys argsorted ~2× slower); parked particles have a key of their own, `PARKED_KEY`, because the argsort is not stable. Sorting is deferred while spawned disks await orbit speeds, then done at the end of the step that sets them, so painting without a pause does not put it off.
  - **Split sorts:** with fused kernels on CUDA one step calls `begin_sort()` (keys and order) and a later one `finish_sort()` (the reordering), so neither pays for both. At 100M that is 14 ms instead of 19 for the slowest steps of a settled scene. `finish_sort()` polls an event and returns False while the GPU is behind, which it normally is for one step in the overlapped loop; it waits only after `SORT_PATIENCE` tries. In between the old order stays in use: particles added meanwhile are appended to the new order, those parked meanwhile stay parked, and the rest of `escaped` carries over. Whatever else reorders the arrays, or writes rows by hand, has to `cancel_sort()`; `_take`, `regrid` and the `num_active` setter do.
- **`masses` doubles as charge.**
  - It is 1 for every particle except in Coulomb mode. There `set_potential('coulomb')` randomises it to +/-1. The brush paints `Controls.brush_charge` ("+" by default, "-" or "mixed": `registry.CHARGES`), images get random signs (`SimulationEngine._new_masses`). Switching potential resets it.
  - In Coulomb mode the PM gather scales each particle's force by its own charge (`Push.use_charge`).
- **Friction** is applied as `exp(-friction * dt)`, computed on the host, so it can never flip a velocity's sign.
- **PM solver (`physics/pm_solver.py`)**, per step:
  1. `solve_field`: deposit into the row-padded `(H, S)` buffer `_row_pad` if the density is stale (`density_grid` is its `(H, W)` view; the padding columns are never written and stay zero), then `convolution.solve` → `phi_pad` `(H, S)`, of which only the columns `< W` mean anything (`phi_scaled` is that view).
  2. The convolution zero-pads to an `S×S` square, `S = 2·max(W, H)` (`isolated_size`), and never uses an `n=` argument, which would allocate and copy padded inputs (AUDIT §11). Row `rfft` over the H non-empty rows, then per column FFT × kernel × inverse FFT, then row `irfft` of the H rows on the mesh.
     - `TorchConvolution` does the columns with torch on a transposed, contiguous `(S/2+1, S)` buffer, so that the multiply walks both operands in memory order. Any device, any size.
     - `TaichiConvolution` does the whole column half in one Taichi kernel (`taichi_fft.column_conv`; the algorithm is in its docstring) that never stores the padded columns. It is written for S = 16384. It compiles for about 20 s on a machine's first launch, then ~1 s per start from Taichi's offline cache; `engine.warm_up()` does that at startup and says so.
  3. The kernel (`effective_kernel`) is the **unit-strength** force law (G = 1, spring_k = 1, ε = 1) with the inverse FFT's 1/S², the central difference's 1/(2·cell_size) and the CIC deconvolution folded in. So `phi_scaled` is phi per unit strength over `phi_unit = 2·cell_size`.
  4. `before_gather` hook (spawned-disk orbit speeds), then optional gas pressure: `update_gas` smooths the number density with a separable real-space Gaussian (`kernels.smooth`; Coulomb deposits `|mass|` separately) into `solver.gas`, a `Gas`, whose grid may be 2 or 4 times as coarse as the mesh. It reads `density_grid`, so it runs before the particle pass overwrites that.
  5. `kernels.advance`: the gathered field force is multiplied by `solver.strength` (`Potential.strength`: G, the Coulomb constant, spring_k / particle count, or ε), pressure and uniform gravity are not. The fused pass samples the pressure from the smoothed density itself; the torch backend builds two grids first (`grid_ops.pressure_acceleration`). With `FIELD_INTERVAL` > 1, steps that don't rebuild the field skip 1–4 and keep the smoothed density, but the gas's sound speed still acts at once.
  - `solver.phi` is a property giving the true potential (a new tensor per call). `solver.sample_forces(solver.corners(positions))` gives exactly what the particle pass gives at those positions, edges included; it is what orbit speeds and arrows use. Keep the `corners` for points that are sampled every frame. There are no force grids on the solver any more.
- **CIC deconvolution** (`simulation.CIC_DECONVOLVE`, default on): the kernel is divided by `W(k)²`, `W = sinc²(f_x)·sinc²(f_y)` the CIC assignment window (the deposit and the gather each smooth once), with the gain capped at `pm_solver.CIC_DECONV_MAX_GAIN = 4` (uncapped it reaches ~37 at the spectrum's corner). Measured against the exact pair force (mean radial bias over random orientations and sub-cell offsets): 8192² cell 1, 2 cells apart −14% → −5%; 2048² cell 4, −5% → −4%, with far-field direction error at 5–10 cells ≤1.3%. Uncapped, the coarse mesh's far-field direction error grew to 8–12% (amplified aliasing). Below ~2 cells the direction error grows (8k 3% → 4%, laptop 7% → 12% at 2 cells); that is the price of the sharper near field. Not applied to Lennard-Jones, whose steep core would ring.
- **Units and force laws (shared by both solvers; `tests/test_physics_units.py` and `tests/test_boundaries.py` check PM vs N-body parity):**
  - **One force law.** `Potential.attraction(params, d)` is the N-body law: Plummer-softened `r = sqrt(d² + ε²)`, screening `exp(-r/range)`. Every PM kernel is the potential `V(d) = -∫_d^{r_max} a(s) ds` of that law (integrated on a fine radial table in float64, zero at `r_max` to keep float32 precision), sampled on the grid and FFT'd. So PM and N-body agree by construction, screening included.
  - Gravity and Coulomb follow the 2D law `|a| = G·m/r` (from `lap(phi) = 2π·G·ρ`, whose solution is `phi = G·m·ln r`). N-body uses `G·m·dx/(r² + ε²)`. Screened gravity/Coulomb use the sampled N-body law `exp(-r/range)/r` in PM as well (`test_screened_pm_matches_nbody`); an analytic Yukawa kernel would be ~23% off at 0.4·range.
  - The force-range slider's maximum (`engine.force_range_off`, 8192, the default) means **no screening** (`force_range = inf`): pure 2D gravity.
  - Harmonic springs use mean-field scaling (force per unit total mass, i.e. ÷N) in both solvers. Screening multiplies the force, so springs always attract (the old PM kernel screened the potential and turned repulsive beyond 2·range).
  - Lennard-Jones: the repulsive `F = 24ε/r·(2(σ/r)¹² − (σ/r)⁶)`, held constant within `LJ_CORE` = 0.9σ, pushes the target away from the source in both solvers. It is linear in ε. PM is exact well inside the core, but smooths the kink at its edge and the steep fall beyond it: with σ = 20 cells, 15-20% off at 0.9σ and up to 1.46× at 1.05σ, close to where the force changes sign (measured on both meshes).
    - **Crowding** (`potentials.Crowding`, owned by the engine, used by both solvers): the force is divided by the average number of *other* particles in a particle's own σ-sized tile, at least 1. Without it a dense scene blows itself off the mesh (1M start rectangle: 0.5% left after 60 steps). The value is **held**: it only rises, because a force that grew back as the scene spreads would lose particles after all. So a dense place, for example an image, weakens the force in the whole scene until an erase stroke has ended (`engine.end_erasing`), Lennard-Jones is selected again, the tiles change (they are measured afresh, so the force can jump up then if the scene has spread out) or the scene is empty. The tiles change with σ, and on PM with a mesh whose cells do not fit into σ evenly: a tile is a whole number of cells, at least one. At the default σ of 40 the desktop's are the same on every mesh, the laptop's up to x2. The panel says "Dense scene: force divided by N" from 2 on.
    - **The brush paints crystals** (`Potential.crowded`): `add_disk` adds the places of one hexagonal lattice, anchored to the world, with a spacing of 2^(1/6)·σ (`spawner.Lattice`), about 40 with the default brush, and ignores `count`. A stamp of 70,000 random particles used to divide the force of the whole scene by hundreds. Places closer than 0.8σ to a particle stay empty (`kernels.mark_occupied`, one pass over the particles). A `strokes.Stroke` offers every place that the brush sweeps once, so one that is held still adds nothing more. The set of offered places is the `Lattice`, on the host, because the number of new slots has to be known without a wait.
    - PM measures it from the density with the σ of the kernel in use (`kernel_params`) and divides `phi_scaled`, so the potential view and the arrows show the force that acts. N-body counts sorted tile ids with the current σ. A solver without a `Crowding` (tests, direct calls) uses the plain pair law.
    - Checked by `tests/test_potential_stability.py`: 120 steps keep ≥ 99% of the particles, for every potential.
  - Sampled kernels need no area factor (a discrete convolution with mass per cell already sums `V` over particles).
  - Pressure is `a = -∇P/ρ` on a Gaussian-smoothed number density per unit area with a density floor. In Coulomb mode, pressure uses a separate `|mass|` deposit and is gathered without the charge factor.
    - The sound speed is `c = sound_speed · Potential.speed_scale`, relative to the scene's own speeds, so one setting does something at every particle count. Isothermal: `P = c²·ρ`. Polytropic: `P = c²·ρ·min((ρ/ρ0)^(γ−1), cap)`, with ρ0 = 8 times the world's mean density, about that of the start rectangle.
    - **What keeps it stable** (`pm_solver`): the density is smoothed over at least 1.5 times the way of the sound in a step (2.25 times for a polytropic gas, whose sound is faster where it is dense), the softening and one cell, rounded up to a quarter octave and at most 12 cells. If 12 are not enough, c is lowered, and the panel says so ("Limited by the time step"); at 16M and more with gravity that is the case. The cap keeps the sound of dense places below the same limit. Without the rule the start scene blew itself apart at a sound speed of 0.7.
    - **Coarser grid.** The smoothing writes only every 2nd or 4th cell when a standard deviation still spans 2.3 of those (`grid_ops.smoothing_stride`). That takes 1.0 to 1.6 ms at 8192² instead of 2.8 to 7, and the pressure acceleration differs by at most 3 % (rms). `Gas.cell_size` is the cell of that grid; sample it with `solver.gas_corners(positions)`.
  - Painted disks of the potentials with `orbits` (gravity, springs) get their circular speed from the field they actually feel: `v = vel_mult · sqrt(r · a_inward)`.
    - `add_disk` queues the disk in `engine.orbits.disks` (`physics/orbits.py`). The next `step()` sets the speeds from that step's own field, via `pm_solver.sample_forces` or the N-body accelerations, so spawning costs no extra solve.
    - Erasing before the next step flushes the queue with a separate field evaluation (`_flush_pending_orbits`).
    - The field includes the disk itself, existing particles, softening and screening.
    - `vel_mult` is the "Spawn velocity" slider (1 = circular). On the 8192 mesh disks hold their median radius to within 0.5% over 6 s, strokes held for 1 s too; in N-body such a stroke changes by up to 2% (`tests/test_strokes.py` allows 3% over 2 s on its small mesh).
    - **While a brush stroke lasts** its particles get their speeds again in every step, each around the centre of the disk it was painted in, because the stroke's own mass keeps growing (`orbits.StrokeOrbits`; the last 2M of them). The arrays are reordered meanwhile, so the stroke knows its particles by slots, not by a range: `ParticleStore.track` keeps a tensor of slots up to date through every `_take`, without a wait; -1 is a particle that is gone. A stroke holds up no sort. The speeds are those of half a step earlier (minus `a·dt/2`), as the kick-drift step wants them; without that a held stroke shrank by 2% per second.
    - The other potentials' particles get random speeds with `vel_mult` times `Potential.thermal_speed` as their root mean square.
    - `set_potential` flushes the queue too, under the old potential.
  - Default G is 0.64, tuned when gravity was screened at range 100 with `PHYSICS_CELL_SIZE: 2`. With screening off by default, the startup rectangle now collapses as a whole within a few seconds.
- **Kernel caching:**
  - `KernelBuild`, with the tools of `potentials.PotentialsManager`, builds the force-law potential on the **square** `S×S` padded grid, `(S, S//2+1)`. Every pair offset inside the mesh maps to a unique kernel cell, so there are no images, and the kernel reaches equally far along both axes. The potential is even along both axes, so only the rows 0..S/2 are sampled and each axis' transform is real and mirrored. At S = 16384 that takes 13 ms and 0.9 GB for the moment, against 20 ms and 3.2 GB with one `rfft2` of the whole grid. The solver hands the finished kernel to the convolution, which keeps the only copy.
  - The k = 0 entry is kept (the free-space sum is the physics; `V(r_max) = 0` keeps phi small, which protects float32 precision).
  - **When it is rebuilt.** The solver notices another potential or `cic_deconvolve` by itself and rebuilds in the next solve. A change of the force law's **shape** (`Potential.shape`: force range, softening, and sigma where the law has one) is followed in stages (`physics/kernel_build.py`, `KernelBuild`): `engine.step` calls `advance_kernel` once, which does a quarter of the work (4 to 6 ms of the 17 at 8192²) and puts the new kernel in use after the fourth step. Until then the old one (`kernel_params`) stays in use, by the crowding too. A change during a build waits for the next one, so a dragged slider shows its effect every fourth frame, and no frame is much longer than the others. `engine.precompute_kernel()` builds one at once: at the start, for another potential or another mesh. `solver.kernel_version` counts the builds.
  - G, the Coulomb constant, spring_k, the springs' 1/N and the Lennard-Jones ε only scale the field (`Potential.strength`), so they act on the next step without a rebuild.
  - Every kernel is **real float32**. They are FFTs of an even grid (signed offsets, `V[i] = V[n−i]`), so their imaginary part is rounding noise (≤1.4e-7 of the real part, measured) and only `.real` is kept: half the memory, and a real × complex multiply per step.
  - Kernels are stored in the padded grid's **rfft2 half-spectrum layout**.
  - The radial table is summed on the CPU, because `cumsum` on CUDA rounds differently every time, and a kernel built in stages has to be the same as one built at once.
- **N-body solver (`physics/nbody_solver.py`)** computes exact pairwise accelerations. Integration happens in `engine.step`.
  - **Default:** one fused Taichi kernel (`taichi_impl.nbody_accel_kernel`, one thread per target, no N×N temporaries), launched through `kernels.nbody_accel`. The potential kind and screened (finite range) are Taichi template arguments, so each combination compiles to its own branch-free kernel (no `exp` when screening is off, one `rsqrt` and no divisions per pair). It's zero-copy where Taichi shares memory with torch. On the laptop it deliberately hops through small CPU tensors (8 B/particle), the one place where crossing between XPU and Vulkan is cheap.
  - **Reference/fallback:** the tiled PyTorch path (`_solve_torch`, `TILE_ELEMENTS` per tile).
  - `tests/test_nbody.py` checks that the two agree.
- **Adding or changing a potential:** `physics/registry.py` has everything there is to know about one in a row of `POTENTIALS`: its force law (`attraction`, which the PM kernels and the torch N-body solver are built from), its `strength`, its parameters, whether it uses charges, orbits, crowding or the deconvolution, and what the panel calls it. Nothing else tests for a potential's name; ask `engine.potential`. The one other place is `taichi_impl.nbody_accel_kernel`, the same law written as a kernel (`taichi_kind`; `tests/test_nbody.py` compares the two). A new parameter also becomes a row of `params.PARAMS` and a field of `ForceParams`; one that merely scales the force goes into `ForceParams.unit` and `strength` as well. `GAS_MODELS` is the same for the gas.

### No stall on first use

`build_app(warm_up=True)` prepares everything a frame can need before the first one, about 1.2 s more at start-up (Taichi's cache warm). Otherwise the first use of gas pressure alone would hold up a frame for 200 ms.
- `engine.warm_up()`: the FFT kernel and every specialisation of every particle kernel (`TaichiBackend.warm_up`), or the N-body kernels (`DirectNBodySolver.warm_up`). Also after a change of the mesh, where it finds nothing left to do.
- `MeshRenderer.warm_up()`: every way to colour the particles, the potential view and the force arrows once, undrawn, because torch loads an operation's code when it is first used.
- A new kernel, template argument or view belongs in there. `tests/test_warm_up.py` fails for a kernel it does not know, and for one that is still uncompiled after `warm_up()`.

### Taichi initialisation order

- Importing never initialises Taichi or allocates fields, `main.py` included: every module can be imported in any order before `ti.init()`. `tests/test_imports.py` imports the whole package plus `main` and checks this.
- `bootstrap.init_taichi()` is the single initialisation point and is idempotent. It must run before you construct a `SimulationEngine` (`kernels.make_backend` reads the active arch). `app.main()`, `tests/conftest.py` and `tools/_common.py` call `configure_torch_env()` then `init_taichi(settings.taichi_backend)`.
- Keep new Taichi fields out of module scope.

### Array layout conventions

- PyTorch grids (`density_grid`, `phi_scaled`, pressure, viewport density) are `[row=y, col=x]`; flat index `j * W + i`. `density_grid` and `phi_scaled` are non-contiguous views (row stride `S`): use `.clone()` or `.contiguous()` before `.view()`. Taichi kernels refuse non-contiguous tensors, so they get the `(H, S)` base buffers.
- Presented frames are `(view.width, view.height)` packed RGBA8 int32 (R in the low byte, alpha 255) in GGUI's `[x, y]` layout, with y = 0 at the bottom. `splat_view` returns counts already in that x-major layout. The potential view comes from `grid_sample` as `(view.height, view.width)` and is coloured through a transposed view.
- World coordinates span `[0, PHYSICS_GRID_W * PHYSICS_CELL_SIZE)`. `render/camera.py` maps screen pixels to world via `cam_x/cam_y` (world-space bottom-left of the view) and `zoom`. Advanced PM views resample grids into the viewport with `grid_sample`, using normalised `[-1, 1]` coordinates from `render/viewport.build_view_grid()`.
- The viewport is measured in **render cells** (`RENDER_CELL_MULTIPLIER` screen pixels each), not pixels: `settings.view` is a `ViewSpec` with `width` and `height` in cells, `screen_w` and `screen_h` in pixels, and `cell`.
  - Any code that maps a render-cell index to world coordinates must multiply by `view.cell` before dividing by `zoom`.
  - Anything drawn into the frame is sized in render cells.
  - The shipped multiplier is 1, which hides this bug class. When changing render code, also test with 2 and 4.
  - Everything the user points at is in screen pixels and knows nothing of render cells: camera, brush, overlays, image spawning.

### Rendering

All image math runs in PyTorch on the simulation device; Taichi only receives finished buffers.
- **Entry point:** `MeshRenderer.render_particles(canvas, engine, camera, color_map, view, counts=None)` draws the density or potential view and the force arrows, reading toggles and ranges from `view`. `set_render_multiplier(m)` changes the size of the render cells: it makes a new presenter (dropping the queued frame), arrows and caches. Call it before the frame's `engine.step`, whose counts have the size of the picture.
- **Density view:** `counts` are the integer particle counts per render cell, x-major. `App.frame` passes the visible `ViewWindow` (`MeshRenderer.window(camera)`) to `engine.step`, whose fused pass returns them; without them (torch backend) `render_particles` calls `kernels.splat_view`. `DensityPicture` (`render/density.py`) colours them.
- **What a colour means** (`render/tone.py`): everything is in u, particles per world unit squared, which is per screen pixel at zoom 1. So neither zoom nor render multiplier changes the brightness. A single particle sits at `Tone.first` on the palette (0.35 to 0.65: high while the scene is thin), `Tone.top` particles at its end, logarithmic between; below u = 1 the light fades in proportion. All averages are taken in linear light. Counts index a **table** of packed colours: one clamp and one gather. Where a cell covers more than a world unit squared (multiplier above 1, or zoomed out), an entry is the mean colour of that many particles strewn at random in it (binomial), but at least `FLOOR` (half) of a single particle's light, or lone particles would vanish. So where most pixels are empty, large cells are a little brighter (18 % at 0.5 particles per pixel); from 1 per pixel on the brightness stays within 10 %.
- **Dots** (`render/footprint.py`): zoomed in, or with few particles, the counts are blurred with a Gaussian (0.3 to 0.75 ms at 4K, whatever the number of particles) and the resulting densities coloured through a table over log2(u). Its width is 0.35 world units, at most 11.5 render cells, and at least `point_size(num_active)`: 2 screen pixels up to 100,000 particles, shrinking to none at about 710,000, so that nothing switches while one paints (`display.POINT_SIZE` sets a fixed one). A uniform patch is as bright at zoom 32 as at 1 within 10 %. Where the dots are wider than the world unit they stand for, u is too high by the same factor everywhere, so "particles per pixel" is not literal there. At zoom 1 and below, scenes of many particles take the count table and pay nothing.
- **Colour modes** (`render/color_modes.MODES`, a table; a row gets its command and its button by itself): `view.color_by` names one, or `"auto"` (charge where `potential.uses_charge`, else density with PM and speed with N-body; `in_use()` decides, every frame). In all of them the brightness comes from the density picture, drawn with a grey map of the palette's luminances. The hue comes from a mean over the particles of each cell, whose sums `kernels.splat_sums` adds up after the step (above 25 M particles from every so many-th only). `shades()` holds every hue at every luminance, so a new exposure does not touch it. Speed and spread make their upper end up to 2.5 times brighter, because dark yellow does not look like more than bright violet.
  - The end of the scale is the 98 % quantile of the lit cells, followed like the exposure. Spread takes its means over about 12 particles, in larger cells: a single particle has no spread.
  - Charge that the potential does not have cannot be picked; if the potential changes, `Session` goes back to `"auto"` and says so.
  - Costs over density at 4K: 0.5 ms at 1M (direction 0.7), 1.5 to 2.9 ms at 100M; zoomed in, where the sums are blurred like the counts, 1.1 (speed) and 1.9 ms (direction).
- **N-body** frames are the same picture, with `kernels.splat_view` for the counts. At 4K the image costs 2 ms more than the circles that were drawn before; Render x2 is as fast as they were.
- **Exposure** (`render/exposure.AutoExposure`): every 4th frame, the density that 99.7 % of the lit cells do not exceed is measured on the very numbers that are coloured, and copied to the host without waiting. `top` moves there with a time constant of 1.2 s, shorter in proportion the further it is off; the table is made again (0.3 ms, 0.85 ms with averages) when it moved by 1/32 octave. A shorter time constant follows every swing of a collapsing cluster and makes the picture pulse. It jumps instead when `engine.scene_version` or the multiplier changes (start, restart, clear, undo, another potential): whatever replaces all particles at once has to raise that number. The very first picture waits for its measurement. The slider `exposure` (in stops) comes on top; with `view.auto_exposure` off (key E) `top` stays where it is.
- **Potential view:** samples `phi_scaled` with `grid_sample`, rescales the viewport by `phi_unit · strength`, and colours it with `colormap.colorize`: log10 through a cached 257-entry packed LUT; empty cells black. The view grid is cached while the camera is still.
- **Presentation (`FramePresenter`):** `submit(image, lines)` copies a frame to a pinned host slot, `present(canvas)` hands a slot to GGUI.
  - Overlapped (two slots): the copy is only queued, and `present` waits for and draws the *previous* frame, while the GPU computes the new one. One frame of latency; the brush ring is drawn at the current cursor, so it leads the picture by one frame. `MeshRenderer.reset()` (called by frames without a mesh picture) drops queued frames, and the first frame after it shows itself.
  - It only pays off while nothing in the frame waits for the GPU. Keep syncs out of the step and the renderers: `.item()`, `bool(tensor)`, boolean-mask indexing, indexing with a 0-dim tensor, and also creating a small tensor from Python values on the device (`torch.tensor(..., device=...)` waits for the upload; use scalars or `const_tensor`).
  - On CUDA the overlapped copies run on `runtime.device.copy_stream`, beside the next step's kernels. The slot therefore keeps the image and the lines until the copy is done: the allocator would give their memory to the next step at once. Never write to a submitted image. Elsewhere the copies stay on the current stream.
  - Serial (one slot, the default of `MeshRenderer`): a blocking copy, so tests and tools see the frame they just rendered.
  - `render/ggui_present.py` is the only module touching Taichi's private canvas API (`PyCanvas.set_image(host_info)` and the like: what `Canvas.set_image` does after its to_rgba8 conversion, minus that conversion and the `from_torch` upload). A public-API fallback covers the case where the PyCanvas attribute disappears.
- **Overlays:** the brush ring and the "show panel" arrow are GGUI primitives drawn afterwards from host vertex buffers (`render/overlays.BrushOverlay`; the ring is recomputed only when the cursor or brush size changes).
- **Force arrows** (`render/arrows.ForceArrows`), `pixels_per_arrow` screen pixels apart whatever the size of a render cell, sample the field and the gas pressure only at the arrows' feet (`solver.sample_forces`; the cells around the feet are kept while the camera is still). Their line vertices are built on the device in GGUI's layout and travel with their frame through the presenter.
- **Palettes** (`render/palettes.PALETTES`): ramps of 256 sRGB colours, given by a few knots in OKLCH. The lightness of each rises evenly from near black to near white, so a lighter place means more in all of them (`tests/test_palettes.py`). A new one is a row there, and gets its command and its place in the panel by itself. `DIVERGING` and `SIGNED_HUES` (below and above zero) and `CYCLIC` (directions) are for views that need them, not for the user to pick. On the device a palette is an `(n, 3)` float tensor, 0 to 255.

## Known issues

`AUDIT.md` lists verified bugs, performance problems and the XPU plan, with a Status column and a suggested fix order (§6). Its file and line references in §1–5 point at the pre-package flat layout. Check it before changing physics or rendering code.

## Legacy code

`mono_code/` holds earlier single-file versions (`PM_gravity_pytorch*.py`, `PM_LJ.py`, `PPS_pytorch_final.py`, etc.) that predate the modular refactor. They are not imported by the current app, and the ones that imported the old flat modules (`colors`, `potentials`, ...) no longer run since those names moved into `particle_mesh/`. Treat them as reference only and don't edit them unless asked.
