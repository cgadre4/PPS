# Particle Mesh: audits from October 2026 to iteration 4

§6 to §14 and §16 of [`Particle Mesh/AUDIT.md`](../Particle%20Mesh/AUDIT.md), which goes on with §15 and §17. Kept as the record of what was measured, tried and rejected, and why; comments in the code like "AUDIT §13" mean these. §1 to §5 are in [`audit-early.md`](audit-early.md). Every section is as old as its title says: many modules that it names have other names now, or are gone, and so are some of the known faults.

"Verified" means reproduced, or confirmed in the source of the library.

---

## 6. Suggested order of work
1. Consolidate into one git repo (§4).
2. ~~Quick correctness fixes: 2.3 damping, 2.7 `K[0,0] = 0`, 2.2 Coulomb charge, 2.4 N-body zoom, 2.5 N-body cap, 2.1 overlay order.~~ **Done** on branch `fix/quick-correctness`. That branch also fixed the minimap's size when `RENDER_CELL_SIZE ≠ 1` and the point-reflection mirroring. The redundant FFTs (3.3) were removed in PR #3; antialiasing is tracked in §7.
3. ~~XPU option A, to get the app running on this laptop.~~ **Done** on branch `feat/xpu-port`. It adds a pure-PyTorch kernel backend with a shared CIC stencil, periodic cell sorting, all rendering in PyTorch, a 2048² grid, reuse of `rho_k`, a cached `K_eff` and a LUT colormap. Measured on the B390: 1M particles ≈ 17 ms/frame (≈59 FPS), 4M ≈ 42 ms. The old path took 115 ms for physics alone at 1M. CUDA machines keep the Taichi kernels via `kernels.TaichiBackend`; that path is parity-tested on Taichi CPU but not run on CUDA here.
4. Install MSVC Build Tools and move to option B (Triton fused particle kernel). The hot paths are already isolated in `kernels_torch.py` (now `particle_mesh/kernels/torch_impl.py`), and `TORCH_COMPILE: true` will try `torch.compile` and fall back to eager if it fails. Benchmark against the numbers in step 3.
5. ~~Boundary model (2.8), pressure form (2.9), units and parity (2.11), and a small physics test suite.~~ **Done:** 2.8 in PR #3, the test suite in PR #4, 2.9/2.11/2.12 in PR #5. The cleanup items (6, 2.13, 3.1, 3.5, 3.6, §4) are in PR #6.

The benchmarks were run with throwaway scripts (`bench_xpu.py`, `bench_xpu2.py`, `test_set_image_order.py`) that are not committed. Ask for them to be re-created under a `bench/` folder if needed.

---

## 7. Remaining work (partials and loose ends)

Everything still open after PRs #1–#6, in the order it's being done. Option B is deliberately last.

| # | Item | Source | Status |
|---|---|---|---|
| 1 | Stale docs: config loading, slider rebuilds, N-body tiling, `build_view_grid` location, "redundant FFTs still open" | AGENTS.md, §6 | Done (PR #7) |
| 2 | FFT minimap shrinks without antialiasing | 2.1 | Done (PR #7) |
| 3 | Spawned galaxies drift (+20% radius by 2 s) because the screening formula is an approximation | 2.12 | Done (PR #7) |
| 4 | Six hand-rolled `prev_*` key edge-trigger flags in `main.py` | §4 | Done (PR #7) |
| 5 | Taichi fields allocated at import, forcing `ti.init()` before imports | §4 | Done (PR #7) |
| 6 | **Option B: fused Triton / `torch.compile` particle kernels** (item 11's remaining part) | 5.4, 3.2 | Dropped (December 2026): the foundation stays PyTorch + Taichi, and §12 (G5) fuses the passes in Taichi |

---

## 8. Performance opportunities (2026-10-15 sweep)

A read-only multi-agent sweep produced these findings. Each one was then checked by a correctness reviewer and a performance reviewer, against the measured profile and the installed torch 2.14.1+xpu / Taichi 1.7.4 source. Gains are the reviewers' estimates unless a measurement is given. Triton and `torch.compile` were out of scope (that's §7 item 6).

| ID | Change | Area | Estimated / measured gain | Status |
|---|---|---|---|---|
| F01 | Present frames as packed RGBA8 straight to GGUI (no `from_torch`, no to_rgba8) | render | **Render at 1M measured 6.6–8.2 → 3.1–3.2 ms** (with F09–F11) | Done (PR #8) |
| F09 | Count-indexed colour LUT (one clamp + one gather) | render | ~0.5 ms | Done (PR #8) |
| F10 | Leaner splat: border-ring clamp, x-major output, no bool masks | render | ~0.2–0.3 ms at 1M | Done (PR #8) |
| F11 | Minimap: skip identity band-pass, refresh every `minimap_interval` frames | render | ~0.3–0.8 ms | Done (PR #8) |
| F20 | Force arrows: sample forces only at arrow centres | render | **Arrow view at 1M measured 15.6 → 9.9 ms render** | Done (PR #8) |
| F21 | Potential/bandpass views: abs after sampling, identity band-pass = density grid, cached view grid | render | 0.1–1.8 ms in those views | Done (PR #8) |
| F07 | Cache per-step constant tensors (no H2D copy and sync); in-place wrap | step | ~0.2–0.4 ms | Done (PR #8) |
| F48 | `tools/bench_frame.py` times the real `render_pm` frame (minimap), plus `--zoom` and `--field` | tooling | measurement | Done (PR #8) |
| F03 | Periodic force differences by slicing into persistent buffers (no `torch.roll`) | field | ~1.3–2.2 ms/step | Done (PR #9): measured 2.7 -> 1.2 ms |
| F02 | Fused `grid_sample` gather + `grid_sampler_2d_backward` deposit instead of the hand-built stencil (F05 int32 stencil as fallback) | step | ~2–4.5 ms at 1M, 8–12 ms at 4M | Done (PR #9): measured stencil+deposit+gather 6.5 -> 1.9 ms (1M), 24.6 -> 6.3 ms (4M); step 11.2 -> 6.0 ms (1M), 32.8 -> 16.3 ms (4M) |
| F12 | Skip the mass cast/multiply when every mass is 1 | step | ~0.15–0.3 ms at 1M | Subsumed by F02 (the masses are the sampler gradient; no separate multiply) |
| F04 | Reuse the step's field for spawn orbit speeds (no second solve) | spawn | ~9–20 ms per painting frame | Done (PR #9): painting frame 24.3 -> 7.9 ms |
| F13 | Cheaper periodic sort (smaller keys, permute into swap buffers) | sort | sort hitch ~35 → ~20 ms at 4M | Done (PR #9): int16 tile keys (argsort 9.0 -> 5.3 ms at 4M) + swap buffers |
| F22 | Leaner pressure path (slice gradients, no pow at γ = 1, fused scales) | field | ~2–3.5 ms when pressure is on | Done (PR #9) |
| F24 | Version-counter cache key for `K_eff` (the `id()` key can collide); `irfft2(norm='forward')` A/B | field | correctness; 0–0.3 ms | Done (PR #9): version-counter key; irfft2(norm='forward') 1.36 -> 1.09 ms |
| F27 | Fold uniform gravity (and reflective walls) into the integrate pass | step | 0.5–4 ms in those modes | Done (PR #9): uniform gravity in the kick; vectorised reflective bounce |
| F32 | Opt-in multi-rate field update (`FIELD_INTERVAL`, default 1) | field | ~3 ms average at k = 2 if enabled | Done (PR #9): FIELD_INTERVAL, default 1 |
| F41 | CUDA: smaller Taichi memory pool (`device_memory_GB`) | capacity | gives torch 1.5–3 GB back on CUDA | Done (PR #9): device_memory_GB=0.5 |
| F36 | N-body: one fused Taichi kernel (zero-copy on CUDA, tiny CPU hop on Vulkan) | N-body | 7–30× at 10k; cap could rise to ~25–40k | Done (PR #10): 10k 157 -> 4.9 ms, 20k 625 -> 8.4 ms; N-body cap raised 10k -> 25k |
| F33/F34 | N-body torch path: fewer passes per tile, symmetric tile pairs | N-body | ~1.5–2.5× | Superseded by F36 (the torch path is now only the reference/fallback) |
| F19, R4.1 | Opt-in config tradeoffs: 2048×1280 grid, `RENDER_CELL_SIZE` 3 | config | ~1.5–2.7 ms each | Documented option |
| F05 | int32 stencil | step | ~1–1.6 ms at 1M | Not needed (F02 is faster) |
| F17 | Direct ring VBO (host vertex buffers for the brush ring and panel arrow) | render | measured windowed frame 10.2–10.35 → 9.7 ms at 1M | Done (PR #12) |
| F06, F08, F18, F28, F35, F47 | Single force buffer, pipelined present, render from density grid, fixed-size splat scatter, far-pair culling, Taichi colour expansion | various | ≤0.5 ms each, or scenario-dependent | Not pursued (uncertain or small) |
| F14–F16, F25, F26, F29–F31, F37–F40, F42–F46, F49, F50, R1–R6 | Time-based or rolling sorts, erase fast path, batched iFFTs, real LJ kernels, `inference_mode`, ImGui trims, XPUGraphs, circle VBO, cap/workspace/chunking changes, CUDA texture present, Taichi fusions and atomics, spectral forces, NGP, a Vulkan particle backend, frame pacing | various | refuted: negligible, slower, or infeasible | Rejected |

The critic's main idea, moving particles into Taichi Vulkan ndarrays on the laptop, was rejected. Each step would hand 2 × 16 MB grids across through the host, costing ~12–18 ms per step (§5.3), which outweighs the 4–6× faster particle kernels at the default 1M particles.

---

## 9. Physics/FFT recheck, zoom and boundary cleanup (2026-10-24)

A read-only recheck of `physics/` and the kernels against `master` after PR #13, then implemented on branch `feat/zoom-wheel-cleanup`. PR #13 had already fixed the spring sign flip beyond 2·range, the hollow PM Lennard-Jones core (PM kernels are now integrated from the clamped N-body force), the hidden N-body LJ `vel *= 0.99`, and the N-body LJ sign. Measured on the RTX 5090 desktop (CUDA, Taichi kernels), back to back against a `master` worktree, 3 alternating pairs each.

| ID | Finding / change | Where | Measured | Status |
|---|---|---|---|---|
| A1 | Periodic gravity/Coulomb with a finite force range used the analytic Yukawa kernel `1/(k² + 1/range²)`, whose force `(r/range)·K₁(r/range)/r` is not N-body's `exp(-r/range)/r`: ~23% stronger at 0.4·range, ~39% at the range. The parity tests only ran unscreened. Now only unscreened periodic gravity/Coulomb use the analytic kernel; screened ones sample the N-body law like every other kernel. | `potentials.uses_analytic_kernel` | PM matches the law within 5% at 30–200 cells, range 300 and 1000 (`test_screened_periodic_pm_matches_nbody`; all 8 cases fail on `master`); step cost unchanged | Done |
| A5 | `sample_forces` (spawn orbit speeds) used `padding_mode='border'` on the unpadded grid, so within half a cell of the edge it replicated instead of wrapping in periodic mode. It now samples a one-cell padded copy (circular when periodic, replicate when open) with the CIC stencil's coordinates, i.e. exactly the gather. | `pm_solver.sample_forces` | `test_sample_forces_matches_the_cic_gather_at_the_edge` | Done |
| R1 | Every Fourier kernel is now real float32. The sampled kernels are FFTs of an even grid (minimum-image offsets), so the imaginary part is rounding noise (≤1.4e-7 of the real part, measured for all kinds, periodic and isolated); only `.real` is kept. | `potentials._sampled_kernel` | half the kernel memory (e.g. 4096×2049 isolated: 67 → 34 MB); real × complex multiply | Done |
| B1 | The central difference's 1/(2·dx) was two full-grid `mul_` passes per step. It's folded into the cached `K_eff` (the solver keeps `phi_scaled = phi/(2·dx)`; `phi` is a property; the potential view rescales the viewport) and into the pressure's 1/ρ scale. | `pm_solver`, `grid_ops.neg_gradient(prescaled=)` | micro: neg_gradient 1.67 → 0.76 ms on 8192², 0.066 → 0.055 ms on 2048² | Done |
| B2 | Harmonic mean-field 1/N was a complex half-grid multiply every step. It now rides in `K_eff` (cache key includes N, so it rebuilds only when N changes). | `pm_solver._compute_field` | micro: 0.38 ms/step on 8192², 0.011 on 2048² | Done |
| B3 | Sort tiles were capped at 16 cells, so 8192² grids got int32 keys (262k tiles). The cap is now 32, keeping int16 keys (65,536 tiles). | `engine.__init__` | argsort at 4M: int32 0.225 → int16 0.125 ms | Done |
| B4 | Hand `rfft2` the deposit's padded interior instead of copying it into `density_grid`. | torch backend | rejected: an rfft2 of the strided view (1.34 ms on 8192²) costs the same as copy + contiguous rfft2 (0.38 + 0.97 ms) | Rejected |
| B5 | N-body Taichi kernel: potential kind, periodic and screened are `ti.template()` arguments (one branch-free kernel per combination, no `exp` when unscreened), one `rsqrt` instead of a `sqrt` and per-pair divisions, minimum image by multiplication. | `taichi_nbody.nbody_accel_kernel` | 25k step: unscreened open 5.05 → 1.92 ms (2.6×), screened periodic 5.03 → 2.41 ms (2.1×) | Done |
| — | Reflective walls removed (the user's request): `BOUNDARY_MODES = ('open', 'periodic')`. | `engine` | — | Done |

PM frames on the shipped 2048² config (`bench_frame.py`, step + render, ms): open 1M 1.29–1.32 + ~3.2 → 1.28–1.41 + ~3.3, periodic 1M 0.96–1.01 → 0.91–0.95, periodic 4M 1.01–1.15 → 0.98–1.08. At 2048² on the 5090 the PM changes are within noise or a few percent; their gains show on large grids and slow memory (8192² below; the B390's ~10× lower bandwidth).

8192² (desktop-style config: cell 1, 3840×2160, `MAX_PARTICLES` 16M, temporary `config.json`), engine step in ms, `master` → branch, 3 pairs each (render unchanged, ~4.2–5.0 ms):

| Case | `master` | Branch | Change |
|---|---|---|---|
| periodic gravity, 4M | 5.53–5.55 | 4.85–4.91 | −12% |
| periodic gravity, 16M | 6.32–6.41 | 5.75–5.76 | −9% |
| open gravity (16384² isolated FFT), 4M | 14.22–14.24 | 13.59–13.66 | −4% |
| periodic springs, 4M | 5.96–6.01 | 4.87–4.91 | −18% |

Not changed: A6 (CIC window deconvolution in `K_eff`; optional, not requested; done later in §10) and range-aware isolated padding (only saves time with screening on, and screening is now off by default).

---

## 10. Open boundary only, CIC deconvolution, 8k-grid cleanup (2026-12-10)

Branch `perf/8k-grid` (PR #17), for the 8192² / cell-1 desktop profile. The user asked for efficiency fixes without major changes, working zoom, pan and brush resize, CIC deconvolution, and no wraparound at the mesh edges.

| ID | Change | Where | Measured | Status |
|---|---|---|---|---|
| C1 | Periodic boundaries removed. Open (delete on exit, isolated zero-padded FFT) is the only boundary: no `boundary_mode`, `toggle_boundary`, `kernels.wrap`, wrapped CIC or minimum-image distances. | engine, kernels, pm_solver, potentials, nbody_solver, panel | `test_nothing_wraps_around_at_any_edge`, `test_no_attraction_through_the_edge` | Done |
| C2 | Gas-pressure smoothing used an unpadded FFT, so mass at one edge pushed particles at the other. It now smooths the padded spectrum. | `pm_solver._apply_pressure` | right-edge pressure ≤1e-4 of the left clump's (`test_pressure_smoothing_does_not_wrap`) | Done |
| C3 | The band-passed main view filtered the unpadded spectrum, so a clump at one edge showed a 20–40% ghost at the other. It now filters the padded spectrum (`filtered_density`). | `mesh_renderer.render_pm` | `test_bandpass_view_does_not_wrap` | Done |
| A6 | CIC deconvolution: `K_eff` ÷ `W(k)²`, gain capped at 4×, for gravity, Coulomb and springs. Not Lennard-Jones: its steep core rang out past σ and flipped the tail's sign on 2048² / cell 4. `CIC_DECONVOLVE`, default on. | `pm_solver`, `potentials.cic_deconvolution` | mean radial pair-force bias at 2 cells: 8192² −14% → −5%, 2048² −5% → −4%; far-field direction error ≤1.3% (uncapped: 8–12% on 2048²) | Done |
| P1 | `rho_k` (minimap) is a strided view of the solve's padded spectrum instead of its own `rfft2`. | `pm_solver.rho_k` | one 8192² FFT less per minimap refresh | Done |
| P2 | Particle deletion: one `nonzero` + `index_select` into the sort's swap buffers instead of three boolean-mask copies and copies back. | `engine._compact` | — | Done |
| U1 | Brush ring is a solid 128-segment line loop (host VBO, `PyCanvas.lines`), held at the drag start during a Ctrl+RMB resize. | `overlays`, `ggui_present`, `input` | `test_brush_ring_stays_put_while_resizing` | Done |
| P3 | GPU-to-GPU frame present (CUDA ndarray handed to GGUI). | `ggui_present` | Taichi 1.7.4: `get_field_info` is broken for ndarrays, and a hand-built `TaichiNDarray` source crashes (access violation) on the CUDA arch | Rejected |

Engine step at 8192² (cell 1, 3840×2160, `bench_frame.py`), ms. Only one `master` run finished before Blender took the GPU again; branch from 4 clean runs:

| Particles | `master` | Branch |
|---|---|---|
| 1M | 14.6 | 13.8–14.2 |
| 16M | 16.0 | 15.4–15.7 |
| 100M | 25.7 | 24.8–25.1 |

The 16384² isolated FFT dominates the step until ~100M particles. These changes are about accuracy and correctness; speed moves by a few percent at most.

---

## 11. FFT minimap removed, persistent FFT padding (2026-12-15)

Branch `perf/fft-padding`. The user asked to remove the FFT minimap and all FFT filtering, and to plan speeding up the 16384² isolated solve. A read-only design panel (four approaches plus a judge) estimated the 8192² solve at ~17.7 GB of memory traffic per step (~10–12 ms of the ~14 ms step at 1M): cuFFT passes ~55%, padding/copies/multiply ~35%, gradient ~6%, particle work ~3% at 1M.

| ID | Change | Where | Measured | Status |
|---|---|---|---|---|
| D1 | FFT minimap, band-pass view and its filter removed: thumbnail and overlay plumbing, panel buttons and sliders, `show_fft` / `minimap_interval` / `bp_*` settings, the solver's `rho_k` / `filtered_density` / `k_sq` and `padded_k_sq`. The separate density spectrum is no longer kept between steps. | renderer, presenter, panel, view_state, settings, config, pm_solver, potentials | `test_render_pm_has_no_fft_views` | Done |
| F1 | Persistent zero-padded FFT buffers: the deposit lands in a row-padded `(H, S)` buffer (`density_grid` is its view) and the row spectrum is copied into a persistent `(S, S/2+1)` column buffer, so neither transform takes `n=`. With `n=`, ATen's `resize_fft_input` ran `constant_pad_nd` (allocate, zero-fill, copy) for both: ~3.2 GB of traffic replaced by one 1.07 GB copy at 8192². The kernel multiply now runs in place unless the same step's pressure needs the spectrum, and the pressure smoothing runs in place. Memory: the persistent column buffer (1.07 GB at 8192²) takes the place of the spectrum master kept between steps, and the row-padded deposit buffer is 0.54 GB instead of 0.27 GB, so held memory is ~0.27 GB higher (0.54 GB with Coulomb pressure). The per-step 1–2 GB padded temporaries are gone. | `pm_solver._padded_rfft`, `_compute_field`, `_apply_pressure`, both backends' `deposit` | bit-identical (`test_padded_rfft_is_bit_identical_to_n_padding`, `test_field_is_bit_identical_to_the_n_padded_solve`); 8192² field solve at 1M 12.2–12.5 → 10.7–10.9 ms, Coulomb + pressure 27.0–27.5 → 24.3–24.5 ms, 2048² 0.75 → 0.69 ms (table below) | Done |
| T1 | `bench_frame.py --solve-only` (device-event timing of the field solve, median/p10/p90, peak memory) and `--pressure`; `tools/profile_field.py` (kernels per solve, spectrum vs `K_eff` strides, cuFFT launches at S and S/2). | tools | — | Done |

Field solve, `bench_frame.py 1e6 --solve-only` (device events, median of 50; RTX 5090, idle GPU, 3 alternating pairs, the same tool on both sides):

| Case | `master` | Branch | Change |
|---|---|---|---|
| 8192², gravity | 12.48 / 12.17 / 12.20 ms | 10.83 / 10.71 / 10.85 ms | −1.35 to −1.65 ms (−12%) |
| 8192², Coulomb + isothermal pressure | 27.02 / 27.50 / 27.04 ms | 24.46 / 24.34 / 24.41 ms | −2.6 to −3.2 ms (−10%) |
| 2048² (`PPS_PROFILE=xpu`), gravity | 0.75 / 0.76 / 0.76 ms | 0.69 / 0.69 / 0.69 ms | −0.06 ms (−8%) |

Peak allocated memory during the solve: gravity 9.08 → 9.22 GB, Coulomb + pressure 10.96 → 10.29 GB.

Whole `engine.step` on the branch (`bench_frame.py 1e6 16e6 1e8`, 3 runs): 1M 11.8–12.2 ms, 16M 13.4–13.5 ms, 100M 22.3–23.0 ms. The same runs on `master` failed: the branch's `bench_frame.py` calls `render_pm` without the `ui_w` argument `master` still takes. So there is no same-session step A/B; the §10 numbers (1M 13.8–14.2, 16M 15.4–15.7, 100M 24.8–25.1 ms) are from another day.

`profile_field.py 1e6` at 8192² (device kernels per solve, idle GPU): `master` 11.85 ms, branch 10.55 ms. The branch no longer runs the two `constant_pad_nd` fills (0.66 + 0.46 ms) or the padded-input copy (0.36 ms); it adds the 0.72 ms copy into the column buffer. What is left, per solve:

| Kernel | ms |
|---|---|
| forward column FFT (`regular_fft`, length 16384, transposed layout) | 2.79 |
| kernel multiply (`BinaryFunctor<complex>`, ATen's non-vectorised strided path) | 2.14 |
| inverse column FFT (`vector_fft`) | 1.43 |
| transposing copy (the `irfft` input clone) | 1.00 |
| gradient (4 adds) | 0.72 |
| copy into the column buffer | 0.72 |
| row R2C / row C2R | 0.72 / 0.70 |
| deposit (zero + scatter) | 0.32 |

The padded spectrum comes out with strides `(1, 16384)` while `K_eff` is row-major `(8193, 1)`. A length-16384 column FFT and a length-8192 one each take a single cuFFT launch.

Next-round candidates, from these numbers:
- **`K_eff` in the spectrum's layout** (exact): the multiply moves ~2.7 GB in 2.14 ms (~1.26 TB/s) on the strided path. Matching `K_eff`'s strides to the spectrum's should let it vectorise. Expected 0.3–0.8 ms.
- **`irfft2` for the inverse** (exact to rounding): removes the 1.0 ms transposing clone; cuFFT reads the strided input itself. 0–0.5 ms; holds 0.54 GB more.
- **Even/odd split of the column FFT: dropped.** Both lengths take a single cuFFT launch, so the split saves no pass and adds twiddle and combine traffic.

Rejected by the panel, with reasons: complex32 FFTs (the DC term overflows fp16; no XPU half FFT), CUDA graphs (launch gaps <0.1 ms; Taichi kernels can't be captured), `torch.compile` and cuFFT callbacks (Triton / a compiled extension), `out=` FFT variants (compute into a temporary, then copy), inverse-output pruning and 2×2 quadrant splits on their own (the twiddle/combine passes cost more than they save), DCT/DST, Vico–Greengard and James methods (no R2R transforms in torch; no byte saving or Laplacian-only), occupied-box padding (scene-dependent frame time), a fused gradient kernel (~0.2 ms, below the A/B noise floor), and multi-rate field updates by default (already opt-in, `FIELD_INTERVAL`). The two-grid long/short-range split (~4.5–6.5 ms more) changes forces by ~0.1% and adds 250–350 lines, so it was not proposed under "keep the simulator mostly as is".

## 12. Fused frame core (2026-12-24)

Branch `perf/fast-frame-core`, compared with `master` b2c3449. Aim: fewer passes over the grids and particles, no GPU sync per step, and the GPU busy while the CPU presents.

| ID | Change | Where | Measured (8192², RTX 5090) | Status |
|---|---|---|---|---|
| G1 | Force strength (G, Coulomb constant, spring k / N) split from the kernel's shape: it multiplies the gathered force, so it acts on the next step without a rebuild or debounce. | `potentials.strength`, `unit_params` | — | Done |
| G2 | Column FFTs over a transposed, contiguous buffer, so the kernel multiply walks both operands in memory order. The path for every device and mesh size. | `convolution.TorchConvolution` | field solve at 1M 10.8 → 9.4 ms | Done |
| G3 | The whole column half (zero-pad, FFT, kernel, inverse FFT, crop) in one Taichi kernel, 16 KB of shared memory per column; the padded columns are never stored. CUDA and 8192² only. | `taichi_fft.column_conv`, `TaichiConvolution` | field solve at 1M 10.5 → 7.0 ms, deposit included (3.6 ms of it `column_conv`); compiles for ~20 s once per machine, ~1 s per start | Done |
| G4 | Pressure smoothing in real space (separable, zeros around the mesh) instead of a padded FFT; in one Taichi kernel where the kernels are fused. | `kernels.smooth` | 1.1 / 1.3 / 2.4 / 5.3 ms at σ = 1 / 1.5 / 4 / 10 cells (torch's `conv1d`: 2.5 / 2.6 / 3.2 / 4.9, so slightly slower at the slider's end only) | Done |
| G5 | One particle pass: gather from phi without force grids, kick, drift, park escapes, deposit for the next solve, splat the view. Block-local deposit in shared memory on CUDA. | `taichi_particles.advance_local_kernel`, `advance_kernel` | the pass alone: 1.03 ms at 16M, 3.42 ms at 100M (before, as four passes: 2.4 and 12.0) | Done |
| G6 | Escapes are parked and dropped at the next sort, instead of a test, a sync and a compaction in every step. The solver keeps the last pass's density only while a key over torch's write counters matches. | `particles.ParticleStore`, `pm_solver._density_state` | — | Done |
| G7 | Taichi 1.7.4 keeps the tensors of each kernel's first call alive for the whole process. Kernels are now compiled on one-element arrays first. | `kernels/taichi_launch.py` | 1.1 GB | Done |
| G8 | Overlapped presentation: the CPU hands frame k−1 to GGUI while the GPU computes frame k. One frame of latency. On with CUDA and the fused kernels (`OVERLAP_FRAMES`). | `render/frame_presenter.py`, `app.py` | whole frame at 1M, serial vs overlapped, 3 pairs: 23.1 / 24.8 / 24.9 → 17.6 / 18.9 / 18.7 ms | Done |
| G9 | Force arrows sample the potential at their feet only, and go to GGUI as host vertices with their frame, without Taichi fields. | `render/arrows.py`, `grid_ops.sample_gradient` | queuing the vertices: 0.38 ms of CPU, 0.72 while the camera moves (the cells around the feet are kept while it is still) | Done |
| G10 | The colour table cache was keyed by memory address, so a new theme tensor could inherit a freed one's colours. It never happened in the app, which keeps its themes; a test ran into it. | `colormap.color_lut` | `test_color_table_is_not_reused_for_another_theme` | Done |
| T2 | `bench_frame.py`: median, p90 and p99 of step, present and the whole overlapped frame, `--present`; `tools/_common.py`. | tools | `test_tools.py` | Done |

The branch was then reviewed. These came out of it:

| ID | Change | Where | Measured (8192², RTX 5090) | Status |
|---|---|---|---|---|
| H1 | Zooming, changing the theme, painting and dragging a slider with pressure on waited for the GPU, because of small tensors created from Python values and a boolean mask. A wait cancels the overlap of that frame. | `mesh_renderer`, `grid_ops.gaussian_weights`, `engine.add_galaxy`, `ParticleStore.contains_disk` | whole frame at 1M: zoom 22.0 → 17.8 ms, paint 24.8 → 18.8 ms (18 ms with nothing going on); at 100M: zoom 25 → 19.9 ms, paint 28.1 → 23.6 ms. `test_no_waits.py` | Done |
| H2 | Gas pressure is sampled from the smoothed density inside the particle pass, instead of being built as two force grids. | `taichi_grid.pressure_at`, `interface.Gas` | pressure adds 1.1 ms per step at 1M (was 5.0) and 2.2 ms at 100M | Done |
| H3 | Erasing parks particles in one Taichi pass instead of reading a count back and compacting the arrays in every frame. | `taichi_particles.park_disk_kernel` | 0.6 ms at 90M particles; whole frame at 100M 29.6 → 23.4 ms | Done |
| H4 | The separate deposit of frames that paint or erase sums in shared memory too. | `taichi_grid.deposit_local_kernel` | 16M 0.89 → 0.39 ms, 100M 4.43 → 1.12 ms | Done |
| H5 | Painting without a pause put the sort off for as long as it lasted. The sort now runs right after the step that sets the painted disks' orbit speeds. | `engine._step_pm` | `test_sort_is_due_not_scheduled` | Done |
| H6 | Where Taichi has to copy arrays in and out, a pass without a splat could overwrite the count of escaped particles: the same dummy array stood in for two arguments. | `TaichiBackend._dummy` | `test_escapes_are_parked_counted_and_ignored` | Done |
| H7 | An image or a stroke that did not fit was cut short although parked particles held enough slots; and assigning `num_active` with parked particles around could lose rows. The first now drops them, the second is an error. | `ParticleStore.free_slots`, `engine.num_active` | `test_a_nearly_full_engine_reuses_the_slots_of_particles_that_left`, `test_rows_cannot_be_filled_while_particles_are_parked` | Done |
| H8 | N-body mode still built the PM solver and 100M particle slots. | `engine.__init__` | 3.85 → under 0.01 GB allocated at 25k | Done |
| H9 | An unknown `KERNEL_BACKEND` silently meant `"torch"`. It is an error now. | `kernels.make_backend` | `test_unknown_backend_is_an_error` | Done |

### Final A/B

RTX 5090, 8192² mesh, 3840×2160 view, offscreen, 100 frames after 60 steps, the same script on both sides. Medians, from 2 alternating pairs after the review (900 steps: one), averaged. p99 is the second slowest of the 100 frames. The desktop and other programs were open.

- **Step** is `engine.step` plus the splat of the view, with the GPU synchronised after each.
- **Frame** is the step, the image and GGUI's hand-off, plus a stand-in for `window.show()`: reading GGUI's depth buffer, which makes it draw. `show()` itself needs a visible window and was **not measured**.

| Case | Step, `master` | Step, branch | p99 | Frame, `master` | Frame, branch |
|---|---|---|---|---|---|
| 1M | 10.92 ms | 6.34 ms | 12.3 → 7.0 ms | 29.2 ms | 19.3 ms |
| 16M | 12.44 ms | 7.07 ms | 14.9 → 8.8 ms | 30.9 ms | 18.8 ms |
| 100M | 23.38 ms | 13.28 ms | 37.0 → 22.1 ms | 41.8 ms | 21.1 ms |
| 100M, after 900 steps | 27.03 ms | 17.14 ms | 41.5 → 26.3 ms | 45.9 ms | 23.6 ms |
| 1M, isothermal pressure | 21.17 ms | 7.45 ms | 22.4 → 8.1 ms | 39.3 ms | 18.9 ms |
| 1M, polytropic pressure | 21.21 ms | 7.45 ms | 22.2 → 8.2 ms | 39.2 ms | 19.2 ms |
| 1M, Coulomb + isothermal | 24.74 ms | 7.73 ms | 25.6 → 8.4 ms | 42.8 ms | 19.5 ms |
| 100M, isothermal pressure | 33.36 ms | 15.54 ms | 47.2 → 24.3 ms | 51.6 ms | 23.8 ms |
| N-body, 25k | 1.74 ms | 1.74 ms | 2.2 → 2.2 ms | 4.3 ms | 4.4 ms |
| 2048² laptop profile, torch kernels, 1M (on the 5090, not the Arc) | 0.92 ms | 0.82–0.92 ms | 1.3 → 1.2 ms | 12.4 ms (the other run was disturbed: 20.4) | 12.3 ms |

The frames varied by about 1 ms from run to run; a session before the review measured 17.7, 17.9 and 20.6 ms on the branch at 1M, 16M and 100M, with the same steps.

Memory: 7.70 → 5.55 GB allocated after 60 steps; peak 10.92 → 6.08 GB at 1M and 16M, 10.92 → 8.57 GB at 100M, 12.53 → 6.35 GB at 1M with isothermal pressure. N-body: 4.12 GB → under 0.01 GB.

Accuracy: force error against a float64 solve at 8192² 3.1e-4 rms with the Taichi kernel and 3.2e-4 with torch. The two agree to 4–6e-7 of phi for all four potentials. Trajectories after 40 steps differ from `master` by a median of at most 6e-3 cells, with Lennard-Jones excepted: it is chaotic, and `master` differs from itself there too.

### Targets that were missed

| Target | Result |
|---|---|
| Frame ≤ 16.5 ms at 1M, ≤ 17.0 ms at 16M | 17.7 and 17.9 ms before the review, 19.3 and 18.8 ms in the last session. The targets came from a prototype measured in an earlier session (14.7 and 15.0 ms). Rerun next to the 17.7 ms, the 1M prototype took 17.4–17.8 ms and `master` 28.5–28.8 (25.4 before), so GGUI's hand-off was slower on those days, not the branch. |
| Allocated ≤ 5.5 GB | 5.55 GB. Left as it is: what remains is used from one step to the next. |

Met since the review: isothermal pressure ≤ 4.5 ms per step (5.0 before, 1.1 now). The arrows' target of ≤ 1.5 ms per frame was borderline and is now met with room to spare. They add 1.0–1.2 ms at 1M (3 runs; 1.2–1.6 before). On `master` they added 0.7–0.9 ms by the same measure, not the 4–5 ms assumed before. `master`'s frame is serial, so the two are not directly comparable, but the arrows did not get cheaper: what is left is launching the small torch operations and GGUI's own line drawing.

### What limits the frame now

> The hand-off was not a hard limit: §13 has its cause and the fix.

GGUI's hand-off of the 4K image: `set_image` plus the draw took ~16 ms of CPU on their own when measured before the review (1.0 ms for an empty frame), against 6.34 ms for the step. Its cost jumps between a 3.2 and a 3.7 MB image, so a render cell size of 2 (1080p) does not help, but 4 does. Not tested: the Intel Arc (nothing here ran on it; its path is the torch one, with serial presentation), and a visible window.

### Rejected

| Idea | Why |
|---|---|
| Giving GGUI the image on the GPU | Taichi 1.7.4 on the CUDA arch reads a CUDA allocation as one of GGUI's own Vulkan device: access violation (also P3 in §10). `set_image_texture` needs program and GGUI on the same device. |
| Presenting from a second thread | `set_image` holds the GIL. |
| Row FFTs in a Taichi kernel | 1.83 ms against 1.72 for torch's. |
| `K_eff` in the strided spectrum's layout, `irfft2` for the inverse (candidates of §11) | Superseded by G2 and G3. |
| 512 threads and radix 8 in `column_conv` | 6.2 ms against 3.8: fewer registers per thread. One sparse twiddle table: 3 ms slower. |
| One Taichi kernel permuting position, velocity and mass at the sort | 3.7 ms against 3.9 for three `index_select`s at 100M: no real gain. |
| torch sort keys below a few million particles | They save 0.35 ms at 1M, but only once in 50 steps: not worth a second code path. |
| `use_charge` as a template argument of the particle pass | No measurable gain (1.02–1.03 ms against 1.03 at 16M). |
| Sorting more often in violent scenes | Estimated ~1 ms on average at 100M, for more frequent hitches. Measured later, with gas pressure, it was 4 ms: §14 sorts every 12 steps. |
| Centring the deposit patch on its block's mean position | No reliable gain with a stale sort. Moving it with the block in the step is another matter: §15. |

Known and left as they are: the springs' 1/N uses `live_count`, which lags a few steps behind escapes and erasing; a brush stroke across the edge of the mesh still masks its particles, and so waits for the GPU.

Next, if the hand-off ever stops being the limit: a sort spread over several steps (the slowest steps at 100M are the ones that sort, and the only regular ones that wait for the GPU).

## 13. Upload heap, Lennard-Jones, resolution at run time (2026-12-25)

Branch `feat/runtime-multipliers`, compared with `master` 3de455e (§12). It also passes the configuration into every module instead of keeping it in globals, and lets a mouse gesture belong to its press; AGENTS.md describes both.

### Upload heap

**Cause of the slow hand-off (§12).** Without Resizable BAR, the RTX 5090 shows the CPU a 214 MiB Vulkan heap that is both device-local and host-visible. GGUI's allocator puts a new staging buffer there for every image and frees it again, which is slow. If the heap is full, it uses host memory instead, which is fast.

**Fix.** `runtime/upload_heap.py` fills that heap with memory it never uses, before the window is created (`display.HOLD_UPLOAD_HEAP`).

#### How much to leave free

GGUI's hand-off of one image plus the `show()` stand-in, without simulation: medians of 60 calls in a 3840×2160 window (offscreen), two runs. Of the 214 MiB, 201 could be allocated; the rest belongs to the driver and other programs. "Left" counts from what could be allocated.

| Left | Held | 640×360 | 960×540 | 1280×720 | 1440×900 | 1600×900 | 1920×1080 | 2560×1440 | 2880×1800 | 3840×2160 |
|---|---|---|---|---|---|---|---|---|---|---|
| 0 | 201 | 1.8 | 2.0 | 2.0 | 2.2 | 2.2 | 2.3 | 2.7 | 3.1 | 3.8 |
| 2 | 199 | 4.1, 4.2 | 4.3, 3.6 | 2.1, 2.0 | 2.1 | 2.1, 2.2 | 2.3 | 2.7 | 3.1, 3.3 | 4.0 |
| 3 | 198 | 6.1, 5.8 | 3.6, 3.5 | 2.1, 2.0 | 2.1, 2.2 | 2.2 | 2.3, 2.4 | 2.7, 2.8 | 3.1 | 4.2 |
| 4 | 197 | 1.2, 1.1 | 1.4, 1.5 | 1.6 | 1.7, 1.6 | 1.7 | 1.8 | 2.2 | 2.6 | 3.6, 3.5 |
| **5** (used) | 196 | 1.2 | 1.5, 1.4 | 1.6 | 1.6, 1.7 | 1.7 | 1.8 | 2.2 | 2.6, 2.5 | 3.5 |
| 6 | 195 | 1.2 | 1.4 | 1.6 | 1.7, 1.6 | 1.7 | 1.8, 1.9 | 2.2 | 2.5, 2.6 | 3.5, 3.7 |
| 7 | 194 | 1.2 | 1.4, 1.5 | **5.6, 14.7** | 1.6, 1.7 | 1.7 | 1.8 | 2.2, 2.3 | 2.6 | 3.6 |
| 8 | 193 | 1.2 | 1.4 | **4.8, 6.2** | 1.7 | 1.7 | 1.8 | 2.2 | 2.6 | 3.5, 3.3 |
| Not held | 0 | 1.2 | 1.4 | 17.2 | 15.1 | 13.1 | 30.8 | 9.6 | 19.0 | 20.7 |

Milliseconds. Windows of 2560×1440 and 1920×1080 gave the same picture: 4 to 6 MiB are fast for every image, 7 and 8 are not at 1280×720, 2 and 3 are not for the two smallest.

The first version left 22 MiB of the heap's *size*, so 9 MiB of what could be had (192 held), and was tried with three image sizes only. The review found that this made render x2 slower than x1 in 1440p and 1800p windows. So the hold now takes everything and gives 5 MiB back, whatever other programs have. Whole `App.frame` at 1M, physics x2 (median, two runs; the first version's numbers are the review's):

| Window | Render x1 | Render x2, first version | Render x2 now | Render x4 |
|---|---|---|---|---|
| 1920×1080 | 3.9, 4.0 ms | - | 3.6, 3.7 ms | 3.4, 3.5 ms |
| 2560×1440 | 4.3 ms | 7.8, 10.8 ms | 3.9, 3.8 ms | 3.6 ms |
| 2880×1800 | 4.5, 4.6 ms | 12.8, 9.5 ms | 4.0 ms | 3.7 ms |
| 3200×1800 | 4.6 ms | 14.1, 8.0 ms | 4.1 ms | 3.7 ms |
| 3840×2160 | 5.1, 5.2 ms | 4.4 ms | 4.3 ms | 4.1, 4.0 ms |

If another program gives back some of the heap while the app runs, an image can fit in again and be slow.

#### Result

Frame with the `show()` stand-in, 4K view, gravity; median of three alternating rounds, with their range.

| Particles | `master` (3de455e) | Branch, not held | Branch, held |
|---|---|---|---|
| 1M | 19.54 ms (19.42-20.82) | 19.37 ms (19.25-19.51) | 9.36 ms (9.31-9.47) |
| 16M | 19.47 ms (19.37-19.93) | 19.53 ms (19.35-19.56) | 10.23 ms (10.21-10.31) |
| 100M | 21.38 ms (21.36-21.39) | 21.20 ms (21.19-21.28) | 17.45 ms (17.37-17.56) |

The step itself did not change (6.32, 7.03 and 13.23 ms).

The table was measured with 192 MiB held; at this picture size it makes no difference.

**N-body gains nothing:** at 25k a frame takes 4.31-4.52 ms without the hold and 4.31-4.37 ms with it (three runs each). So the app, and `bench_frame.py`, only take it in PM mode. (Until §14: N-body now shows the same picture as the mesh, and holds the heap too.)

**Side effect:** while the app runs, other programs find that heap full and use host memory too. **Not tested:** a visible window, another driver, Resizable BAR on.

### Overlapped frames, measured again

Frames were overlapped because the hand-off took longer than the step (§12). With the heap held it no longer does, so: serial against overlapped, whole frame with the `show()` stand-in, 4K window, gravity, heap held (196 MiB). Medians of three alternating rounds; no two rounds of a case differed by more than 0.3 ms.

| Particles | Physics | Render | Serial | Overlapped | Saved |
|---|---|---|---|---|---|
| 1M | x1 | x1 | 10.53 ms | 9.47 ms | 1.1 ms |
| 16M | x1 | x1 | 11.45 ms | 10.29 ms | 1.2 ms |
| 100M | x1 | x1 | 18.41 ms | 17.48 ms | 0.9 ms |
| 1M | x2 | x1 | 6.27 ms | 4.68 ms | 1.6 ms |
| 1M | x4 | x1 | 4.80 ms | 4.50 ms | 0.3 ms |
| 1M | x1 | x2 | 8.43 ms | 8.14 ms | 0.3 ms |
| 1M | x2 | x2 | 4.15 ms | 3.86 ms | 0.3 ms |
| 16M | x2 | x2 | 4.72 ms | 4.44 ms | 0.3 ms |
| 100M | x2 | x2 | 9.72 ms | 9.45 ms | 0.3 ms |

It is faster in every case, so `"auto"` stays as it is. The price is one frame of latency, for which there is little in return at render x2 or physics x4: `OVERLAP_FRAMES: false` is worth a try there.

### Frame rate cap

`App.run` slept for the rest of each frame by itself, and `time.sleep` wakes up 0.2-0.3 ms late. At 1M, physics x4 and render x2 (over 300 FPS without a cap), a cap of 120 gave 117.5 FPS and one of 240 gave 226. With a schedule kept across frames they give 120.1 and 240.0.

### Lennard-Jones

Hundreds of particles sit within one σ, and `master` clamped each pair force only at 5e5. Its default scene fell from 1M to 4,975 particles in 60 steps. Two changes (`potentials.py`): within 0.9 σ the force stays at its value there, and it is divided by the *crowding*, the largest average number of other particles in a particle's own σ-sized tile seen so far.

Share of the particles kept after a number of steps of 1/120 s (8192² mesh, ε 1000, σ 40, friction 0.1):

| Scene | Crowding | 60 | 120 | 240 | 480 | 960 | Highest speed seen |
|---|---|---|---|---|---|---|---|
| Start rectangle, 1M | 190 | 100 % | 100 % | 100 % | 99.96 % | 95.7 % | 720 |
| Brush disk, 785k | 3,952 | 100 % | 100 % | 100 % | 99.3 % | 89.4 % | 1,564 |
| Start rectangle, 30k | 5.7 | 100 % | 100 % | 100 % | 99.98 % | 95.2 % | 800 |
| N-body, 6k | 1.1 | 100 % | 100 % | 100 % | 99.93 % | 95.4 % | 809 |
| N-body, 25k | 4.8 | 100 % | 100 % | 100 % | 99.97 % | 95.2 % | 710 |

Cost at 1M: 7.00 ms per step with the crowding and 6.38 ms without, so 0.62 ms: 0.36 for the division of phi and 0.33 for the tile sums at σ = 40 cells (0.2 at 200 cells, up to 0.8 at 1 to 2).

The price: a dense brush stroke weakens the force in the whole scene, and PM remains inaccurate around the edge of the core (AGENTS.md).

### Resolution at run time

`engine.set_physics_multiplier` and `MeshRenderer.set_render_multiplier`. Conditions as in §12: 3840×2160 window, offscreen with the `show()` stand-in, 100 frames after 60 steps. Upload heap held on both sides. Medians of three runs (`master` and branch alternating), with the range of the frames.

| Particles | Physics | Render | Step | p99 | Frame | Peak memory |
|---|---|---|---|---|---|---|
| 1M, `master` | x1 | x1 | 6.33 ms | 7.1 ms | 9.81 ms (9.64-10.04) | 6.08 GB |
| 1M | x1 | x1 | 6.34 ms | 7.4 ms | 9.77 ms (9.66-9.78) | 6.08 GB |
| 1M | x2 | x1 | 2.08 ms | 2.7 ms | 5.26 ms (5.18-5.74) | 4.47 GB |
| 1M | x4 | x1 | 0.60 ms | 1.1 ms | 5.05 ms (4.68-5.10) | 3.70 GB |
| 1M | x8 | x1 | 0.58 ms | 1.3 ms | 4.93 ms (4.87-4.93) | 3.57 GB |
| 1M | x1 | x2 | 6.31 ms | 7.1 ms | 8.46 ms (8.44-8.55) | 6.08 GB |
| 1M | x2 | x2 | 2.06 ms | 2.6 ms | 3.99 ms (3.99-4.00) | 4.47 GB |
| 16M, `master` | x1 | x1 | 7.05 ms | 9.5 ms | 10.66 ms (10.56-10.69) | 6.08 GB |
| 16M | x1 | x1 | 7.06 ms | 8.8 ms | 10.69 ms (10.65-10.75) | 6.08 GB |
| 16M | x2 | x1 | 2.58 ms | 4.3 ms | 5.43 ms (5.34-5.46) | 4.55 GB |
| 100M, `master` | x1 | x1 | 13.27 ms | 23.0 ms | 17.76 ms (17.70-17.81) | 8.57 GB |
| 100M | x1 | x1 | 13.35 ms | 23.5 ms | 17.75 ms (17.73-18.00) | 8.57 GB |
| 100M | x2 | x1 | 7.34 ms | 17.3 ms | 11.64 ms (11.61-11.74) | 7.09 GB |
| 100M | x4 | x1 | 4.16 ms | 14.1 ms | 8.45 ms (8.27-8.67) | 6.59 GB |
| 100M | x8 | x1 | 3.59 ms | 13.4 ms | 7.70 ms (7.57-7.71) | 6.46 GB |
| 100M | x1 | x2 | 13.05 ms | 23.5 ms | 16.11 ms (16.06-16.11) | 8.57 GB |
| 100M | x2 | x2 | 6.83 ms | 17.4 ms | 9.70 ms (9.66-9.80) | 7.09 GB |

Without the hold, the x1 frames take 21.25 ms on `master` and 21.48 on the branch at 1M, 21.43 and 20.99 at 16M, 22.25 and 22.18 at 100M. N-body at 25k: 1.73 and 1.74 ms per step. Laptop profile with torch kernels at 1M (on the 5090, not the Arc): 0.82 ms on both. No difference in this paragraph is larger than the noise. The 0.6 % at 100M x1 was there in every pair.

- **Switching** at 100M takes 17 to 25 ms to a coarser mesh and 48 to 51 ms back to x1, with the first step on the new mesh. An app that starts at x2 has to compile the 8192² FFT kernel at its first switch to x1: 1.09 to 1.13 s (three runs) from Taichi's disk cache. Without the cache it is the ~20 s of §12 (G3), not measured again. Another render mesh costs 0.1 ms and an ordinary frame.
- **Memory:** the old mesh is released before the new one is allocated, so the peak of a switch to x1 (8.23 GB at 1M) is what building that kernel takes anyway. torch keeps the memory it has reserved (8.7 GB at 1M), but that does not grow with further switches.
- **Accuracy:** at every multiplier, PM and N-body agree within 5 % for pairs 20 cells apart (`test_multipliers.py`). Below about two cells the force is too weak and its direction wrong by several percent (§10), and a cell is 2, 4 or 8 times as large now.
- **Brightness:** the colour stands for particles per screen pixel, but a lone particle keeps its colour and covers a whole cell. So dense areas look the same at any render multiplier, while the sparse 1M start scene becomes 2.6 times as bright on average at x2 and 4.3 times at x4.

**Not tested:** the Intel Arc, a visible window with `show()`.

### Rejected

| Idea | Why |
|---|---|
| Lennard-Jones with the constant core only | 69 % of the 1M start scene left after 60 steps, 26 % after 120, 8 % after 240 (prototype on the 2048² mesh). |
| A crowding that follows the density down | The force grows again as the scene spreads: 43 to 87 % left after 960 steps in the prototype. |
| `avg_pool2d` for the tile sums | 0.4 ms at σ = 40 cells, 8.4 ms at 200. One axis at a time (`grid_ops.block_sums`) takes 0.2 to 0.8. |
| `torch.bincount` or `torch.unique` for the N-body tiles | They wait for the GPU. |
| Leaving a fixed share of the upload heap's size free | What matters is how much can still be had, and that depends on the other programs (table above). |
| Compiling the 8192² FFT kernel at every start, even at x2 | It would cost every start ~1 s to save one switch the same. |
| Giving the cached memory back to the driver at every switch | Not needed: it does not grow. Only done on the way back after a failed switch. |

Next candidate for coarser meshes: a fused column FFT for them, too. `TorchConvolution` does those now, and the whole step at x2 takes 2.08 ms at 1M.

## 14. Explore and see (2026-12-27)

Branch `feat/explore-and-see`, compared with `master` 30b9e86 (§13). It is about using the program: every action has a key and a button, nothing is lost by accident (undo, Esc asks), the brush paints what it says, the gas does something, and the picture shows what is there at any count and zoom. It also makes frames faster. How it all works is in §15.

### Results

RTX 5090, 8192² mesh, 3840×2160, everything offscreen with the `show()` stand-in, upload heap held on both sides. Unless noted: gravity, start rectangle, friction 0.1 on both sides, 100 frames after 60 steps, 7 alternating pairs. "Difference" is the median of the paired differences, with their range. "Not slower" means by at most 3 % or 0.2 ms, whichever is more.

| | `master` | Branch | Difference | Target |
|---|---|---|---|---|
| Step, 1M | 6.34 ms | 6.32 ms | −0.01 [−0.03, +0.01] | not slower: met |
| Step, 16M | 7.03 ms | 7.04 ms | 0.00 [−0.01, +0.04] | not slower: met |
| Step, 100M | 13.28 ms | 13.34 ms | +0.04 [0.00, +0.10] | not slower: met |
| Slowest steps (p99) at 100M, synchronised, scene frozen | 19.1 ms | 13.8 ms | −5.3 | ≤ 17 ms: met. In the moving start scene 23.1 → 18.7 ms |
| `App.frame`, 1M | 9.97 ms | 9.44 ms | −0.53 [−0.62, −0.47] | 0.6 ms faster: **missed** |
| `App.frame`, 16M | 10.71 ms | 10.40 ms | −0.31 [−0.44, −0.28] | not slower: met |
| `App.frame`, 100M | 17.00 ms | 16.56 ms | −0.44 [−0.52, −0.33] | not slower: met |
| the same, p99 | 26.6 ms | 24.6 ms | −2.6 [−4.8, −1.5] | lower: met |
| `App.frame`, 100k | 9.91 ms | 9.87 ms | 0.00 [−0.19, +0.19] | not slower: met |
| `App.frame`, 500k | 9.88 ms | 9.82 ms | −0.13 [−0.20, +0.29] | not slower: met |
| `App.frame`, 100M, physics and render x2 | 9.25 ms | 9.04 ms | −0.19 [−0.28, −0.03] | ≤ 8.1 ms: **missed** |
| N-body `App.frame`, 25k | 4.74 ms | 6.95 ms | +2.16 [+1.93, +2.46] | not slower: **missed** |
| N-body `App.frame`, 8k | 3.78 ms | 6.01 ms | +2.25 [+2.07, +2.42] | not slower: **missed** |
| N-body `App.frame`, 8k, render x2 | 3.78 ms (x1) | 3.88 ms | +0.12 [+0.02, +0.25] | |
| Step, laptop settings, torch kernels, 1M (on the 5090) | 0.81 ms | 0.82 ms | +0.01 [0.00, +0.01] | not slower: met |

**With each side's own defaults** (branch: two disks, no friction, automatic exposure; `App.frame`):

| | Frames 60-160 | Difference | Frames 600-700 | Difference |
|---|---|---|---|---|
| 1M | 9.88 → 9.41 ms | −0.54 [−0.64, −0.44] | 9.89 → 9.39 ms | −0.51 [−0.68, −0.30] |
| 16M | 10.70 → 10.39 ms | −0.29 [−0.42, −0.22] | 11.13 → 10.52 ms | −0.56 [−0.72, −0.50] |
| 100M | 17.03 → 16.09 ms | −0.94 [−1.08, −0.76] | 20.62 → 18.41 ms | −2.22 [−2.30, −1.93] |

**Gas.** Step with gas on both sides. It does not do the same work: at its default, `master`'s gas pushed nothing (and its polytropic one had γ = 1), while the branch's holds the scene up and so spreads the particles.

| | `master` | Branch | Difference |
|---|---|---|---|
| 1M, isothermal | 7.42 ms | 7.41 ms | −0.01 [−0.03, +0.02] |
| 1M, polytropic | 7.42 ms | 7.98 ms | +0.56 [+0.56, +0.58] |
| 16M, isothermal | 8.22 ms | 8.73 ms | +0.51 [+0.46, +0.53] |
| 16M, polytropic | 8.23 ms | 8.62 ms | +0.39 [+0.36, +0.40] |
| 100M, isothermal | 15.56 ms | 17.83 ms | +2.28 [+2.15, +2.33] |
| 100M, polytropic | 15.57 ms | 16.93 ms | +1.36 [+1.18, +1.38] |

The targets were at most 0.5 ms more at 1M (isothermal met, polytropic **missed** by 0.06) and at most the prototype's cost + 0.2 ms. Measured on the same particles with gas on and off, right after a sort, the gas adds 1.1 / 0.9 / 1.7 ms (isothermal; polytropic 1.6 / 1.0 / 1.7) at 1M / 16M / 100M, less than the prototype's 1.5 / 1.5 / 2.4. In whole scenes it adds 1.1 / 1.7 / 4.5 ms, because the particles are elsewhere.

**Views and colours**, against the plain density view of the branch itself (`App.frame`):

| | Density | With it | Difference | Target |
|---|---|---|---|---|
| Zoom 4, 1M | 9.45 ms | 9.88 ms | +0.44 [+0.25, +0.68] | ≤ 0.8: met |
| Speed, 1M | 9.48 ms | 9.91 ms | +0.47 [+0.32, +0.62] | ≤ 0.7: met |
| Speed, 100M | 16.54 ms | 18.15 ms | +1.61 [+1.47, +1.76] | ≤ 2.5: met |
| Direction, 1M | 9.45 ms | 10.20 ms | +0.76 [+0.66, +1.02] | |
| Force arrows, 1M | 9.42 ms | 10.35 ms | +0.91 [+0.84, +1.05] | |
| Potential view, 1M | 9.44 ms | 10.17 ms | +0.77 [+0.63, +0.93] | |

**First use** at 1M, the slowest of the 12 frames that follow; and the start of the program:

| | `master` | Branch | Target |
|---|---|---|---|
| Paint, erase | 22, 29 ms | 19, 11 ms | ≤ 25: met |
| Gas | 195 ms | 16 ms | ≤ 25: met |
| Force arrows, potential view | 48, 108 ms | 23, 16 ms | ≤ 25: met |
| Speed, direction, spread | – | 11, 11, 12 ms | ≤ 25: met |
| Another potential | 35 to 54 ms | 27 to 33 ms | ≤ 45: met |
| Start of the program, kernels cached | 3.84 s | 4.58 s | ≤ 1.5 s more: met (+0.74) |

**Peak memory** (torch): 6.16 GB at 1M (`master` 6.08; target ≤ 6.4) and 8.63 GB at 100M (8.57; ≤ 8.9). While the force range is dragged, 6.83 and 9.17 GB (≤ `master` + 1.1). `master` does not follow the slider while it moves; its rebuild afterwards takes 8.77 GB for a moment. A dragged frame takes 14.1 ms instead of 9.4 at 1M, and 21 to 22 instead of 16 to 17 at 100M. Undo comes on top, up to 4 GB.

**Multipliers** (`App.frame`, 5 pairs):

| Particles | Physics | Render | `master` | Branch | Difference |
|---|---|---|---|---|---|
| 1M | x1 | x2 | 8.72 ms | 8.41 ms | −0.29 [−0.39, −0.24] |
| 1M | x2 | x1 | 5.13 ms | 5.13 ms | 0.00 [−0.15, +0.03] |
| 1M | x2 | x2 | 4.36 ms | 4.05 ms | −0.30 [−0.36, −0.29] |
| 1M | x4 | x1 | 4.99 ms | 4.89 ms | −0.10 [−0.20, +0.01] |
| 100M | x1 | x2 | 15.42 ms | 15.16 ms | −0.29 [−0.33, −0.14] |
| 100M | x2 | x1 | 11.20 ms | 10.56 ms | −0.64 [−0.67, −0.48] |
| 100M | x4 | x1 | 7.87 ms | 7.44 ms | −0.46 [−0.51, −0.09] |

The suite takes 49.4 s for 1,506 tests (724 in 51 s before), the action tests 112 s for both solvers.

### Targets that were missed

| Target | Result |
|---|---|
| 1M frame 0.6 ms faster | 0.53 ms. It was 0.60 to 0.65 right after the copies got a stream of their own; exposure, legend and the outline of the world took the rest. |
| 100M frame with both multipliers at x2 ≤ 8.1 ms | 9.04 ms. `master` measured 9.25 ms this time and 8.6 when the target was set. The gain is 0.19 ms instead of the 0.5 hoped for; the prototype of the copy stream showed 0.37 when it was measured again. |
| N-body frame not slower | +2.2 ms. Until now GGUI drew circles; now it takes over a picture of 33 MB. Blurring the colour sums together saved 0.4 ms (4 pairs). |
| Polytropic gas at 1M ≤ 0.5 ms more | +0.56 ms. `master`'s default γ of 1 made it an isothermal gas. |
| First frame of an erase click at 100M ≤ 6 ms over the median | +7.6 ms: it deposits all particles again. Painting: +4.2. |

Not a target, but slower: with the laptop's settings and the torch kernels a whole frame at 1M takes 0.32 ms more on the 5090 (3.84 → 4.18 ms, differences of 0.02 to 0.59), while the step is as fast. How that looks on the Arc is not known.

### Checked on the 8192² mesh

- **Gas**, 1M, start scene: the median radius after 1.5 s is 52 % (isothermal) and 87 % (polytropic) larger than without. Physics x1 and x4 agree within 2 % over 3 s; 98.6 to 100 % of the particles are left. At 100M all are left after 60 steps.
- **Lennard-Jones:** a crystal of 400 particles keeps its order for 2 s (ψ6 0.973 to 0.976), the same without painting, after a stamp, during a stroke held for 2 s and during a drag of 1,000 units. The crowding stays at 1.
- **Painted disks** keep their median radius over 6 s: a click within 0.1 % (gravity, springs) and 0.5 % (N-body), a stroke held for 1 s within 0.5 % and 2.0 %.
- **Start scene:** after 600 steps all particles are left at 1M, 16M, 100M and with N-body.
- **Contrast** of the 99th percentile of the picture against black, at the start, after 180 and after 600 steps (target ≥ 4.5:1, at most 1 % clipped): 10.9 / 10.3 / 9.5 at 1M, 15.2 / 14.9 / 13.9 at 16M, 16.8 / 16.4 / 17.5 at 100M, 9.2 / 9.2 / 9.3 with N-body. Clipped: at most 0.23 % without the panel.
- **The action test:** its scenes found one crash, in the spread colours at some zooms, which is fixed. Six longer random walks after that, 26,000 actions with both solvers and also with the laptop's settings, found none.

### Improved after the first review

The tables above are from before it. Against `master` (5 alternating pairs, frames 70 to 170, N-body 70 to 270, otherwise as above):

| `App.frame` | `master` | Branch | Difference | Target |
|---|---|---|---|---|
| 1M | 9.97 ms | 9.04 ms | −0.93 [−0.97, −0.83] | 0.6 ms faster: met |
| 16M | 10.71 ms | 9.62 ms | −1.09 [−1.24, −0.92] | not slower: met |
| 100M | 17.02 ms | 15.42 ms | −1.56 [−1.81, −1.50] | not slower: met |
| the same, p99 | 27.3 ms | 23.6 ms | −3.8 [−4.3, −3.4] | lower: met |
| 100k / 500k | 9.87 / 9.95 ms | 9.02 / 9.06 ms | −0.85 / −0.93 | not slower: met |
| 100M, physics and render x2 | 9.32 ms | 9.04 ms | −0.24 [−0.42, −0.20]; mean +0.11 | ≤ 8.1 ms: **missed** |
| N-body, 8k | 3.86 ms | 4.19 ms | +0.38 [+0.18, +0.57] | not slower: **missed** |
| N-body, 25k | 4.75 ms | 5.14 ms | +0.38 [+0.35, +0.42] | not slower: **missed** |
| Own defaults, frames 600 to 700: 1M / 16M / 100M | 9.89 / 11.10 / 20.44 ms | 8.99 / 9.58 / 16.47 ms | −0.88 / −1.47 / −4.02 | |
| Step alone: 1M / 16M / 100M | 6.31 / 7.02 / 13.32 ms | 6.32 / 7.02 / 12.96 ms | +0.01 / −0.01 / −0.36 (means +0.06 / +0.09 / +0.01) | not slower: met |

Sorting every 12 steps puts more frames into a sort: at 100M the slowest tenth begins at 19.6 ms (`master`: 17.7), while the median, the mean and the slowest frames got faster. With both multipliers at x2 the mean is not. N-body is 0.38 ms slower than `master`, not 2.2 as before.

What each change gave. Pairs of runs that alternate, before and after; 3840×2160, whole `App.frame` in ms.

| What | Before | After |
|---|---|---|
| A sort every 12 steps instead of 50, 100M with isothermal gas, steps 300 to 400 | 25.1 | 21.3 |
| The same without gas; and at 1M and 16M | 17.4 / – / 10.4 | 17.3 / same / 10.5 |
| First frame of the start scene at 100M | 198 to 210 | 42 to 52 |
| First frame of an erase click at 100M, over the median | +5.4 | +3.3 |
| Every frame while the erase brush is held, 100M | 19.4 | 15.8 |
| A step at 1M during a stroke of 2M particles | 9.2 | 7.1 |
| N-body, 8,000 / 25,000 particles: no wait for the escapes | 5.96 / 6.99 | 5.61 / 5.86 |
| Then the picture as numbers, with the ring in it: N-body, 8,000 / 25,000 | 5.73 / 5.87 | 4.18 / 5.11 |
| The same at 1M / 16M / 100M | 9.47 / 10.41 / 16.17 | 8.63 / 9.49 / 15.30 |
| Dots up to 1.6M particles and the other changes of the picture below, 1M / 16M / 100M | 8.57 / 9.59 / 14.95 | 9.00 / 9.58 / 14.87 |

- **Gas** mixes the particles much faster than gravity alone, and the pass over particles that are out of order is what gets slow. The interval of 50 was chosen before there was gas. The torch kernels keep 50, since each of their sorts is waited for and nothing was measured on the Arc.
- **The first frame** was slow for its orbit speeds (every tile of an unsorted scene misses the cache) and a sort that the CPU waited for. Start scenes are now made in the order of their tiles, and `orbit_kernel` gathers and turns in one pass.
- **Erasing** takes the erased particles' share out of the density (`park_disk_kernel`) and then sets the nodes that only they can have touched to exactly 0 (`tidy_disk_kernel`), so that no rounding is left where nothing is.
- **N-body** no longer waits for the number of its escapes in every step.
- **The picture as numbers** (`display.INDEXED_IMAGE`): every kind of picture is a table of colours and a number for each pixel. GGUI copies an image twice on the CPU, 33 MB each at 4K. Two 16-bit numbers per texel and the table in the last rows of the same image are 17 MB; a fragment shader of our own looks the colours up (`render/ggui_window.py`, which has the GLSL and puts the SPIR-V together). It is only used with exactly the shader of Taichi 1.7.4 in place, at render x1, and for at most 64,512 colours: the directions have more and stay RGBA. Both ways give the same pixels (`test_indexed_image.py`).
- **The brush ring** was painted into the host image just before GGUI got it, since the upload of GGUI's lines waited for the GPU in every frame. Now the shader draws it (§16).
- **The picture:** a million particles are drawn as dots, which costs 0.43 ms and makes the scene twice as bright instead of a dark grain. At 100M the middle of the ramp is darker. Render x4 and the view from far away show thin areas instead of one flat red, Silver has hues for the speed, the Lennard-Jones potential is no longer white, and its atoms are larger. The numbers of the legend are densities also where dots are drawn; with the largest dots they were 33 times too high at zoom 1, and more zoomed out. Contrast of the 99th percentile, after 30, 180 and 700 frames: 13.4 / 14.7 / 11.6 at 1M, 16.6 / 13.7 / 16.4 at 100M, 9.2 / 10.2 / 8.6 with N-body; at most 0.34 % clipped.
- **N-body starts with other forces** (`nbody_sliders`), or its galaxies would stand still.

### What was tried and rejected

| Idea | Why |
|---|---|
| `torch.histc` for the exposure | 0.72 ms (`scatter_add_` as well). Sorting every 4th cell each way takes 0.15 ms, and is needed every 4th frame only. |
| Exposure from the raw counts | Zoomed in, a single count stands for zoom² particles per unit of area, so the scale would be so high that the blurred picture is nearly black. It is measured on the very numbers that are coloured. |
| Exposure that follows with a time constant of 0.35 s | It follows every density peak of a collapse and pulses: up to 9 % swing in the mean brightness. 1.2 s, shorter the further it is off, swings by 2.4 % in the same test. |
| A Taichi kernel for the blur of the dots | 0.1 ms slower than two passes of torch's `conv1d`, which take 0.31 / 0.38 / 0.48 / 0.74 ms at 4K for a σ of 1 / 3 / 6 / 11.5 cells. |
| Sums for the colour modes inside the fused pass | Every kind of sums would be another variant of the largest kernel (100 to 190 ms of start-up each), and the default view must not pay for them. A pass of its own costs 0.5 ms at 1M and 1.6 ms at 100M (speed) and nothing while the density is shown. |
| Gas pressure as an absolute number | At its default of 1 it changed nothing; the 1M scene needed about 160,000, and every other count something else. A sound speed relative to the speeds of the scene does something everywhere. |
| Gas density by block sums and a blur | Up to 14 % error in the acceleration. A blur that writes only every 2nd or 4th cell: at most 3 %, for the same time. |
| Index ranges for the particles of a stroke | The next sort, or a particle that leaves the mesh with the torch kernels, moves them, so they would point at other particles. A tensor of slots that every reordering corrects does not. |
| A sort that waits for its event | In the overlapped loop the CPU is a step ahead of the GPU, so the event is hardly ever done one step later. Polling it and going on with the old order meanwhile costs almost nothing. |
| `rfft2` of the whole grid for a field kernel | 20 ms and 3.2 GB for the moment, against 13 ms and 0.9 GB from the symmetric half. |
| Memory for undo reserved at the start | The first two erase clicks at 100M are followed by one frame of ~33 ms each, when the next sort asks the driver for the memory that the copy took. One copy reserved changed nothing; all that is needed would raise what the program holds from 9.0 to 12.8 GB from the start. |
| Random disks as the Lennard-Jones brush | A stamp of 70,000 particles divided the force of the whole scene by hundreds. |

### What is left

- **The slowest steps at 100M** are the first halves of sorts (keys and order, ~5 ms), which cannot be split further this way.
- **Gas at 16M and more** is weaker than asked. A real fix are shorter time steps.
- **Long strokes** set the speeds of their last 2M particles again in every step: up to 0.8 ms at 1M (`orbits.STROKE_LIMIT`).
- **One frame of about 18 ms** once per session, near frame 68, in `master` as well. The measurements begin after it. (§16 says in which call it happens; why is not known.)
- **Speed colours at 1M** cost 1.02 ms [+0.89, +1.12] over density in the final check, not 0.47 as in the table above (target 0.7: **missed**), probably since a million particles are drawn as dots.
- **Zooming into a scene drawn as dots** made it darker: an even patch at 1M fell to 29 % of its brightness between zoom 1 and 2 (target: within 10 %). Mended since, §16. Single particles nearly disappear at render x2 and x4 in dense scenes (contrast 1.2 and 1.1 at 16M).
- **Directions** have more colours than the window's table and are still handed over as 33 MB.
- **Not tested:** the Intel Arc (only its settings and the torch kernels, on the 5090) and a visible window.

## 16. An interface of our own (2026-12-28)

Branch `feat/own-ui`, compared with `master` 33467cc (§14). The program has its own user interface, which its window's shader draws, instead of the ImGui panel; and the mesh solver is faster at every number of particles, as long as its mesh is not made coarser. Where a frame takes less than 5 ms it is a little slower.

### Results

RTX 5090, 8192² mesh, 3840×2160, `App.frame` offscreen with the `show()` stand-in, gravity, start rectangle, friction 0.1, 100 frames after 60 steps (N-body: 200 after 70), all cards of the branch and the panel of `master` open. 7 alternating pairs, 9 with N-body and the laptop's settings; medians, and the median of the paired differences with the range of all pairs.

| | `master` | Branch | Difference | Target |
|---|---|---|---|---|
| 1M | 9.03 ms | 8.85 ms | −0.25 [−0.44, +0.22] | ≤ 8.75: **missed** by 0.1 |
| 16M | 9.67 ms | 9.11 ms | −0.56 [−0.66, −0.43] | ≤ 9.2: met |
| 100M | 15.19 ms | 12.69 ms | −2.45 [−2.60, −2.40] | ≤ 13.7: met |
| 100M, frames 100 to 800 | 16.95 ms | 15.96 ms | −0.97 [−1.08, −0.87] | |
| the same, p99 | 22.97 ms | 22.46 ms | −0.54 [−0.75, −0.29] | ≤ 19: **missed** |
| the same, what a sort adds to its slowest frame | 5.33 ms | 5.66 ms | +0.39 [−0.07, +0.50] | not more, if possible ≤ 2.5: **missed** |
| 100M, physics and render x2 | 8.86 ms | 7.99 ms | −0.84 [−0.93, −0.80] | ≤ 8.2: met |
| 1M, physics and render x2 | 4.19 ms | 4.14 ms | −0.07 [−0.10, +0.04] | not slower: met |
| 1M, zoom 2 / zoom 4 | 9.05 / 9.03 ms | 8.83 / 8.93 ms | −0.18 / −0.11 | not slower: met |
| 1M, panels hidden | 9.04 ms | 8.77 ms | −0.27 [−0.42, −0.14] | |
| N-body, 8,000 | 4.26 ms | 4.63 ms | +0.36 [+0.06, +0.64] | ≤ +0.25: **missed** |
| N-body, 25,000 | 5.19 ms | 5.30 ms | +0.14 [+0.07, +0.23] | ≤ +0.15: met |
| N-body, 8,000 / 25,000, panels hidden | 4.48 / 5.15 ms | 4.55 / 5.27 ms | +0.08 / +0.14 | ≤ +0.15: met |
| Laptop's settings and torch kernels, 1M, 2880×1800 | 3.58 ms | 3.87 ms | +0.27 [+0.04, +0.33] | ≤ +0.3: met. The mean: +0.37 |

The other multipliers, in the same way:

| Physics | Render | 1M, `master` | Branch | Difference | 100M, `master` | Branch | Difference |
|---|---|---|---|---|---|---|---|
| x1 | x2 | 8.55 ms | 8.15 ms | −0.39 [−0.53, −0.37] | 14.97 ms | 12.98 ms | −2.04 [−2.23, −1.81] |
| x2 | x1 | 4.63 ms | 4.92 ms | **+0.29** [+0.12, +0.37] | 9.60 ms | 8.13 ms | −1.54 [−1.73, −1.37] |
| x4 | x1 | 3.94 ms | 4.46 ms | **+0.52** [+0.25, +0.80] | 6.48 ms | 6.55 ms | +0.12 [−0.01, +0.19] |

With 1M particles and a coarser mesh the frame waits for the CPU and for the hand-over of the 4K picture, as with N-body, and there the interface costs what it saves elsewhere. With the panels hidden on both sides, physics x4 still takes 0.25 ms more [+0.06, +0.40].

A sort adds more to its slowest frame than before because the others got faster; its frames together take 0.4 ms less.

Against the branch itself:

| | Difference | Target |
|---|---|---|
| Speed colours over density, 1M | +0.82 [+0.56, +0.92] | ≤ +0.7: **missed** (`master`: +1.02) |
| Glass over flat cards, 1M | +0.05 [−0.10, +0.10] | |
| Blended by torch instead of the shader, 1M / N-body, 8,000 | +1.09 / +1.35 | ≤ +1.3 |
| The friction is dragged, 1M / N-body, 8,000 | +0.48 / +1.10 | ≤ +0.6: met / **missed** |
| The exposure is dragged, which changes the picture, its glass and the legend, too | +0.90 [+0.77, +0.99] / +1.29 [+1.24, +1.53] | ≤ +0.6: **missed** |
| Menu, tooltip or help open, both | −0.09 to +0.11 | ≤ +0.6: met |

Peak memory is that of `master` (torch: 6.14 GB at 1M, 8.62 GB at 100M). The first frame of the scene comes 5.0 to 5.2 s after the start (4.8 s; target 5.1: met by the median, 5.05). The suite takes 45 to 54 s (2,109 tests at the end), the actions 144 to 170 s.

### Faster steps

- **The deposit patch moves with its particles.** 512 sorted particles add up their deposit in a patch of 48 x 48 cells in shared memory. It was placed before the step, so some steps after a sort many of them landed beside it and went through slow global atomics. Now the particle in the middle of the block says how far it moves. 100M: 15.6 → 13.3 ms in frames 60 to 160.
- **Two of the four partial sums of the column FFT stay in shared memory:** 3.8 → 3.3 ms for the kernel, 0.5 ms per frame.
- **The sort interval stays at 12.** With the moving patch a sort serves for longer, but at 100M the mean frame grew with every longer interval (16, 24, 36, 50), and at 16M it was the same.
- **Colour modes** blur the number of particles once instead of twice: −0.4 ms.

### Brightness and zoom

A dot kept its size on the screen while one zoomed in, but its light was spread over zoom² as many pixels. Light of an even patch at 1M, relative to zoom 1, with the exposure held:

| Zoom | 0.48 | 0.7 | 1.4 | 2 | 4 | 7 | 15 | 32 |
|---|---|---|---|---|---|---|---|---|
| before | | | 0.5 | 0.3 | 0.3 | 0.3 | 0.3 | 0.3 |
| now, 1M | 1.30 | 1.14 | 1.07 | 1.11 | 1.14 | 1.10 | 1.10 | 1.08 |
| now, 200,000 | 1.35 | 1.16 | 1.04 | 1.07 | 1.04 | 0.90 | 0.70 | 0.47 |
| now, 1.6M | 1.09 | 1.03 | 1.04 | 1.01 | 1.01 | 1.01 | 1.01 | 0.98 |

The automatic exposure follows what is on the screen, and so makes it darker: 0.80 at 1M and 0.27 with 200,000 at zoom 32. At render x2 and x4 scenes of a million and more still change by up to 22 % and 29 % in one notch of the wheel, where dots begin and end.

### The interface in the window's shader

The shader that looks up the colours of the picture draws them too, with the brush ring, at every render multiplier and for pictures in colours as well as in numbers.

- **Tiles** (`render/ui_tiles.py`): the interface is cut into tiles of 8 x 8 pixels, and each different one is kept once, in an atlas behind the picture in the same image. With all cards of the mock-up screen (now `tests/ui_sample.py`) that is 2.2 MB at 4K instead of 33. The atlas has room for what comes and goes, 1,200 tiles times the scale. When it is full after all it grows by a quarter, which is a new texture: the slowest frame after that took 11.8 ms at 1M (median 10.5) and 8.8 ms with N-body (4.9).
- **Layers:** menu, tooltip, messages and overlay have maps of their own, so that showing one changes nothing else. A layer is painted once, and the shader fades it with one number (`UiTiles.place`).
- **Glass** (`render/glass.py`): every fourth pixel both ways, averaged in linear light and blurred by 32 pixels, 1/256 of the picture. Made again in every 4th frame, in every 2nd while the view moves: every 4th showed as steps in a pan.
- **Without our shader** (another version of Taichi, or `display.UI_COMPOSITOR: "torch"`) `render/compose.py` blends the same with torch. The tests compare the two; they are at most one level apart.

What it costs, against a frame without any interface (4K, offscreen, median of the paired differences of alternating blocks of 30 frames, with their quartiles):

| | Cards | Glass | A slider is dragged |
|---|---|---|---|
| 1M (40 pairs; drag 20) | +0.13 [-0.10, +0.26] | +0.14 [+0.01, +0.39] | +0.25 [+0.15, +0.40] |
| 100M (16) | -0.08 [-0.50, +0.28] | +0.02 [-0.49, +0.76] | |
| N-body, 25,000 (20) | +0.08 [+0.01, +0.21] | | +0.09 [-0.05, +0.32] |
| N-body, 8,000 (50; drag 30) | +0.25 [+0.10, +0.40] | | +1.18 [+0.98, +1.28] |

Targets were 0.15 for the cards, 0.25 with glass and 0.6 for the drag. **Both were missed with 8,000 bodies**, where the CPU is what the frame waits for. The cards cost what the larger image costs GGUI: as many empty texels take as long. Of the drag, 0.4 ms are the painting of the slider and 0.35 its tiles.

### The cards in place of ImGui

What they cost over the panel is in the table of the results.

- **While nothing is done** the cards take turns: each is asked in one of 4 frames whether it shows something else now. To ask all of them in every frame took 0.15 ms, now it is 0.09. Within one run, open cards cost 0.06 ms more than hidden ones with 8,000 bodies, so most of the 0.36 are not explained by what the cards do.
- **A change of the layout** is painted within 2 ms per frame, what the click itself took included, and shows when all of it is ready: after 20 to 60 ms, and 60 to 300 after a change of the force (the longer times probably because the legend is read again only every 0.25 s). A card behind it stays as it was until then. The interface then takes 2 to 5 ms in a frame. The target was no frame more than 4 ms over the median. Menus, folds, messages and the overlay keep it at 1M (2.9 at most). With 8,000 bodies menus, messages and the overlay do (3.1 to 3.6), but a fold takes 4.1 to 5.1 and all panels at once 4.5 when they come and 6.0 when they go: **missed**. All panels come and go piece by piece, over 15 to 22 frames, see the end.
- **A change of the force** missed it with the mesh solver by far, see "After the second review". With N-body the first change to Coulomb, which gives out charges, is 9 ms over, the others 4 to 7.
- **Menu, messages and overlay** are at their full strength 127 to 143 ms after the click at 1M (target 150), of which 120 are the fade.

### The first seconds

The window says what it is waiting for: one frame with a card, 2.4 s after the start, then `engine.warm_up`. The first frame of the scene follows after 5.1 s (5.0 to 5.1 without the card), and about 20 s later (an estimate) where no kernels have been compiled yet. **The window does not react in between.** Taichi compiles on the thread that calls it, a second one is not safe, and Windows may put "not responding" into the title if it is clicked meanwhile.

### Small states

Looked at as pictures of the running app, at 3840×2160, 2880×1800 and 1920×1080 (not every state at every size): both solvers, all forces but the springs, paused, full, 100M, the potential, the frames before the first legend, a resolution that is being prepared, no undo, and an empty world. What was wrong:

- "1 FPS, 677 ms" was the first number to read, because the first frames are slow. They do not count any more.
- Without a legend its card was shorter, so the bar of the tool jumped with the first stroke in an empty world. The card keeps its size now, grey and without numbers.
- An empty world was a black window. It says what to do now, and the mouse goes through the words.
- With undo turned off, its button said that there was nothing to undo. Now it says who turned it off.
- A number whose background lit up in the same frame faded over it, and the old and the new one could be read on top of each other for 80 ms. It changes at once then.
- "Dense scene: force divided by 10" stayed after a paused scene had been cleared.
- The tips of force arrows lay over the edges of the cards, because the window draws lines over everything. The room they leave is now as wide as the longest arrow.

Painted disks that turn fade out over the outer 15 % of their radius. `test_strokes.py` holds unchanged: a disk keeps its median radius within 3 %.

What a review of the code found afterwards, each with a test through the real cards, the router and the scene (`test_screens.py`, `test_pictures.py`):

- A press in the scene did not reach an open number field, which kept all keys while the click painted. A slider or button that had the keyboard kept it: Space undid the last stroke instead of pausing.
- A message under the brush stopped the stroke. Now it is in the way of a press only.
- A message that ran out while the help was open was never seen. It is shown afterwards.
- Esc closed the card of settings of a tool that has none, which nobody saw.
- With a `UI_SCALE` that the window has no room for, Ctrl+- did nothing for up to three presses.
- In the potential view one of the colours was marked, and a click on it did nothing.

### Pictures that become particles

Choosing a file, reading it and making the points are jobs of one thread (`ui/image_loader.py`); before, the program stood still meanwhile. The points go to the device through one pinned buffer, at most a million per frame (8 MB, copied in under a millisecond). A picture is one level of the undo history, recorded when its first piece arrives. Undo or Esc before that only takes it back. An edit while it arrives adds the rest first, because otherwise the history would hold half a picture. If its points are ready while a tool is at work, they wait until the button is up: undoing the picture took the rest of the stroke with it.

Brightness is the mean of red, green and blue over black, so transparent parts are empty. Grey pictures of 16 bits go from 0 to 65,535. Whole numbers of 32 bits and floating-point numbers (TIFF) have no fixed white: there the smallest is black and the largest is white.

Python lets only one thread run at a time, so what counts is for how long one call of the thread keeps the others out. Freeing or copying 24 MB at once is a millisecond. The picture is therefore turned into brightness and resampled 64 to 100 rows at a time, and Pillow's memory goes back in blocks of 16 MB.

A picture of 24 megapixels, 1M particles, 4K, density 1 and 2, JPEG and PNG, 16 rounds, offscreen. The target was that no frame takes 3 ms more than the median:

| | Time | Frames over 3 ms | The worst |
|---|---|---|---|
| nothing going on | | 1 of 9,600 | +3.3 |
| reading | 0.9 s (JPEG), 1.8 s (PNG) | 3 of 2,426: **just missed** | +3.8 |
| making the points | 0.2 s | 7 of 364: **missed** | +4.2 |
| arriving | 3 or 4 frames | 1 of 56: **just missed** | +3.3 |

A shorter `sys.setswitchinterval` (0.3 instead of 5 ms) made points better (1 of 648 against 7 of 759) and reading worse (12 of 2,952 against 7 of 3,250), so it stays as it is. The dialog of Windows itself has not been seen by a test, which must not open windows: only its structure and its errors are tested.

### Another size of the interface

All cards at 4K take 60 to 100 ms to make, paint and cut into tiles. They are made beside those on the screen, about 3 ms in a frame, and take their place 43 to 70 frames later. Of the 160 frames after each of 16 changes, 0 to 7 take 3 ms more than the median. In most changes the worst is the first or second one, +2 to +10 ms, in which the cards are made (once a later one, +14). It was +15 to +28 before a text was measured without painting it as well. Handing over half as many pixels per frame took twice as long and was hardly smoother.

While the pointer crosses the cards, the colours that light up and go out over 0.08 s take 0.4 to 1.3 ms per frame of the CPU, while the GPU steps: the median of a frame is the same with and without them (8.9 to 9.3 ms at 1M, 4K), and so are the slow ones (2 against 0 of 3,000 over 3 ms).

Python looks through all objects for garbage now and then, and those of torch and Taichi make that 80 ms. It came once in 16 changes. `App.run` therefore declares what is there at the start permanent (`gc.freeze`), and it did not come again.

### Ways to get the interface into the picture

The window gets one image of 32-bit texels, two 16-bit colour numbers in each, and an interface cannot be blended into numbers. Measured before anything was built, over the ImGui panel (median of paired differences, blocks of 24 frames):

| | Tiles in the shader | with glass | Colours and a blend by torch | with glass |
|---|---|---|---|---|
| 1M | +0.06 | +0.08 | +0.93 | +1.04 |
| 100M | +0.17 | +0.27 | | +1.12 |
| N-body, 8,000 | +0.20 | +0.39 | | +1.77 |

| Rejected | Why |
|---|---|
| Blending with torch, as the usual way | About 1 ms per frame, since the picture has to be 33 MB of colours again. It is the way without our shader. |
| Merging menus and the help into the cards on the CPU | 5.8 ms for a menu, 23 ms for the help, and again for every step of a fade. They are layers of the shader. |
| An atlas that has just the room for the cards | It would grow when the first menu opens, which is a new texture in the very frame in which the user has clicked. |
| All four sums of the column FFT in shared memory | 80 KB per block: the kernel crashes. |
| A longer sort interval | See above. |
| More gain instead of larger dots for zooming in | The middle of a dot is at the end of the curve already. |
| Painting a card in the frame of its click | 17 to 23 ms for the settings, 32 for the help. In pieces, no frame takes 4 ms more than the median at 1M. |

### After the second review

What a second review of speed and interface found, and what became of it. Differences are those of alternating pairs of runs.

| | Before | Now |
|---|---|---|
| The slow frame near frame 80 (12 pairs, 1M) | 11 of 12 runs, 11 to 14 ms | 0 of 12 |
| Colour mode "Direction" at 4K: time over the usual frame after the switch (5 pairs) | 501 to 984 ms, frames over 100 ms | 38 to 166 ms, none over 100 ms |
| the same, a frame at 1M / 100M / N-body, 8,000 | 13.6 / 23.3 / 9.4 ms | 12.1 / 21.9 / 6.0 ms |
| Another force, undo and redo of it, 1M: the worst frame over the usual one (3 pairs) | +6 to +13 ms | mostly +3 to +7, the first of a session +8 to +10 |
| The softening is dragged, 1M: a frame over the usual one | +4.5 to +4.8 ms | +2.2 to +2.6 ms |
| The first stroke of the brush, N-body, 8,000 (4 pairs) | +10.7 to +12.8 ms | +0.7 to +1.4 ms |
| the same with the mesh, 1M | +4.8 to +6.4 ms | +3.0 to +3.7, once +9.0 |

- **The slow frame** is a stall in the driver after 210 to 250 submissions to the graphics queue, whatever is in them. The start card now makes 256 tiny ones, about 40 ms.
- **"Direction"** had 524,288 colours, so its picture went over as colours, more than 32 MiB at 4K. It has 36 hues in 7 steps now and an ordered dither, which keeps the colours exact on average.
- **Another force** is built in seven stages, one per frame, while the old one goes on.
- **The view of the start** shows both galaxies between the cards. That costs no time: 9.12 against 9.43 ms at 1M (5 pairs), 14.25 against 14.47 at 100M (3), 5.16 against 5.14 with 8,000 bodies (8), medians of the runs, zoom 0.91 against 1.
- **Far zoomed in** particles were squares with cut edges, because their disc was wider than the largest patch that is drawn for one. They are round at every zoom now.
- **What does nothing is grey**, with the reason in its help: exposure and contrast in the potential view, density and spray rate for the Lennard-Jones crystal, palettes for fixed colours. For directions and charges that is not quite the whole truth: a palette makes their sparse places brighter or darker by 1 to 11 levels of 255 on average, against 46 to 83 with the density.
- **Start-up** takes 0.08 s longer at 1M than before these changes (5 pairs) and 0.15 s with N-body. On the same day the first frame of the scene came after about 5.5 s, and after 5.0 s with `master`: the target of 5.1 s was **missed**.

Against `master` once more, 9 pairs, zoom 1 on both sides, on a day when the machine was slower for both:

| | `master` | Branch | Difference | Slowest of the 100 frames |
|---|---|---|---|---|
| 1M | 9.71 ms | 9.14 ms | −0.48 [−1.72, −0.25] | 18.7 → 12.3 ms |
| 100M | 17.79 ms | 15.06 ms | −2.73 [−3.14, −2.48] | 24.8 → 22.3 ms |
| N-body, 8,000 | 5.57 ms | 5.86 ms | +0.34 [−0.43, +1.39]: **missed** | 14.3 → 9.9 ms |

### What is left

- **N-body with 8,000 particles** takes 0.36 ms more than with the ImGui panel and 1.1 ms more while a slider is dragged. There the CPU is what a frame waits for. Most of the 0.36 are not explained by what the cards do.
- **1M with physics x4** takes 0.5 ms more than before, with x2 0.3 ms, see the table above.
- **Hiding all panels at 4K** wipes them away from the top in bands, 300,000 pixels per frame, and for these 0.15 s force arrows lie over what is left. A way to empty tiles without looking at their pixels would do it in one frame.
- **A slider that changes the picture** (exposure) costs 0.9 ms a frame at 1M while it is dragged.
- **The first change of the force** in a session still makes one frame 8 to 10 ms longer at 1M, because torch asks the driver for about 1 GB more. Reserving that at the start would cost everybody the memory.
- **A window of 5120×2880** with all cards needs an image of more than 32 MiB, and then single frames take about 130 ms. Without the help in the atlas, and with less room to grow, it is 31.8 MiB, but opening the help would pass the limit again. The way out is an image for the interface of its own.
- **Single particles** are faint at render x2 and x4 in dense scenes (contrast 2.4 and 1.4 at 1M and zoom 0.48).
- **The rail of tools** has room for two more. A third lies over the card of the tool's settings at 1100×620, and at 3840×2160 with `UI_SCALE` 2. Tools that push particles should be the choices of one tool, as the ways to paint are, or the rail needs a second column.
- **The help** lists the keys of the potential and the force arrows with the exact solver, too, which has neither.
- **The quit question** is not asked when the window is closed with X or Alt+F4.
- **The settings scroll** at 1280×720 even with three sections folded, and at 1920×1080 when all are open.
- **Not tested:** the Intel Arc, a visible window, the file dialog of Windows, and input by hand.

---
