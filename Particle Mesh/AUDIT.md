# Particle Mesh — Code Audit

Audit date: 2026-10-15. Scope: every module (`main.py`, `engine.py`, `pm_solver.py`, `nbody_solver.py`, `potentials.py`, `mesh_renderer.py`, `circle_renderer.py`, `gui.py`, `camera.py`, `image_loader.py`, `colors.py`, `config.json`). I also benchmarked XPU options on the laptop (Intel Core Ultra X7 358H, **Arc B390 iGPU**, 16.7 GB shared, torch 2.13.0+xpu, Taichi 1.7.4).

> **Which version this audits.** The line references in §1–§4 point to the June 2026 copy of the code, which was backed up to Google Drive from the CUDA machine. The version committed in this repo is the August 2026 copy. That copy changes `main.py`, `engine.py`, `pm_solver.py`, `nbody_solver.py`, `mesh_renderer.py` and `config.json` (XPU/Vulkan backend selection, absolute config paths, a smaller config), so line numbers in those files will be off. The findings still apply unless noted. §5.2 reviews the August changes specifically.

> **Package layout.** Since the October 2026 refactor the modules live in the `particle_mesh/` package (`engine.py` → `particle_mesh/physics/engine.py`, `mesh_renderer.py` → `particle_mesh/render/mesh_renderer.py`, `gui.py` → `particle_mesh/ui/panel.py`, `kernels_torch.py` → `particle_mesh/kernels/torch_impl.py`, and so on; AGENTS.md has the full table). File and line references in §1–§5 use the old flat names.

Severity: **High** = wrong results, crash, or a feature that silently does nothing. **Medium** = wrong in some settings, or a large waste of performance. **Low** = minor, cosmetic, or code quality.

"Verified" means I reproduced the behaviour or confirmed it in library source. Everything else comes from reading the code.

---

## 1. Top findings

| # | Sev | Finding | Where | Status |
|---|-----|---------|-------|--------|
| 1 | High | The FFT minimap is never displayed, but it is still computed every frame (on by default). **Verified.** | `main.py:365-394`, `mesh_renderer.py:175,185` | Done (PR #1) |
| 2 | High | Coulomb in PM mode ignores the particle's own charge, so + and − particles accelerate identically. | `pm_solver.py:47-51` | Done (PR #1) |
| 3 | High | Friction factor `(1 - friction*dt)` goes negative at high friction × time scale and blows up the velocities. | `pm_solver.py:50-51`, `engine.py:229-230` | Done (PR #1) |
| 4 | High | N-body view ignores zoom: the culling and normalisation use screen pixels as world units. | `main.py:270-278`, `circle_renderer.py:21-22,46-47` | Done (PR #1) |
| 5 | High | N-body mode has no particle cap after startup. One brush stroke spawns ~785k particles, which needs terabytes for the N×N matrices, so it OOMs or hangs. | `main.py:61-64,234-237`, `nbody_solver.py:24-39` | Done (PR #1) |
| 6 | High | Mouse-wheel zoom and brush resize are dead code: Taichi 1.7.4 GGUI emits no wheel events. **Verified in source.** | `main.py:166-172` | Done (PR #6): dead code and legend hints removed |
| 7 | Medium | The k=0 (mean) mode of the potential isn't zeroed. That adds a huge constant to φ, which wrecks float32 precision at large force range and washes out the potential view. | `potentials.py:39-47,79-88` | Done (PR #1) |
| 8 | Medium | Forces are periodic (FFT) but particles are deleted at the edges, not wrapped. Mass near one edge pulls particles at the opposite edge. The GUI calls this mode "UNIVERSE WRAPPED". | `engine.py:198-206`, `gui.py:113` | Done (PR #3) |
| 9 | Medium | Pressure is applied as acceleration `-P∇ρ^γ` rather than `-∇P/ρ`, so it explodes in dense regions. | `potentials.py:106-115` | Done (PR #5) |
| 10 | Medium | Potential, field and bandpass views are wrong whenever `RENDER_CELL_SIZE ≠ 1` (the local `config.json` uses 2). | `main.py:283-296,380-381` | Done (PR #1, #2) |
| 11 | Medium | Particle data is read 3–4 times per frame plus a GPU sync. At 100M particles that is about 6–7 GB of memory traffic per frame. | `engine.py:199-206`, `pm_solver.py`, `mesh_renderer.py:37-46` | Partial (PR #3): sync removed, cell sorting and a shared CIC stencil added; the single fused kernel is option B |
| 12 | Medium | About 1 GB of redundant precomputed grids, and the kernel is stored as full complex when only half is used. | `potentials.py:12-25`, `pm_solver.py:69-74` | Done (PR #3, #6) |
| 13 | High (XPU) | The August Arc port passes XPU tensors into Taichi Vulkan kernels. Taichi copies every argument to the CPU and back on every call. **Verified, measured.** | `pm_solver.py` (August copy) | Done (PR #3) |
| 14 | Medium (XPU) | The port's Vulkan Poisson fallback (12 red-black Gauss-Seidel sweeps) is far from converged, so its gravity is effectively ~12-cell range. | same | Done (PR #3, removed) |
| 15 | Low | Two diverged copies of the project, and neither is under working version control. | — | Done (repo `cgadre4/PPS`) |

---

## 2. Correctness bugs

### 2.1 FFT minimap never appears (High, verified)
`MeshRenderer.render()` / `render_grid()` call `canvas.set_image(display_pixels)` first. `main.py` then calls `overlay_fft()`, which writes into `display_pixels`. In Taichi 1.7.4, `Canvas.set_image` immediately copies the field into an RGBA8 staging buffer (`taichi/ui/canvas.py:48` → `staging_buffer.to_rgba8`). Anything written to the field afterwards is overwritten by the next frame's full repaint.

I reproduced this headlessly (`window.get_image_buffer_as_numpy()`). Written in `main.py`'s order, the overlay quarter stays at background value on every frame; written before `set_image`, it shows.

Since `show_fft` defaults to `True` (it isn't in `config.json`), every frame pays for an extra full-grid `rfft2`, `abs`, sigmoid bandpass, resize and `log1p` for nothing.

**Fix:** run the overlay before `set_image`. That means moving the PIP into `MeshRenderer` and drawing it between `render_color_kernel` and `set_image`. Also reuse the solver's `rho_k` (see 3.3) and refresh the thumbnail only every N frames.

Smaller issues in the same block:
- `interpolate(..., mode='bilinear')` without `antialias=True` aliases badly when shrinking 7680×3841 down to ~576×288. *Fixed in PR #7* (`antialias=True`, which XPU supports).
- The mirrored half is built with a horizontal flip only. For a real input, |F(−k)| = |F(k)| is a point reflection, so the left half should be flipped in both axes (after `fftshift`).

### 2.2 PM Coulomb ignores the sign of the charge (High)
`scatter_mass_kernel` deposits `mass[p]` (±1 in Coulomb mode), so φ is a charge potential. But `gather_and_integrate_kernel` applies `vel += F * dt` with no `* mass[p]`, so a negative charge is pushed the same way as a positive one. The N-body path gets this right: `nbody_solver.py:87-88` multiplies by `masses`.

**Fix:** pass `mass` into the gather kernel and scale `fx, fy` by `q_p` when the potential is Coulomb. A mass/charge-to-mass factor works for all potentials.

Related issues:
- `add_galaxy` (`engine.py:142`) and `load_particles_from_array` (`engine.py:177`) always set `masses = 1`, so particles spawned in Coulomb mode are all positive. Randomise ±1 when `potential_type == 'coulomb'`.

### 2.3 Friction can flip velocities and blow up (High)
`vel = (vel + a*dt) * (1 - friction*dt)`. The friction slider goes up to 5, and the time-scale slider up to 10² gives dt = 0.83, so the factor reaches −3.2. Velocities then flip sign and grow every step. The same formula appears in the N-body path.

**Fix:** `damp = exp(-friction*dt)`, computed once on the host and passed as a float.

### 2.4 N-body circles don't zoom (High)
`main.py:275-276` passes `camera.width, camera.height` (screen pixels). `CircleRenderer` uses them both as the world-space culling window (`circle_renderer.py:46-47`) and as the normalisation divisor (`:21-22`). Zooming therefore only shifts `cam_x/cam_y`. The view never scales, and culling is wrong at any zoom other than 1.

**Fix:** pass `camera.width / camera.zoom`, `camera.height / camera.zoom`.

### 2.5 N-body mode has no runtime particle cap (High)
The 10,000 cap only applies to `initial_particles` (`main.py:61-64`). The brush spawns `π·r²·density` particles per frame, which is 785k at the defaults. The N-body solver builds about ten dense N×N float32 tensors (`diff`, `dx`, `dy`, `r_sq`, `r`, `screening`, `factor`, …). That is already ~4 GB at N = 10k, and it grows with N².

**Fix:** enforce an N-body cap in `add_galaxy` / `load_particles_from_array`. Then tile the computation in blocks of rows (see 3.5) so memory is O(N·block).

### 2.6 Mouse wheel does nothing (High, verified in source)
`taichi/ui` contains no wheel/scroll handling in 1.7.4. GGUI events have no `delta` attribute (that belongs to the legacy `ti.GUI`), and `getattr(ti.ui, 'WHEEL', 'Wheel')` just returns the fallback string. Scroll-to-zoom and scroll-to-resize never fire. Only the Z+drag, arrow-key and slider fallbacks work. The hotkey legend in `gui.py:244-245` advertises scroll.

**Fix:** remove the branch and update the legend, or switch to a windowing layer that reports scroll (see §5, option B).

### 2.7 The potential's mean (k = 0) term isn't removed (Medium)
For gravity and Coulomb, `K_k[0,0] = ∓G/λ²` with λ = 1/force_range. After `irfft2`, φ gets a constant offset of `G·M_total/(λ²·H·W)`.

- With the shipped config (G = 1, 100M particles, 7680² grid, range 100), the offset is ≈1.7×10⁴. At the slider maximum (range 8192) it is ≈1.1×10⁸, where the float32 spacing is 8. `torch.gradient` then differences values that are quantised in steps of 8, which adds noise of up to ~4 units per cell to every force. That is significant for small clumps.
- The potential view plots `log10|φ|`, so the offset dominates the image and the view is close to uniform.
- `denom_safe[0,0] = 1e-8` only triggers when λ² < 1e-8. At range 8192, λ² ≈ 1.49e-8, so the guard doesn't fire.

**Fix:** set `K_k[0,0] = 0` (the standard zero-mean condition for periodic Poisson solves). For harmonic and LJ the k = 0 term is also a pure constant and can be zeroed too.

### 2.8 Periodic forces with non-periodic particles (Medium)
**Fixed** in the XPU port, which takes the truly periodic option. Positions wrap after each drift, CIC wraps its neighbour indices, N-body uses minimum-image displacements, and forces use periodic central differences. Particles are no longer deleted at the edges, which also removes the per-frame `.item()` sync. `reflective_walls` is unchanged.

*Status, 2026-10-16:* the isolated option is now the default `open` boundary. Particles that leave the mesh are deleted (one sync per step), and the field is a zero-padded square FFT of side 2·max(W, H) with the free-space kernel. `reflective_walls` uses the same isolated solve, so the opposite-wall pull is gone. `periodic` is still available. Measured cost: the step goes 5.7–6.0 → 12.9–14.0 ms at 1M on 2048², and 19.5–21.7 → 52.6–55.7 ms on 4096².

*Status, 2026-12-10:* `periodic` was removed at the user's request (nothing may wrap across an edge), so the isolated `open` boundary is the only one. The pressure smoothing, which still used an unpadded (wrapping) FFT, now smooths the padded spectrum too (§10).

The FFT treats the universe as a torus, but in `wrap_delete` mode particles that leave are deleted. Near an edge, a particle feels the periodic image of mass on the opposite side. The CIC scatter also clamps rather than wraps (`pm_solver.py:14-15,38-39`), which piles the outermost half-cell of mass onto the edge cells.

Pick one model:
- **Truly periodic:** wrap positions (`pos %= universe`) and wrap the CIC neighbour indices (`(i+1) % W`). There's no need to delete particles, which also removes the per-frame compaction and sync (3.2).
- **Isolated:** zero-pad the grid to 2W×2H for the FFT (Hockney–Eastwood). Each FFT is about 4× the size, but nothing wraps.

The current hybrid is neither. At minimum, rename the "UNIVERSE WRAPPED" button.

### 2.9 Pressure force has the wrong form (Medium)
**Fixed** (PR #5): `a = -∇P/ρ` on a Gaussian-smoothed number density per unit area, with a density floor. In Coulomb mode it uses a separate `|mass|` deposit and is gathered without the charge factor. Measured: a 100× denser clump of the same shape gets a 1.11× push (before, ~100×).

`compute_pressure_forces` returns `-P·∇(ρ^γ)` and adds it straight to the acceleration field. Physically, acceleration is `-∇P/ρ = -K·γ·ρ^(γ-2)·∇ρ`. For isothermal gas (γ = 1) that is `-K·∇ln ρ`. The current form scales with the local density, so dense clumps get enormous kicks while diffuse gas gets almost none.

The raw CIC density is also noisy (shot noise), and its gradient is noisier still.

**Fix:** divide by `max(ρ, ε)` and smooth the density first. A Gaussian filter in k-space is free here, because `rho_k` is already computed.

### 2.10 Advanced views break when `RENDER_CELL_SIZE ≠ 1` (Medium)
**Fixed** on branch `fix/render-cell-size-views`: `build_view_grid()` (then in `main.py`, now `particle_mesh/render/viewport.py`) scales by `RENDER_CELL_SIZE` and samples at render-cell centres. The minimap sizing part was fixed in PR #1.

`main.py:291-292` computes `world = screen_x / zoom + cam_x` with `screen_x` in render cells, not pixels. With `RENDER_CELL_SIZE = 2` (the setting in `C:\Python Dev\PPS\Particle Mesh\config.json`), the potential, bandpass and field views show the wrong quarter of the screen at 2× scale.

The minimap size (`main.py:380-381`) is also in pixels but is written into a render-cell-sized buffer.

**Fix:** `world_gx = (screen_x + 0.5) * RENDER_CELL_SIZE / zoom + cam_x` (same for y), and divide the minimap size by `RENDER_CELL_SIZE`.

### 2.11 PM and N-body don't match for the same slider values (Low/Medium)
**Fixed** (PR #5):
- Both solvers use `|a| = G·m/r`. The PM kernel is `-2πG/(k²+λ²)/cell_size²`.
- Harmonic uses 1/N mean-field scaling in both solvers.
- The softening slider is relabelled "Force Softening Length".
- Measured PM vs N-body: gravity and Coulomb within 0.7%, harmonic within 0.2%.
- Default G is retuned from 1.0 to 0.64, keeping the default PM scene's strength.
- *2026-10-16:* every PM kernel except periodic gravity/Coulomb is now built from the N-body force law (`potentials.attraction`), so screening matches as well. Two bugs fixed: PM harmonic springs turned repulsive beyond 2·range (the potential was screened instead of the force), and N-body Lennard-Jones had its sign flipped (core attracted, tail repelled). The N-body LJ `vel *= 0.99` per step (frame-rate dependent hidden damping) is removed. The force-range default is now "off" (no screening), i.e. the pure 2D law.

- **Gravity/Coulomb:** PM solves ∇²φ = Gρ, giving `|g| = G·M/(2π r)`. N-body uses `G·m·dx/r²`, giving `|g| = G·M/r`. The same G is therefore 2π stronger in N-body.
- **Harmonic:** N-body divides by N (`nbody_solver.py:57`); PM does not.
- **Units:** PM deposits mass per cell, not per unit area, so changing `PHYSICS_CELL_SIZE` silently rescales every force by `cell_size²`. Divide `density_grid` by `cell_size**2`.
- **Softening:** the GUI calls it "Plummer" (`gui.py:125`), but PM uses a Gaussian `exp(-k²s²/2)`. Only N-body is Plummer.

### 2.12 Spawned galaxies aren't in equilibrium (Low)
**Fixed** (PR #5):
- Spawn speeds are `sqrt(G·M(<r)·(κr)K₁(κr))`, which includes the force-range screening.
- The spawn-velocity slider is now a multiple of the orbit speed: range −2…2, default 1.
- Measured: a 200k-particle disk keeps its median radius within 7% over 1 s (+20% by 2 s, from the screening approximation). At rest it collapses to 39%.
- *PR #7:* replaced the analytic formula with the measured field, `v = sqrt(r·a_inward)`, from a real field solve (PM) or the N-body solver. Disks now hold their median radius within **0.5% over 2 s**, in both dense-core and uniform modes.

`orbital_speed = sqrt(|G|·100/(r+10))` (`engine.py:131`) is an arbitrary profile. For the 2D PM law, the circular speed is `v² = G·M(<r)/(2π)`. For the "dense core" distribution (r uniform), M(<r) = count·r/R, so `v = sqrt(G·count·r/(2π·R))` (divided by cell_size² once 2.11 is fixed). The current formula makes disks either fly apart or collapse depending on brush size and density. `spawn_vel` then multiplies whatever the result is.

### 2.13 Smaller issues
**Fixed** (PR #6):
- the image list is cached, with a "Rescan Images" button;
- view and bandpass slider ranges come from `config.json`;
- the unused `show_fft_panel` is gone;
- the Coulomb colour tensors are created once;
- `image_loader` reports when an image yields no particles.

Not changed: `time.sleep` throttling (the project now runs on Python 3.13, with high-resolution timers), and `dt` from the target frame time (kept deliberately for deterministic steps; documented in AGENTS.md).

- `gui.py:91-94, 235-237`: the view and bandpass sliders hard-code their ranges (−5…15, 0…5) and ignore the `config.json` ranges, which differ.
- `gui.py:202-205`: five `glob.glob` calls per frame, which is a filesystem query 120 times a second (much worse when run from a Google Drive virtual disk). Cache the list and add a "Rescan" button.
- `gui.py:15`: `show_fft_panel` is never used.
- `main.py:414-417`: `time.sleep` FPS throttling. On Python 3.10 on Windows (the `__pycache__` is cp310), sleep granularity is about 15.6 ms, which caps the frame rate near 64 FPS when the target is 120. Python 3.11+ uses high-resolution timers.
- `main.py:120`: `dt` comes from the *target* frame time, not the measured one, so the simulation runs in slow motion whenever FPS drops. That may be intentional (deterministic steps), but it isn't documented.
- `main.py:258-259`: two small host→device `torch.tensor` uploads per frame in Coulomb N-body rendering. Hoist them out of the loop.
- `image_loader.py`: if the image has very few bright pixels, `total_spawn == 0` returns `None` silently.

---

## 3. Performance and memory

### 3.1 Memory footprint at the shipped config (100M particles, 7680² grid)
**Fixed** (PR #3, #6):
- `kx_grid`/`ky_grid` are gone, and one `k_sq` in rfft2 layout is shared.
- The distance grid is built on demand only.
- Kernels are built directly in rfft2 layout: real float32 for gravity/Coulomb, `rfft2` for harmonic/LJ.
- `K_eff` (kernel × softening) is cached.

At 7680² that removes ~1.2 GB of persistent grids.

| Item | Size |
|------|------|
| `pos`, `vel` (float32, MAX_PARTICLES×2), `masses` (int8) | 1.7 GB |
| `PotentialsManager` `kx_grid`, `ky_grid`, `k_sq`, `r` | 0.94 GB (only `k_sq` and `r` are used after init, and `k_sq` duplicates the solver's) |
| `ParticleMeshSolver` `k_sq`, `density_grid` | 0.47 GB |
| `K_k` stored as full complex64 from `fft2` | 0.47 GB (only half the columns are ever used; gravity/Coulomb kernels are purely real) |
| Per-step temporaries: `rho_k`, `phi_k`, `gaussian`, `phi`, `fx`, `fy` | ~1.5 GB churn |

Savings:
- Drop `kx_grid`/`ky_grid`, share one `k_sq`, and build `r` only when building a harmonic or LJ kernel.
- Store `K_k` in `rfft2` layout, as real float32 for gravity/Coulomb: 0.12 GB instead of 0.47 GB, and real×complex multiplies.
- Precompute `K_eff = K_k · exp(-k²s²/2)` with `K_eff[0,0] = 0`. Rebuild it only when G, range or softening change. That removes one `exp` pass and one complex multiply per step.

### 3.2 Particle memory traffic dominates
Per frame at N = 100M:

| Pass | Traffic |
|------|---------|
| Boundary mask: reads `pos` and builds four 100 MB bool temporaries, then `.all().item()` | ~1.2 GB + a **GPU→CPU sync every frame** |
| Scatter: reads `pos`, `masses` | 0.9 GB |
| Gather + integrate: reads and writes `pos`, `vel` | 3.2 GB |
| Render scatter: reads `pos` | 0.8 GB |

That totals about 6 GB, roughly 6 ms of pure DRAM time even on a ~1 TB/s RTX 4090. The random-access atomics make it worse, so 120 FPS at 100M isn't reachable regardless of the solver.

Fixes:
- **Fuse integrate + boundary + next-step deposit + render splat** into the single gather kernel. After moving a particle, wrap or reflect it, `atomic_add` it into next step's `density_grid`, and if it's on screen, into `visual_density`. Particle traffic per frame drops to one read and one write (~3.3 GB).
- **Remove the per-frame `.item()`.** With periodic wrapping (2.8) nothing needs deleting. Otherwise, compact every N frames or on demand.
- **Sort particles by cell periodically.** The 7680² grid is 236 MB, far larger than any GPU cache, so CIC scatter and gather are cache-miss bound. Measured on the Arc B390 at 16M particles on a 4096² grid: sorting cut scatter from 103 ms to 39 ms and gather from 140 ms to 78 ms. One argsort plus permute costs 81 ms, so doing it every ~50 frames is nearly free. The same applies on CUDA.

### 3.3 Redundant FFTs
**Fixed** in the XPU port: the solver keeps `rho_k`, which the minimap and bandpass view reuse. The softened kernel `K_eff` is also cached instead of recomputing `exp` every step.

`main.py` recomputes `rfft2(density_grid)` for the bandpass render view and again for the FFT minimap, on top of the solver's own forward FFT. Keep `rho_k` on the solver (it's already computed in `solve`) and reuse it. The bandpass mask code is also duplicated verbatim (`main.py:311-320` and `366-375`); extract it into one function and cache the mask until the sliders change.

### 3.4 Force differencing
**Fixed** (PR #3): periodic central differences with `torch.roll` when the boundary is periodic.

`torch.gradient` allocates two new grids and uses one-sided differences at the edges, which doesn't match the periodic solve. Use either a periodic central difference with `torch.roll`, or a single fused kernel that writes `fx`/`fy` in place. Spectral differentiation (`i·k·φ_k`) is exact but needs two inverse FFTs, so only consider it if accuracy matters more than speed.

### 3.5 N-body solver
**Fixed** (PR #6): row-tiled pairwise computation with separate x/y arrays and in-place ops.

| Particles | Before | After |
|---|---|---|
| 10k | 3.35 GiB, 180 ms | 0.13 GiB, 146 ms |
| 20k | 13.4 GiB, 842 ms | 0.13 GiB, 630 ms |

Skipping the screening at maximum range was *not* done: `exp(-r/8192)` is still 0.6 at r = 4096, so skipping it would change the physics. The cap stays at 10k because the solver is speed-bound on the iGPU; it's configurable.

- **Memory:** about ten dense N×N tensors. Process the target particles in row blocks (e.g. 1024–4096 rows) against all sources, so memory is O(N·block) and N = 50k+ becomes feasible.
- **Cost:** `screening = exp(-r/range)` is always computed, even when the range is at its maximum. Skip it when `range ≥ universe size`.

### 3.6 Kernel rebuilds while dragging sliders
**Fixed** (PR #6): sliders call `engine.request_kernel_rebuild()`. The rebuild runs once the value has been still for 0.15 s.

Every frame that a G, range, spring or LJ slider moves rebuilds the kernel. For harmonic and LJ that means a full-grid `fft2` (472 MB of complex output) plus several 236 MB temporaries such as `r**2` and `(σ/r)^12`. Rebuild on slider release, or at most every ~100 ms.

---

## 4. Code quality and maintainability

- **Two diverged copies.** At audit time, the June Google Drive copy and the August laptop copy had drifted apart, and neither was under version control. *Resolved:* the August copy is now this repo. The Google Drive copy (`GDrive\Documents\Scripts\PPS\Particle Mesh`) is stale; don't put a `.git` folder there, because Google Drive syncing can corrupt it.
- **Relative `config.json` paths and import-time side effects.** `main.py`, `engine.py` and `mesh_renderer.py` each load the config with a relative path. `mesh_renderer.py` and `circle_renderer.py` allocate Taichi fields at import. One `config.py` with an absolute path (the August copy already does the path part) plus lazy field allocation would make the modules importable in tests.
  - *Status, PR #6:* `config.py` is now the only reader of `config.json`.
  - *Status, PR #7:* fields are now created by their owners after `ti.init()`, so modules import in any order (`tests/test_imports.py`).
  - *Status, package refactor:* `particle_mesh/settings.py` reads the config (typed `SETTINGS`), and `main.py` no longer initialises Taichi at import; `runtime/bootstrap.init_taichi()` is the single, idempotent initialisation point.
- **`main.py` does too much.** Input handling, view resampling, colouring and overlays all live in one 420-line loop. Move the PM view and overlay logic into `MeshRenderer` (which also fixes 2.1), and keep the key edge-trigger state in a dict.
  - *Status, PR #6:* the PM views, minimap, bandpass and arrows moved into `MeshRenderer.render_pm`, and `main.py` dropped ~110 lines.
  - *Status, PR #7:* the input edge-trigger flags are replaced by a `KeyEdges` helper.
  - *Status, package refactor:* `main.py` is a ~30-line entry point. The loop is `particle_mesh/app.App.frame`; input is `ui/input.InputController`, N-body colouring is `CircleRenderer.render_nbody`, and overlays are `render/overlays.BrushOverlay`.
- **No tests.** *Resolved (PR #4 onwards): `tests/`, run with `uv run pytest`, all headless.* Taichi's `ti.cpu` arch plus CPU tensors runs the real kernels with zero-copy, so headless physics checks are cheap:
  - Two-body force against the analytic 2D law, for PM and N-body: this catches the 2π mismatch.
  - Total momentum stays ~0 for a symmetric configuration.
  - Coulomb: an opposite-charge pair attracts and a like-charge pair repels in both solvers: this catches 2.2.
  - Damping never flips velocity sign: this catches 2.3.
- **Dependencies are undeclared here.** The parent `C:\Python Dev\PPS\pyproject.toml` lists `opencv-python`, `pygame` and `torchvision`, which this project doesn't import (they may be for `Ep1/`). `Pillow` and `tkinter` are used lazily.

---

## 5. Running efficiently on Intel XPU (Arc B390)

### 5.1 What's on this machine
- torch **2.13.0+xpu** in `C:\Python Dev\PPS\.venv`. `torch.xpu.is_available()` is True: B390, 96 EUs, 16.7 GB shared memory, 16 MB last-level cache. oneMKL SYCL DFT is installed, so `torch.fft` runs on the GPU.
- Taichi **1.7.4**, which has **no XPU backend**. On Intel it runs on **Vulkan** (verified working on the B390).
- `triton_xpu` 3.7.2 is installed, but **`torch.compile` fails**: "Failed to find C compiler". No MSVC or clang is installed.

### 5.2 Why the August port is slow (verified)
`taichi/lang/kernel_impl.py:777-785`: if a torch tensor's device is anything other than `cpu` (or `cuda` on the CUDA arch), Taichi copies it to a CPU tensor before the launch. The Vulkan runtime then uploads it, runs the kernel, downloads the result, and a callback copies it back to the XPU tensor. That happens **for every ndarray argument on every kernel call**. The August port keeps `pos`, `vel` and the grids on XPU and calls Taichi kernels on them several times per frame.

Measured: scatter on an XPU tensor with 1M particles on a 1440² grid takes **9.45 ms per call**. The same kernel on Taichi-owned Vulkan ndarrays does **4M particles in 2.44 ms**, about 15× faster per particle.

The port also has these problems:
- The Vulkan red-black Gauss-Seidel fallback runs 12 sweeps from φ = 0 each step. Information travels about one cell per sweep, so gravity is truncated to ~12 cells. It also uses Dirichlet (φ = 0) edges and ignores G, force range, softening and potential type.
- Its Taichi N-body kernel uses `dx/r³` (3D gravity), while the torch path uses `dx/r²` (2D).

### 5.3 Benchmarks on the B390 (ms per call)
| Stage | 1M / 2048² | 4M / 2048² | 16M / 4096² | 32M / 4096² |
|---|---|---|---|---|
| torch eager XPU: CIC deposit (`index_add_`) | 2.7 | 11.6 | 105 (39 sorted) | 207 |
| torch eager XPU: FFT solve + gradient | 5.6 | 5.5 | 22.6 | 23.0 |
| torch eager XPU: gather + integrate | 3.4 | 18.5 | 77–140 (78 sorted) | 149 |
| Taichi **Vulkan** scatter (Taichi-owned ndarrays) | — | 2.4 | 27.4 | — |
| Taichi **Vulkan** gather + integrate | — | 3.1 | 15.1 | — |
| Grid hand-off Vulkan ↔ XPU via host (density down, fx/fy up) | — | 18.0 | 94.6 | — |

The 2048² grid is 16 MB and fits the B390's 16 MB last-level cache; 4096² doesn't, which explains the jump in cost. Reading back a finished RGB frame from XPU costs **1.96 ms** at 2880×1800 and **0.55 ms** at 1440×900. `canvas.set_image()` accepts a NumPy `uint8` array, so presenting a torch-rendered frame through GGUI is cheap.

Takeaways:
- Taichi's generated particle kernels are **4–6× faster** than eager PyTorch. Eager PyTorch creates many N-sized temporaries and int64 index tensors.
- The XPU FFT (oneMKL) is fast.
- Moving grids between Taichi Vulkan and torch XPU goes through the CPU and costs more than everything else combined.

### 5.4 Options
**A. Now, no installs: pure torch on XPU, no Taichi compute.** Rewrite the four Taichi compute kernels (scatter, gather + integrate, render splat, colormap) as torch ops (`index_add_`, gather indexing, LUT lookup). Keep Taichi only for the GGUI window on Vulkan, and present with `canvas.set_image(img.cpu().numpy())`. Expected physics cost per frame: ~12 ms at 1M particles / 2048², ~36 ms at 4M. That is playable at 1–2M particles. Add periodic sorting (3.2) for larger grids.

**B. Recommended: torch XPU + Triton kernels.** Install **Visual Studio 2022 Build Tools (C++ workload)**. Triton's Windows XPU backend needs a host C compiler, and PyTorch's Intel GPU guide lists MSVC for `torch.compile` on Windows. Then:
- Write the hot particle passes as `@triton.jit` kernels that operate directly on XPU tensors, with zero copies:
  - one fused "gather → kick → drift → wrap → deposit next density → splat visible" kernel;
  - a colormap kernel.
  Alternatively, `torch.compile` the torch version from option A.
- Keep the FFT in `torch.fft` (oneMKL).
- Keep GGUI only as the window: one ~0.5–2 ms frame readback, and Taichi never sees an XPU tensor.

Native GPU kernels with atomics should be roughly as fast as the Taichi Vulkan numbers above. My estimate is ~12–15 ms per frame at 4M particles / 2048² (60+ FPS), but that is an extrapolation until the compiler is installed and it's measured.

**C. All-Vulkan Taichi.** Particles, rendering and the Poisson solve all live in Taichi Vulkan, so nothing crosses devices. That needs a hand-written Taichi FFT (power-of-two grid; roughly 22 radix-2 passes at 2048²) or a periodic multigrid solver, which can't do the arbitrary LJ/harmonic kernels. You'd own and maintain that FFT, so I'd only take this route if you want to drop PyTorch.

**Not recommended:**
- The current hybrid (XPU tensors into Taichi kernels).
- Intel Extension for PyTorch (IPEX). Upstream torch-xpu already provides everything used here.

### 5.5 Suggested config for the B390
`PHYSICS_GRID_W/H = 2048`, `PHYSICS_CELL_SIZE = 1`, `MAX_PARTICLES ≈ 4–8M`, `initial_particles ≈ 1–2M`, window 2880×1800 with `RENDER_CELL_SIZE = 1` (or 2 for speed once 2.10 is fixed), `show_fft = false` until 2.1 is fixed. Remove Taichi's `device_memory_fraction`; it only applies to CUDA.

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
| B5 | N-body Taichi kernel: potential kind, periodic and screened are `ti.template()` arguments (one branch-free kernel per combination, no `exp` when unscreened), one `rsqrt` instead of a `sqrt` and per-pair divisions, minimum image by multiplication. | `taichi_impl.nbody_accel_kernel` | 25k step: unscreened open 5.05 → 1.92 ms (2.6×), screened periodic 5.03 → 2.41 ms (2.1×) | Done |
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
| G5 | One particle pass: gather from phi without force grids, kick, drift, park escapes, deposit for the next solve, splat the view. Block-local deposit in shared memory on CUDA. | `taichi_impl.advance_local_kernel`, `advance_kernel` | the pass alone: 1.03 ms at 16M, 3.42 ms at 100M (before, as four passes: 2.4 and 12.0) | Done |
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
| H2 | Gas pressure is sampled from the smoothed density inside the particle pass, instead of being built as two force grids. | `taichi_impl._pressure_at`, `interface.Gas` | pressure adds 1.1 ms per step at 1M (was 5.0) and 2.2 ms at 100M | Done |
| H3 | Erasing parks particles in one Taichi pass instead of reading a count back and compacting the arrays in every frame. | `taichi_impl.park_disk_kernel` | 0.6 ms at 90M particles; whole frame at 100M 29.6 → 23.4 ms | Done |
| H4 | The separate deposit of frames that paint or erase sums in shared memory too. | `taichi_impl.deposit_local_kernel` | 16M 0.89 → 0.39 ms, 100M 4.43 → 1.12 ms | Done |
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
| Sorting more often in violent scenes | Estimated ~1 ms on average at 100M, for more frequent hitches. |
| Centring the deposit patch on its block's mean position | No reliable gain with a stale sort. |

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

**N-body gains nothing:** at 25k a frame takes 4.31-4.52 ms without the hold and 4.31-4.37 ms with it (three runs each). So the app, and `bench_frame.py`, only take it in PM mode.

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
