# Particle Mesh: what was measured, tried and rejected

§15 and §18 say how it works now, with the reasons; §17 to §23 are about iteration 5, §24 to §26 about iteration 6, §27 about iteration 7. Their numbers are in §21, §26 and §27. What came before is in [`docs/audit-iterations-1-4.md`](../docs/audit-iterations-1-4.md) (§6 to §14 and §16) and [`docs/audit-early.md`](../docs/audit-early.md) (§1 to §5, the first audit of October 2026). The numbers of the sections stay, so "AUDIT 2.3" or "AUDIT §13" in the code is one of those.

---

## 15. How it works, in detail

What AGENTS.md said until December 2026 and is too long for it: the design of the simulation and the picture with the reasons and measurements behind it. Where the two differ, AGENTS.md and the code are newer. Without another note, numbers are from the RTX 5090 with the 8192² mesh.

### Frame loop and simulation

A pending resolution change → input (`InputReader.read`, then `Router.process`, which runs the commands of keys and widgets) → camera and tool (`CanvasLayer.frame`) → `engine.step(dt, window)`, or `engine.refresh(dt, need_field)` while paused → the cards hand over what has changed on them (`AppUi.draw`), and the brush its ring → render (`MeshRenderer.render_particles`, or `render_empty` without particles), which passes them on with the picture → `window.show()`. `App.run()` adds the FPS throttle (`FrameLimiter` with `controls.fps_cap`, 0 = none); it keeps a schedule, because `time.sleep` wakes up 0.2-0.3 ms late and that would add up. `dt = (1/FPS_TARGET) * controls.time_scale` (the previous frame's slider value), whatever the cap: a higher frame rate than FPS_TARGET makes the simulation run faster in real time.

**Paused** (`ui/playback.Playback`; Space, which counts when it is let go and only if it was a tap, `ui/gestures.Tap`): no particle moves and `engine.sim_time` stands still, but everything else goes on. `engine.refresh` gives painted disks their speeds, builds a changed kernel one stage per frame and, if the potential or the arrows are shown, keeps the field, its strength and the gas up to date (`ParticleMeshSolver.prepare`, the part of a step before the particle pass). Without that the sliders would seem dead exactly when a user compares settings. The picture then comes from `kernels.splat_view`.

The buttons for the resolution only write a `ui.state.ResolutionRequest` into `Controls`. A mesh switch can block: an app that started at physics x2 or higher compiles the 8192 FFT kernel at its first switch to x1 (about 1 s from Taichi's disk cache, about 20 s the first time on a machine). So the frame of the click still shows the old mesh, with "Preparing..." where its size was, and the frame after it starts by doing the switch (`App._change_resolution`), panels open or not. What came of it, or why it did not work, is a notice.

The passes of a step and what differs between devices: AGENTS.md. The CPU does wait for the first sort on another mesh, for the compaction when a particle has left the mesh in N-body, when a brush stroke crosses the edge of the mesh, when a stroke or image no longer fits and parked particles have to make room, and for one-off work such as a kernel rebuild. `present` waits for the previous frame's copy, which is the pacing.

- **`SimulationEngine`** is the single source of simulation state:
  - The particles are in `engine.particles`, a `ParticleStore`: preallocated `pos`/`vel` (`capacity() x 2`, float32) and `masses` (int8), of which the first `num_active` slots are in use. Every per-particle op must slice `[:num_active]`. `engine.pos` and the others forward to it.
  - Spawning appends. Deletion and sorting gather the survivors once into spare arrays and swap those in (`_take`), so never keep a reference to `pos`/`vel`/`masses` across a step.
  - **Parked particles:** with fused kernels a particle that leaves the mesh, or is erased (`ParticleStore.park_disk`), is moved to `(PARKED, PARKED)` (`kernels/interface.py`) and dropped by the next sort (one begins every `SORT_INTERVAL` steps) or compaction, because deleting it at once would cost a GPU sync per step. So `num_active` may include dead slots. Code that touches all particles must skip them (`x >= ALIVE_MIN`); `engine.live_count` is the number to show (it lags a few steps, but never waits); `engine.settle()` drops them now, for tests, tools and exact counts. When new particles do not fit, `ParticleStore.free_slots` drops the parked ones first.
  - Tests and tools may fill rows by hand and then assign `engine.num_active`. That raises an error while particles are parked, because the next sort would drop or move rows: call `settle()` before filling them.
  - In N-body mode `engine.field` is `None` (`engine.solver` is the N-body solver), and the arrays only have room for the N-body cap.
  - Constructor: `SimulationEngine(settings, device=None)`. For another start or solver pass `dataclasses.replace(settings, initial_particles=n, start_scene="rectangle", solver=...)`; N-body takes `nbody_initial_particles`. The tests (`support.make_engine`) and the benchmarks use the rectangle, so that their numbers stay comparable. The physics knows no global size: the mesh is `engine.grid` (a `GridSpec`), so engines of different sizes can live in one process.
  - **Another mesh at run time:** `set_physics_multiplier(m)` makes the cells `m` times as large as configured (`base_grid` → `grid`) over the same world. It drops the old solver, its kernel and the backend's scratch grids before it allocates the new ones (two 8192² meshes at once would take several GB more), and rebuilds the kernel. The particles stay where they are and only get other sort tiles (`ParticleStore.regrid`). If that fails, for lack of memory, it restores the old mesh and returns an `Outcome` with the reason. It does so outside the `except` block, where the traceback would keep the half-made tensors alive. Anything cached that depends on the mesh must have `engine.grid_version` in its key, not the solver, which would keep the old grids alive. In N-body mode only the value changes.
  - Commands: `set_potential(kind)` (resets masses/charges and rebuilds the kernel; the active one again does nothing), `set_pressure_model(model)`. `set_param(key, value)` sets any parameter of the engine that `params.PARAMS` lists, clamped to its range. The parameters are plain attributes, which tests and tools may also write.
  - `engine.solver` is the solver in use. Its `has_field` and `has_gas` say what there is to show and to set; cards, input and renderers ask those, not `solver_type`.
  - New particles are added through `SimulationEngine._add`. With fused kernels it adds their deposit to the density of the others if that is current (`ParticleMeshSolver.deposit_added`), which saves 5 ms per painted frame at 100M. Erasing still costs a whole deposit.
  - **Undo:** `snapshot()` clones the particles in use on the device, without a wait (`SimulationEngine.restore` puts exactly those slots back), and `physics/history.History` keeps the lists. The history records before every change of the particles that the user makes: a whole drag with a tool, a picture, another potential, `clear()`, `restart()`; not before a change of a parameter. Go through the `Session` methods for these, not the engine's. Undo is reversible: it first puts the present on the redo list, because it throws away everything simulated since the edit. Memory is only taken when something is recorded.
  - `restart()` makes the start scene again with the same random numbers (`runtime.device.random_state`), under the present potential and parameters.
- **Painting** (`physics/strokes.Stroke`, driven by `ui/tools.PaintUse`): a press adds exactly one disk. After 0.25 s, or once the brush has moved by half its radius, it sprays `spawn_rate` disks' worth of particles per **real** second, spread evenly over its way, whatever the frame rate. N-body disks have at most a 20th of the capacity.
- **The cards** (`ui/app_ui.py`, `ui/screens/`): `AppUi` is a layer of the router and is brought up to date once per frame, or card by card over four frames while the user does nothing. Which cards there are follows from the `Session`; only which of them are unfolded is their own. `Places` has where each is, in logical pixels, for every window from 1280 x 720; in a smaller one everything is smaller (`fitting_scale`). There is no ImGui any more: the app never asks GGUI for it.
- **Nothing fails silently:** a `strokes.Stroke`, the engine's `editor.remove_particles`, `editor.add_places` and `editor.add_points` and `set_physics_multiplier` return an `outcome.Outcome`: requested, done, and a sentence for the user if they differ. `done` is -1 where only the GPU knows; for the places of a crystal the number arrives a few frames later (`Outcome.arriving`, a `Readback`). The caller in `ui/` passes the reason on to `Session.notices`. A picture that does not fit is thinned out at random. `image_loader.read_image` raises `ImageError` for a file that cannot be read.
- **View state:** `App.view`, a `ViewState`: what is shown and how. Input and panel write it, the renderers get it as an argument, and the engine does not know it.
- **UI state:** `App.session`, a `Session`, has all of it: the engine, the camera, the `ViewState`, `Controls` (brush radius, spawn velocity/density, time scale, FPS cap, whether the panels and the help are open, a requested resolution), the `Palettes` and the `Notices`. The keys, the cards and scripts work on it; `session.param(key)` and `set_param` reach every row of `params.PARAMS`, whatever holds it. A new thing to ask for is a row in `ui/commands.py`, with its key in `ui/keymap.py` and its place on a card or in a menu. Choices between the rows of another table (palettes, potentials, gas models, charges, cell sizes) make their own rows. A command that is not `enabled` says why instead of doing nothing.
- **Boundary: open, or reflecting walls by choice** (the user's choice, December 2026: nothing may wrap around to the opposite edge; January 2027: walls as an option, §24):
  - Particles that leave the physics mesh `[0, universe)` are gone: parked by the fused pass (above), or deleted at the end of the step (`ParticleStore.drop_outside`, one GPU→CPU sync) with the torch backend. In N-body they are counted without a wait and deleted a step or two later (`drop_outside_soon`). Spawns or image loads outside the mesh are dropped. How many of a painted disk are is known on the device only, so with the fused pass `ParticleStore.append_some` adds them as parked slots, which waits for nothing.
  - The PM field is an **isolated** solve (zero-padded square FFT), so there are no periodic images; the pressure smoothing is a real-space Gaussian with zeros around the mesh, so it doesn't leak across an edge either. N-body uses plain displacements.
  - CIC clamps at the edge (edge-replicated halo in torch; Taichi clamps to `[0, W-1]`), which only affects the outer half cell. The force differences are one-sided at the edges.
  - The periodic torus was removed: there is no `boundary_mode`, `toggle_boundary` or `kernels.wrap`. Don't reintroduce a wrapped FFT, wrapped CIC indices, minimum-image distances or an unpadded smoothing.
  - Mirror symmetry in the default scene is the initial condition, not a bug: the startup particles are a uniform rectangle centred in the universe, which collapses symmetrically.
- **Particle kernels (`particle_mesh.kernels`)** have one interface (`interface.ParticleKernels`: `deposit`, `smooth`, `advance`, `splat_view`, `splat_sums`, `sort_keys`, `mark_occupied`, and `park_disk` on the fused one) with two implementations. `backend.fused` says which contract `advance` follows.
  - `TaichiBackend` (`taichi_particles.py` and `taichi_grid.py`, shared memory only, `fused = True`): `advance` is one pass that gathers straight from phi and, with gas pressure, from the smoothed density (no force grids), kicks, drifts, parks escapes, deposits the moved particles for the next solve and splats the view. Escapes are counted in `particles.escaped`.
    - `advance_local_kernel` (CUDA): 512 consecutive, sorted particles sum their deposit into a 48×48 patch in shared memory, in 2⁻²⁰ fixed point, and add each touched cell to the grid once. The patch lies on the sort tile of the block's middle particle and moves by as many cells as that one does in the step. Particles outside their patch use global atomics, so a stale sort costs time, not accuracy. `deposit_local_kernel` does the same for a separate deposit, which only frames that paint or erase need.
    - `advance_kernel`: the same pass with global atomics, for any Taichi arch and particle order.
    - Both share `_push_particle` and `_weighted_gradient` (one-sided, factor 2, on the first *and* last cell). `with_gas` and `with_splat` are template arguments, each combination compiled on first use. The pressure of a polytropic gas is computed on its grid first (`grid_ops.pressure_of`), not per particle.
  - `TorchBackend` (`torch_impl.py`, any device, `fused = False`): separate passes. CIC uses the fused bilinear sampler on a one-cell-padded grid: gather = `grid_sample`, deposit = `aten::grid_sampler_2d_backward` with the masses as the gradient; the halo replicates the edge (clamped CIC). A step's deposits and its gather share one `CICStencil` (the normalised sampler coordinates). Measured 6.5 → 1.9 ms at 1M and 24.6 → 6.3 ms at 4M on the B390 against the old 4-index stencil.
  - `deposit` **overwrites** the target grid's mesh columns. `launch` (`taichi_launch.py`) starts every Taichi kernel and compiles it on one-element arrays before the first real call: Taichi 1.7.4 keeps the tensors of a kernel's first call alive for the whole process (1.1 GB at 8192²).
  - Validate changes to either with the same inputs through both backends (`test_kernels.py`, `test_particle_pass.py`).
- **Stale density.** After a fused pass the buffer holds the deposit of the moved particles, so the next solve deposits nothing. The solver trusts it only while `_density_state` is unchanged: `ParticleStore.key()` (array identities, torch's in-place write counters, `num_active`) plus the buffer's own counter. Any torch write is noticed by itself. **Writes by Taichi kernels are not**: after a Taichi kernel that moves particles, either stamp the density it left (`stamp_density`) or call `torch.autograd.graph.increment_version(pos)`, as `park_disk` does.
- **Sorting:** `ParticleStore.sort()` reorders particles by grid tile every `SORT_INTERVAL` PM steps (memory-coherent scatter/gather is 2-4× faster) and drops the parked ones. Keys are int16 tile indices (8×8 cells on 2048², 32×32 on 8192², where int32 keys argsorted ~2× slower); parked particles have a key of their own, `PARKED_KEY`, because the argsort is not stable. Sorting is deferred while spawned disks await orbit speeds, then done at the end of the step that sets them, so painting without a pause does not put it off. A start scene is sorted when it is made, each disk by itself (`sort_new`). With the moving patch the interval was measured again at 100M: mean frames of 13.4, 13.4, 13.6, 13.7 and 14.0 ms for 12, 16, 24, 36 and 50 steps in frames 60 to 204, and 17.3, 17.5, 18.0, 18.5 and 18.9 ms in frames 600 to 744, so it stays 12; at 16M it makes no difference. The first of the two frames of a sort takes 4.8 to 5.4 ms longer: keys 0.9, argsort 3.6; the second one 2.3 to 3.2: positions and velocities 1.6 each, masses 0.6.
  - **Split sorts:** with fused kernels on CUDA one step calls `begin_sort()` (keys and order) and a later one `finish_sort()` (the reordering), so neither pays for both. At 100M that is 14 ms instead of 19 for the slowest steps of a settled scene. `finish_sort()` polls an event and returns False while the GPU is behind, which it normally is for one step in the overlapped loop; it waits only after `SORT_PATIENCE` tries. In between the old order stays in use: particles added meanwhile are appended to the new order, those parked meanwhile stay parked, and the rest of `escaped` carries over. Whatever else reorders the arrays, or writes rows by hand, has to `cancel_sort()`; `_take`, `regrid` and the `num_active` setter do.
- **`masses` doubles as charge.**
  - It is 1 for every particle except in Coulomb mode. There `set_potential('coulomb')` randomises it to +/-1. The brush paints `Controls.brush_charge` ("+" by default, "-" or "mixed": `registry.CHARGES`), images get random signs (`SimulationEngine._new_masses`). Switching potential resets it.
  - In Coulomb mode the PM gather scales each particle's force by its own charge (`Push.use_charge`).
- **Friction** is applied as `exp(-friction * dt)`, computed on the host, so it can never flip a velocity's sign.
- **PM solver (`physics/pm_solver.py`)**, per step:
  1. `solve_field`: deposit into the row-padded `(H, S)` buffer `_row_pad` if the density is stale (`density_grid` is its `(H, W)` view; the padding columns are never written and stay zero), then `convolution.solve` → `phi_pad` `(H, S)`, of which only the columns `< W` mean anything (`phi_scaled` is that view).
  2. The convolution zero-pads to an `S×S` square, `S = 2·max(W, H)` (`isolated_size`), and never uses an `n=` argument, which would allocate and copy padded inputs (§11). Row `rfft` over the H non-empty rows, then per column FFT × kernel × inverse FFT, then row `irfft` of the H rows on the mesh.
     - `TorchConvolution` does the columns with torch on a transposed, contiguous `(S/2+1, S)` buffer, so that the multiply walks both operands in memory order. Any device, any size.
     - `TaichiConvolution` does the whole column half in one Taichi kernel (`taichi_fft.column_conv`; the algorithm is in its docstring) that never stores the padded columns. It is written for S = 16384. Half of the sums over its four parts stay in shared memory, which takes it from 3.8 to 3.3 ms; with all of them there (80 KB per block) it crashes. It compiles for about 20 s on a machine's first launch, then ~1 s per start from Taichi's offline cache; `engine.warm_up()` does that at startup and says so.
  3. The kernel (`effective_kernel`) is the **unit-strength** force law (G = 1, spring_k = 1, ε = 1) with the inverse FFT's 1/S², the central difference's 1/(2·cell_size) and the CIC deconvolution folded in. So `phi_scaled` is phi per unit strength over `phi_unit = 2·cell_size`.
  4. Optional gas pressure, then the orbit speeds of new disks, which take it into account: `measure_gas` smooths the number density with a separable real-space Gaussian (`kernels.smooth`; Coulomb deposits `|mass|` separately) into `solver.gas`, a `Gas` (made by `gas_law.GasGrid`), whose grid may be 2 or 4 times as coarse as the mesh. It reads `density_grid`, so it runs before the particle pass overwrites that.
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
    - **The brush paints crystals** (`Potential.crowded`): `engine.editor.add_places` adds the places of one hexagonal lattice, anchored to the world, with a spacing of 2^(1/6)·σ (`spawner.Lattice`), about 40 with the default brush, however many particles a stamp has otherwise. A stamp of 70,000 random particles used to divide the force of the whole scene by hundreds. Places closer than 0.8σ to a particle stay empty (`kernels.mark_occupied`, one pass over the particles). A `strokes.Stroke` offers every place that the brush sweeps once, so one that is held still adds nothing more. The set of offered places is the `Lattice`, on the host, because the number of new slots has to be known without a wait.
    - PM measures it from the density with the σ of the kernel in use (`kernel_params`) and divides `phi_scaled`, so the potential view and the arrows show the force that acts. N-body counts sorted tile ids with the current σ. A solver without a `Crowding` (tests, direct calls) uses the plain pair law.
    - Checked by `tests/test_potential_stability.py`: 120 steps keep ≥ 99% of the particles, for every potential.
  - Sampled kernels need no area factor (a discrete convolution with mass per cell already sums `V` over particles).
  - Pressure is `a = -∇P/ρ` on a Gaussian-smoothed number density per unit area with a density floor. In Coulomb mode, pressure uses a separate `|mass|` deposit and is gathered without the charge factor.
    - The sound speed is `c = sound_speed · Potential.speed_scale`, relative to the scene's own speeds, so one setting does something at every particle count. Isothermal: `P = c²·ρ`. Polytropic: `P = c²·ρ·min((ρ/ρ0)^(γ−1), cap)`, with ρ0 = `Σρ²/Σρ`, the mean density at the particles. It follows them with a time constant of 0.5 simulated seconds and stays on the GPU, so nobody waits for it (§18).
    - **What keeps it stable** (`pm_solver`): the density is smoothed over at least 1.5 times the way of the sound in a step (2.25 times for a polytropic gas, whose sound is faster where it is dense), the softening and one cell, rounded up to a quarter octave and at most 12 cells. If 12 are not enough, c is lowered, and the panel says so ("Limited by the time step"); with gravity that takes a sound speed of about 0.5 at 16M and 0.3 at 64M. The cap keeps the sound of dense places below the same limit. Without the rule the start scene blew itself apart at a sound speed of 0.7.
    - **Coarser grid.** The smoothing writes only every 2nd or 4th cell when a standard deviation still spans 2.3 of those (`grid_ops.smoothing_stride`). That takes 1.0 to 1.6 ms at 8192² instead of 2.8 to 7, and the pressure acceleration differs by at most 3 % (rms). `Gas.cell_size` is the cell of that grid; sample it with `solver.gas_corners(positions)`.
  - Painted disks of the potentials with `orbits` (gravity, springs) get their circular speed from the field they actually feel: `v = vel_mult · sqrt(r · a_inward)`.
    - What a start or a script adds as a disk waits in `engine.orbits.disks` (`physics/orbits.py`), and what a stroke adds in its `StrokeOrbits`. The next `step()` sets the speeds from that step's own field, via `pm_solver.sample_forces` or the N-body accelerations, so spawning costs no extra solve.
    - Erasing before the next step flushes the queue with a separate field evaluation (`flush_orbits`).
    - The field includes the disk itself, existing particles, softening and screening.
    - `vel_mult` is the "Spawn velocity" slider (1 = circular). On the 8192 mesh disks hold their median radius to within 0.5% over 6 s, strokes held for 1 s too; in N-body such a stroke changes by up to 2% (`tests/test_strokes.py` allows 3% over 2 s on its small mesh).
    - **While a brush stroke lasts** its particles get their speeds again in every step, each around the centre of the disk it was painted in, because the stroke's own mass keeps growing (`orbits.StrokeOrbits`; the last 2M of them). The arrays are reordered meanwhile, so the stroke knows its particles by slots, not by a range: `ParticleStore.track` keeps a tensor of slots up to date through every `_take`, without a wait; -1 is a particle that is gone. A stroke holds up no sort. The speeds are those of half a step earlier (minus `a·dt/2`), as the kick-drift step wants them; without that a held stroke shrank by 2% per second.
    - The other potentials' particles get random speeds with `vel_mult` times `Potential.thermal_speed` as their root mean square.
    - `set_potential` flushes the queue too, under the old potential.
  - `config.json` gives N-body start values of its own (`nbody_sliders`: G 64, Coulomb 50; clamped to the slider's range, `Settings.params`). A scene's mass is its number of particles, so with the G of a million the two galaxies of 8,000 stood still. With 64 their distance halves within 240 steps (`tests/test_scenes.py`). The mesh's Coulomb constant is 0.5: with 5 a painted disk was gone within a second.
  - Default G on the mesh is 0.64, tuned when gravity was screened at range 100 with `PHYSICS_CELL_SIZE: 2`. With screening off by default, the startup rectangle now collapses as a whole within a few seconds.
- **Kernel caching:**
  - `KernelBuild`, with the tools of `potentials.PotentialsManager`, builds the force-law potential on the **square** `S×S` padded grid, `(S, S//2+1)`. Every pair offset inside the mesh maps to a unique kernel cell, so there are no images, and the kernel reaches equally far along both axes. The potential is even along both axes, so only the rows 0..S/2 are sampled and each axis' transform is real and mirrored. At S = 16384 that takes 13 ms and 0.9 GB for the moment, against 20 ms and 3.2 GB with one `rfft2` of the whole grid. The solver hands the finished kernel to the convolution, which keeps the only copy.
  - The k = 0 entry is kept (the free-space sum is the physics; `V(r_max) = 0` keeps phi small, which protects float32 precision).
  - **When it is rebuilt.** The solver notices another potential or `cic_deconvolve` by itself and rebuilds in the next solve. A change of the force law's **shape** (`Potential.shape`: force range, softening, and sigma where the law has one) is followed in stages (`physics/kernel_build.py`, `KernelBuild`): `engine.step` calls `advance_kernel` once, which does a quarter of the work (4 to 6 ms of the 17 at 8192²) and puts the new kernel in use after the fourth step. Until then the old one (`kernel_params`) stays in use, by the crowding too. A change during a build waits for the next one, so a dragged slider shows its effect every fourth frame, and no frame is much longer than the others. `engine.precompute_kernel()` builds one at once: at the start, for another potential or another mesh. `solver.kernel_version` counts the builds.
  - G, the Coulomb constant, spring_k, the springs' 1/N and the Lennard-Jones ε only scale the field (`Potential.strength`), so they act on the next step without a rebuild.
  - Every kernel is **real float32**. They are FFTs of an even grid (signed offsets, `V[i] = V[n−i]`), so their imaginary part is rounding noise (≤1.4e-7 of the real part, measured) and only `.real` is kept: half the memory, and a real × complex multiply per step.
  - Kernels are stored in the padded grid's **rfft2 half-spectrum layout**.
  - The radial table is summed on the CPU, because `cumsum` on CUDA rounds differently every time, and a kernel built in stages has to be the same as one built at once.
- **N-body solver (`physics/nbody_solver.py`)** computes exact pairwise accelerations. Integration happens in `engine.step`.
  - **Default:** one fused Taichi kernel (`taichi_nbody.nbody_accel_kernel`, one thread per target, no N×N temporaries), launched through `kernels.nbody_accel`. The potential kind, charged and screened (finite range) are Taichi template arguments, so each combination compiles to its own branch-free kernel (no `exp` when screening is off, one `rsqrt` and no divisions per pair). It's zero-copy where Taichi shares memory with torch. On the laptop it deliberately hops through small CPU tensors (8 B/particle), the one place where crossing between XPU and Vulkan is cheap.
  - **Reference/fallback:** the tiled PyTorch path (`_solve_torch`, `TILE_ELEMENTS` per tile).
  - `tests/test_nbody.py` checks that the two agree.
- **The table of the potentials:** `physics/registry.py` has everything there is to know about one in a row of `POTENTIALS`: its force law (`attraction`, which the PM kernels and the torch N-body solver are built from), its `strength`, its parameters, whether it uses charges, orbits, crowding or the deconvolution, and what the panel calls it. Nothing else tests for a potential's name; ask `engine.potential`. The one other place is `taichi_nbody.nbody_accel_kernel`, the same law written as a kernel (`taichi_kind`; `tests/test_nbody.py` compares the two). A new parameter also becomes a row of `params.PARAMS` and a field of `ForceParams`; one that merely scales the force goes into `ForceParams.unit` and `strength` as well. `GAS_MODELS` is the same for the gas.

### No stall on first use

`build_app(warm_up=True)` prepares everything a frame can need, because otherwise the first use of gas pressure alone would hold up a frame for 200 ms. Every `warm_up()` below the engine is an iterator of parts, and an item is the name of the part that was just done. The first part is all that the first frames launch, and only that is behind the start card. `App` then does one part per frame, for about 1.5 s, except while a button is down, a menu is open or something is being typed (`App.warming`). After the start the scene waits for that (`App.opening`). Whatever needs a kernel sooner compiles it itself. A change of the mesh does what is left at once. Another solver ends it, however that change comes about, because a generator that waits holds the old solver and its particles: `engine.warming` refers to it weakly, and `_release_mesh` closes it.
- `engine.warm_up()`, or `physics/warm_up.steps(engine)` in parts: the FFT kernels and every specialisation of every particle kernel (`TaichiBackend.warm_up`), or the N-body kernels (`DirectNBodySolver.warm_up`). Also after a change of the mesh, where it finds nothing left to do.
- `MeshRenderer.warm_up()`: every way to colour the particles, the potential view and the force arrows once, undrawn, because torch loads an operation's code when it is first used. The potential and the arrows also get a small made-up slope: before the first step there is no field, and an empty one skips most of the operations.
- A new kernel, template argument or view belongs in there. `tests/test_warm_up.py` fails for a kernel it does not know, and for one that is still uncompiled after `warm_up()`.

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
- **Entry point:** `MeshRenderer.render_particles(canvas, engine, camera, color_map, view, counts=None)` draws the density or potential view and the force arrows, reading toggles from `view`. `set_render_multiplier(m)` changes the size of the render cells: it makes a new presenter (dropping the queued frame), arrows and caches. Call it before the frame's `engine.step`, whose counts have the size of the picture.
- **Density view:** `counts` are the integer particle counts per render cell, x-major. `App.frame` passes the visible `ViewWindow` (`MeshRenderer.window(camera)`) to `engine.step`, whose fused pass returns them; without them (torch backend) `render_particles` calls `kernels.splat_view`. `DensityPicture` (`render/density.py`) colours them.
- **What a colour means** (`render/tone.py`): everything is in u, particles per world unit squared, which is per screen pixel at zoom 1. So neither zoom nor render multiplier changes the brightness. A single particle sits at `Tone.first` on the palette (0.35 to 0.65: high while the scene is thin), `Tone.top` particles at its end, logarithmic between; below u = 1 the light fades in proportion. With a `top` above 30 (before the exposure slider) the middle of the ramp gets darker, by up to a power of 1.6 at 300: at 100M every place has many particles, and the picture was pale and flat. All averages are taken in linear light. Counts index a **table** of packed colours: one clamp and one gather. Where a cell covers more than a world unit squared (multiplier above 1, or zoomed out), an entry is the mean colour of that many particles strewn at random in it (binomial), but at least `floor()` of a single particle's light, or lone particles would vanish: half of it in thin scenes, less where nearly every cell has a few particles (by the mean density of the scene). With half everywhere, thin and empty areas became one flat red at render x4 and zoomed out. So where most pixels are empty, large cells are a little brighter (18 % at 0.5 particles per pixel, up to 21 % with dots in an automatic exposure); from 1 per pixel on the brightness of the count table stays within 10 %.
- **Dots** (`render/footprint.py`): zoomed in, or with few particles, the counts are blurred with a Gaussian (0.3 to 0.9 ms at 4K, whatever the number of particles) and the resulting densities coloured through a table over log2(u). Its width is 0.35 world units, at most 16 screen pixels, and at zoom 1 at least `point_size(live_count)`: 1.6 screen pixels up to 41,000 particles, 1.15 at 200,000, 0.7 at a million, shrinking to none at about 1.6 million, so that nothing switches while one paints (the slider `dot_size` sets a fixed one). They end in a rim (§25). Zooming in makes that smallest dot grow with the power 0.75 of the zoom, up to 27 pixels (1.4 ms at 4K) for few particles. Up to 100,000 Lennard-Jones atoms have dots of 0.22 σ (`mesh_renderer.ATOM`), or a crystal looks like dust; with more they shrink. A place is as bright at every zoom, or nearly: at zoom 1 a lone dot reaches 1 in its middle, and `dot` derives the gain at other zooms from that. Until zoom 8 an even patch of 200,000, 1 or 1.6 million particles stays within 15 % of its light at zoom 1, and a wheel notch changes it by 10 % at most, with the exposure held (before, it fell to 3 % and 29 % with the first two). Further in, a scene of few becomes single dots on black, and its mean light falls: to about 70 % at zoom 32 with 200,000, with an automatic exposure as well (§20). Zoomed out it gets up to 1.35 times brighter at zoom 0.48, or lone particles would vanish. Where the dots are wider than the world unit they stand for, u is too high by the same factor everywhere. `spread` returns it, and the legend divides its numbers by it. With render cells of more than a pixel a dot may have to be wider, but it gives as much light as in the fine picture (within 10 %), so x1, x2 and x4 look alike. At zoom 1 and below, scenes of many particles take the count table and pay nothing.
- **Colour modes** (`render/color_modes.MODES`, a table; a row gets its command and its button by itself): `view.color_by` names one, or `"auto"` (charge where `potential.uses_charge`, else density with PM and speed with N-body; `in_use()` decides, every frame). In all of them the brightness comes from the density picture, drawn with a grey map of the palette's luminances. The hue comes from a mean over the particles of each cell, whose sums `kernels.splat_sums` adds up after the step (above 25 M particles from every so many-th only). A grey palette (Silver) borrows the hues of Dusk, since it has none to tell speeds apart. `shades()` holds every hue at every luminance, so a new exposure does not touch it. Speed and spread make their upper end up to 2.5 times brighter, because dark yellow does not look like more than bright violet. No place turns white by more than 0.06 (`WHITEST`), so dense cores keep their hue, with less difference in brightness inside them (§20).
  - The end of the scale is the 98 % quantile of the lit cells (95 % for the charge), followed like the exposure. The charge is a mean over about 18 screen pixels each way as long as dots are smaller than 2 pixels (`near`) and there are more than 224,000 particles (`LONE`), on a scale of its own: with many particles every cell holds as many charges of both signs, and the picture was grey. In a random mixture the spots are what chance leaves over, and the legend says how little that is (0.24 per particle at 1M, 0.06 at 16M). Spread takes its means over about 12 particles, in larger cells: a single particle has no spread.
  - Charge that the potential does not have cannot be picked; if the potential changes, `Session` goes back to `"auto"` and says so. The potential view stays open.
  - Costs over density at 4K: speed 1.6 ms at 100M (§14) and 1.0 ms at 1M. The sums are blurred like the counts, all of them in one call, and the last of them, the number of particles, serves as the counts, so that it is not blurred twice.
- **Legend** (`render/legend.py`): every picture says what its colours stand for in its `scale` (`ColorScale`): a `Legend` (quantity, unit, low, high, linear or log) and a function that makes the colours from low to high, out of the same tables as the picture. `LegendRamp` brings 256 of them to the CPU without waiting, some frames late: at once for another palette, and while the exposure moves in every 12th frame at most. The legend's card in the lower right corner shows them (`ui/screens/bottom.py`), with numbers that change 4 times a second at most. Whoever changes a curve or a scale has to change its `scale` with it (`tests/test_legend.py` compares colours and picture).
- **N-body** frames are the same picture, with `kernels.splat_view` for the counts. What they cost next to the circles that were drawn before: §14.
- **Exposure** (`render/exposure.AutoExposure`): every 4th frame, the density that 99.7 % of the lit cells do not exceed is measured on the very numbers that are coloured, and copied to the host without waiting. `top` moves there with a time constant of 1.2 s, shorter in proportion the further it is off; the table is made again (0.3 ms, 0.85 ms with averages) when it moved by 1/32 octave. A shorter time constant follows every swing of a collapsing cluster and makes the picture pulse. It jumps instead when `engine.scene_version` or the multiplier changes (start, restart, clear, undo, another potential): whatever replaces all particles at once has to raise that number. The very first picture waits for its measurement. The slider `exposure` (in stops) comes on top; with `view.auto_exposure` off (key E) `top` stays where it is.
- **Potential view** (`render/potential.PotentialPicture`): samples `phi_scaled` with `grid_sample`, rescales the viewport by `phi_unit · strength`, and colours it linearly between its 1 % and 99 % quantiles, wells bright. With charges and Lennard-Jones atoms (`Potential.signed`) the colours are `DIVERGING`, even around zero; if the whole picture lies on one side of zero, they begin at the value closest to it. The range is followed like the exposure, but with a time constant of 0.05 s, because the potential is smooth and wells deepen fast; key E stops it, too. 12 contour lines over the range, 1.5 screen pixels wide by the local slope, which fade where they would touch. Beyond the mesh it is black (`viewport.cells_within`). The view grid is cached while the camera is still.
- **Presentation (`FramePresenter`):** `submit(image, lines)` copies a frame to a pinned host slot, `present(canvas)` hands a slot to GGUI.
  - Overlapped (two slots): the copy is only queued, and `present` waits for and draws the *previous* frame, while the GPU computes the new one. One frame of latency; the window's shader draws the brush ring and the cards as they are now, so they lead the picture by one frame (blended with torch they come with it). Without particles a black picture takes the same way.
  - It only pays off while nothing in the frame waits for the GPU. Keep syncs out of the step and the renderers: `.item()`, `bool(tensor)`, boolean-mask indexing, indexing with a 0-dim tensor, and also creating a small tensor from Python values on the device (`torch.tensor(..., device=...)` waits for the upload; use scalars or `const_tensor`).
  - On CUDA the overlapped copies run on `runtime.device.copy_stream`, beside the next step's kernels. The slot therefore keeps the image and the lines until the copy is done: the allocator would give their memory to the next step at once. Never write to a submitted image. Elsewhere the copies stay on the current stream.
  - Serial (one slot, the default of `MeshRenderer`): a blocking copy, so tests and tools see the frame they just rendered.
  - `render/ggui_present.py` is the only module touching Taichi's private canvas API (`PyCanvas.set_image(host_info)` and the like: what `Canvas.set_image` does after its to_rgba8 conversion, minus that conversion and the `from_torch` upload). A public-API fallback covers the case where the PyCanvas attribute disappears.
- **Cards and brush ring** (`render/ui_tiles.py`, `window_shader.py`, `glass.py`, `compose.py`; §16): drawn over the picture in this order: ring, cards, dimming, then the layers that open over them (menu, tooltip, message, overlay). The arrows are GGUI lines and lie over everything, so none starts under a card or within half a spacing of one (`ForceArrows.set_covered`).
- **Force arrows** (`render/arrows.ForceArrows`): 72 screen pixels apart on a 4K screen, less on smaller ones but at least 40, whatever the size of a render cell. They show the field, the uniform field and the gas pressure, sampled only at their feet (`solver.sample_forces`; the cells around the feet are kept while the camera is still). Their length goes from 0.25 to 0.9 of the distance, by the logarithm of the force, between the forces that 5 % and 95 % of the arrows do not exceed; that range is followed like the exposure (time constant 0.3 s, and key E stops it). Their line vertices are built on the device in GGUI's layout and travel with their frame through the presenter, which draws them twice (`strokes()`): a dark line, and a narrower light one on it, so that they show on black and on white. GGUI draws the widths it is asked for, but with hard edges, so 2.4 pixels are asked for where 2 are wanted.
- **Palettes** (`render/palettes.PALETTES`): ramps of 256 sRGB colours, given by a few knots in OKLCH. The lightness of each rises evenly from near black to near white, so a lighter place means more in all of them (`tests/test_palettes.py`). A new one is a row there, and gets its command and its place in the panel by itself. `DIVERGING` and `SIGNED_HUES` (below and above zero) and `CYCLIC` (directions) are for views that need them, not for the user to pick. On the device a palette is an `(n, 3)` float tensor, 0 to 255.

### Zoom, keys and camera

- **Zoom:** the mouse wheel (towards the cursor, `WHEEL_ZOOM_STEP` 1.2× per notch; over a card it scrolls that), Ctrl+left drag (anchored where the drag started), the up/down arrows (about the cursor at a fixed rate per second, `KEY_ZOOM_RATE`: 1.02× per frame at 120 FPS, at any frame rate; a frame longer than `MAX_KEY_DT` counts as 0.1 s), or the buttons beside the legend (×1.5, about the middle of what the panels leave free). The wheel, the buttons, Reset view and Fit glide to their goal within `EASE_SECONDS` (0.12 s); drags and held keys act at once. A zoom by hand ends a glide; a pan goes along with it, so the wheel works while one pans.
  - Taichi 1.7 GGUI (`ti.ui.Window`) reports no wheel events (only the legacy `ti.GUI` has them). `ui/win32.py` subclasses the GGUI window's Win32 window procedure (`SetWindowSubclass`, found by title in this process) to count `WM_MOUSEWHEEL` notches, to note every key press with its modifiers and repeats, and typed text, none of which GGUI reports in full. It passes every message on to GLFW. `build_app` attaches it (`app.hook`); it's `None` off Windows and on offscreen windows (no HWND), and the wheel then does nothing. Verified in a real window: two posted notches zoomed 1.44×.
  - Brush size is Ctrl+right drag. Pan is middle drag or Space+left drag. `R` (Reset view) re-centres at zoom 1, `G` (Fit) shows all particles but the outermost 1 % on each side, both in the part of the window that the open panels leave free (`Session.free_area`). A gesture belongs to its press (`ui/canvas_layer.GestureTracker`): what was under the cursor and which modifiers were held when the button went down decide what it does until that button is released. So a slider drag that leaves its card never paints, and neither does releasing Ctrl or Space before the button. A brush drag pauses while the cursor is over a card.
- **Keys:** a key press runs a command (`ui/keymap.KEYMAP` → `ui/commands.COMMANDS`), and so does every button and choice on the cards. Presses come from the window hook if there is one, otherwise from `KeyEdges`, never from both. GGUI's `is_pressed` knows a-z, the arrows, Esc, Tab, Return, Backspace, Space and the left Shift and Ctrl only, so every command that has keys needs one of those. What is held down (Ctrl, Space, Up, Down, the buttons) comes from `is_pressed`; only the hook knows the right Ctrl key.
  - **Esc** closes a number field, a menu or the help, ends the drag in the scene that is going on, or closes a card that was opened: one of them each time. If there is none it says "Press Esc again to quit", and only a second one within 2 s quits: nothing is saved. Ctrl+Q and Quit in the menu close the app at once, unless the scene was edited since it was made: then the first one says that it is not saved, and a second one within 6 s closes it.
  - **Typing into a slider:** a click on its number, or Enter while it has the focus, opens a field. While that, a menu or the help is open, the router gives all keys to the cards, and the next press, too, wherever it is: it accepts the number or closes what is open, and paints nothing. The wheel still zooms. Any other press in the scene takes the keyboard from the cards.
- **Camera** (`render/camera.py`): zoom-out stops where the mesh takes up half the view along the axis it fills first, or a little later on very wide screens, so that all of it is in view (`min_zoom`, 0.23 at 3840×2160 and an 8192 universe); zoom-in stops at `MAX_ZOOM` (1000: a world unit is then a quarter as wide as a 4K screen). The middle of the window stays on the world. Where the edge of the mesh is in view, `viewport.draw_outline` draws a faint line around it into the image, or a brighter one around the walls.
  - A glide goes evenly in log2(zoom), with the corner moving in proportion to 1/zoom, so the point under the cursor stays. `CanvasLayer` moves the camera last (`Session.move_camera`), before it says where the brush is: brush, ring and picture of a frame always agree.
  - `fit` reads the extent of at most 200,000 particles back without waiting (`ParticleStore.extent`), so the view moves a few frames after the key. `zoom_around_mouse` ignores non-finite or non-positive factors.

### Intel XPU rule: never pass XPU tensors to Taichi kernels

Taichi 1.7.4 has no XPU backend. On Vulkan it copies every non-CPU tensor argument to the host before a kernel and back again after (`taichi/lang/kernel_impl.py`). Measured on the B390, 1M-particle physics took 115 ms per step that way, against 11.5 ms with the torch backend.
- Particle hot paths go through `engine.kernels`. Particle Taichi kernels are launched only from the `particle_mesh.kernels` package (`kernels.nbody_accel` for N-body), always through `taichi_launch.launch`.
- PM frames and the force arrows don't go through a Taichi field at all. They're copied once into persistent pinned host buffers and handed to GGUI as host-mapped memory (`render/frame_presenter.FramePresenter`).
- Lines are handed to the PyCanvas directly, from host memory in GGUI's vertex layout (`ggui_present.draw_host_lines`). The public `canvas.lines`/`triangles` launch a Taichi copy kernel into a fresh NumPy buffer on every call, which waits for the Vulkan queue: ~1.3 ms of every windowed frame when the ring was still 64 dots (it is a 128-segment outline now).

### Performance on the Arc B390 (older than the present picture; torch backend, 2048² grid, 2880×1800 window, render cells of 2 pixels)

| Particles | Step | Render + present | Total |
|---|---|---|---|
| 1M | ~6.0–6.2 ms | ~2.1 ms | ~8.1–8.3 ms (~120 FPS, the app's cap) |
| 4M | ~16.2–16.5 ms | ~4.8–5.0 ms | ~21.2–21.3 ms (~47 FPS) |
| Painting (spawn 20k/frame at ~1.5M) | | | ~7.9 ms (was 24 ms with the second solve) |

The ranges are thermal and power state. The same commit measured ~15 ms at 1M on a cool machine and ~19 ms after sustained load, and the test suite takes ~95 s instead of ~35 s straight after long benchmarks. 

Where the time goes at 1M:
- **Step:** FFT solve ~3.3 ms (rfft2 1.0, ×K 0.36, irfft2 1.1, slice differences 1.2); fused CIC ~1.9 ms (sampler coordinates 0.2, deposit 0.7, halo 0.6, gather 0.4); integrate ~0.5 ms (measured when the mesh was periodic; the open solve's FFT is ~4× larger).
- **Render:** ~2.1–3.2 ms at 1M: splat, colour by count, one 5.2 MB readback, GGUI upload.
- **Open boundary** (isolated solve, padded square FFT, 4× the cells): synced `engine.step` at 1M measured 12.9–14.0 ms vs 5.7–6.0 ms periodic on 2048² (cell 2), and 52.6–55.7 ms vs 19.5–21.7 ms on 4096² (an 8192² FFT). (Periodic mode has since been removed; open is the only boundary.)
- **Whole windowed `App.frame`** (visible window, panel open, no throttle): ~9.7 ms at 1M. Wall-clock per section: step 4–5.7, render_pm ~3.9, brush ring 0.4, panel 0.4, `window.show()` 0.8–1.2, input under 0.1.

## 17. Shorter frames, a second time (2026-12-29)

Against `b1a01c1`, whole frames (`App.frame`) at 4K with the cards open, every run a process of its own, in alternating pairs. In brackets the smallest and the largest difference of a pair.

### Sorting a gas more often

With a gas every particle also reads the grid of the pressure, so its place in the memory counts for more. 100M, frames 160 to 400, `SORT_INTERVAL_GAS` 6 instead of 12:

| Gas | Median | Slowest 1 % |
|---|---|---|
| isothermal, 7 pairs | 23.79 → 22.14 ms: −1.37 [−2.33, −0.37] | −3.98 [−4.97, −1.40] |
| polytropic, 14 pairs | −0.95 [−1.66, −0.07] | −2.72 [−4.26, −1.41] |

- The target was −1.0 ms, which the polytropic gas **missed** by 0.05, so only the isothermal one is sorted more often (`registry.GasModel.wants_order`). Setting that for the other, too, would bring what the table says.
- Every 4 steps is worse than every 6 with both (+0.5 and +1.1 ms), every 8 too (+0.3).
- With 50M the gain is 0.5 ms for the isothermal gas, with 25M and 16M there is none (−0.2 to +0.3): `particles.SORT_GAS_FROM`.

### The rows of the field, transformed back by a kernel of our own

`torch.fft.irfft` copies its input before it begins, because cuFFT overwrites it, and it fills the padded half of each row, which nobody reads. `taichi_fft.inverse_rows` does neither: a group of threads per row in shared memory, like `column_conv`, straight from the transposed spectrum. The GPU's time for the rows goes from 1.75 to 1.40 ms, for the whole solve from 6.3 to 5.6. The potential is the same within 1e-6 of its largest value.

| Particles, 7 pairs | Median |
|---|---|
| 1M | 10.28 → 9.47 ms: −0.87 [−1.20, −0.44] |
| 16M | −0.61 [−1.07, +0.44], 5 of 7 |
| 100M, frames 60 to 160 | −0.40 [−1.18, +0.53], 6 of 7 |
| 100M, frames 160 to 800 | −0.49 [−2.27, +0.62], 5 of 7 |

- The kernel takes 7 s to compile once per machine, and then 0.7 s to load at every start. It was loaded between two frames at first, with torch's way until then. Now it is loaded before the first picture (§23).

### Three numbers in a texel, and an atlas without the help

Where the GPU has little to do (physics x2 and x4, few bodies) the frame waits for the CPU to hand the picture to GGUI, and that takes as long as it has bytes. The interface of our own had made it 18 % larger.

- **Ten bits per cell.** The table of the densities has 4,096 colours, but neighbours in it are often the same: no palette has more than 1,000 different ones, whatever the exposure and the contrast (`test_indexed_image.py`). So `colormap.compact` renumbers them, and three cells go into one texel instead of two. The picture is the same in every pixel, at 640×360 and at 4K (`test_compositor.py`). It shrinks from 16.6 to 11.1 MB at 4K, and a density picture of 5120×2880 stays below GGUI's 32 MiB.
- The colour modes with a colour circle (speed, direction, spread, charge) have 64,512 colours and keep 16 bits. Nothing is held up when the mode changes: the first frame takes 2 to 3 ms more, as before.
- **Few bodies in 1,000 shades.** N-body shows the speed, so it kept 16 bits at first and missed its target by 0.3 ms: `set_image` waits for 19.1 MB. Now it has 25 hues with 40 brightnesses each, dithered over 4×4 cells like the directions (`color_modes.few_shades`). The mean over 4×4 cells is that of all the shades, black stays black, and at the size of the screen the two pictures look alike; enlarged five times, the rim of a dot is a little ragged. Only with N-body: with a million particles there are smooth areas, in which grain would show, and the frame does not wait for the picture. The directions keep 16 bits.
- **1,300 spare slots per unit of scale instead of 3,000.** Counted: at 4K the help takes 1,660 of the 2,480 that come and go over the cards, although it is hardly ever open. It is handed over when it is opened for the first time, which costs that frame 13 ms. The interface is 2.4 MB now instead of 3.2.

11 pairs, frames 100 to 500, the cards open, against `33467cc` (before there were any) and `b1a01c1`:

| | against `33467cc` | against `b1a01c1` |
|---|---|---|
| 1M, physics x2 | −0.04 [−1.22, +0.45] | −0.42 [−0.70, −0.04] (7 pairs, still with 3,000 slots) |
| 1M, physics x4 | −0.13 [−1.39, +1.14] | −0.45 [−0.79, −0.11] (9 pairs, likewise) |
| N-body, 8,000, in 16 bits | +0.41 [−0.11, +1.49], 14 pairs; +0.24 [−0.57, +0.66], 7 pairs | −0.10 [−1.43, +0.49], 7 pairs |
| N-body, 8,000, in 1,000 shades | −0.03 [−1.15, +0.88], 7 pairs | −0.53 [−1.97, +0.42], 7 pairs |
| 1M | −1.29 [−1.99, −0.93], 7 pairs, with the kernel of the rows | |

- The target against `33467cc` was +0.1 ms, and all three meet it. The 1,000 shades take 0.39 ms off a frame with 8,000 bodies [−1.11, +0.22], 6 of 7 pairs. Host time by part before that, one run each: `set_image` 1.50 against 1.39 ms, the drawing 1.89 against 1.59, everything of the interface 0.23 against 0.27 for ImGui.

### The columns of the 4096 mesh

`taichi_fft.column_conv_4096` does for physics x2 what `column_conv` does for x1. The field solve takes 1.32 ms of the GPU instead of 1.92, and the potential is the same within 4e-7 of its largest value.

It takes 15.6 s to compile once per machine and 1 s to load, so it is only fetched where it pays. Blocks of 24 frames in one process, physics x2, median of the paired differences:

| Particles | 1M | 4M | 5M | 8M | 16M | 50M | 100M |
|---|---|---|---|---|---|---|---|
| ms | −0.07 | +0.16 | −0.22, −0.27 | −0.39, −0.27, −0.52 | −0.65 | −0.53 | −0.38, −0.44 |

- Hence `convolution.COLUMNS_FROM` = 8M (16M was planned). With fewer the frame waits for the CPU, not for the field.
- 7 pairs of whole runs, 100M at x2: −0.53 [−1.27, −0.02] against the commit before, −0.86 against `b1a01c1`. 1M at x2: −0.04 [−0.39, +0.29], as it should be, because nothing is fetched there.
- `engine.warm_up` and so a change of the mesh never compile it. `App` looks after every new scene or mesh whether `solver.faster_from` has been reached, says what is coming, waits half a second for the message to be read, and then calls `solver.prepare_faster()`. If the app begins with such a scene, that happens behind the start card. If it fails, torch goes on, and a message says why.

### A slider in the hand, and the first change of force

How much longer a frame is while a slider is dragged, than one at rest. 6 runs before and after in turn, 7 blocks of 40 frames each, 4K:

| | Before | Now | Target |
|---|---|---|---|
| friction, 1M | +0.63 | +0.51 ms | 0.4, **missed** |
| exposure, 1M | +1.17 | +0.93 | 0.6, **missed** |
| friction, 8,000 bodies | +1.32 | +1.17 | 0.8, **missed** |
| exposure, 8,000 bodies | +2.42 | +1.71 | 0.9, **missed** |

- Of a slider only the number and the piece between the two places of the knob are painted anew (`Slider.changed`): the router takes 0.56 ms instead of 0.74.
- A value knows whether it is in a hand (`Value.grabbed`, `released`; `Session.changing`). While the exposure or the contrast is, the light behind the glass stays as it was, 0.4 ms less, and it is brought up to date at the release. The other cards take turns.
- What is left: painting 0.5 ms, handing over the tiles 0.3 to 0.4, and with the exposure a new table of colours, 0.6 to 0.8 ms of calls to torch. It stays in although it misses its targets: each part gains, and none costs anything elsewhere.

**The first change of force** made a frame 10 ms longer, because torch had to ask the driver for the 1.5 GB of a new kernel. If more than 8 GB are free, `kernel_build.reserve_memory` asks for them while everything else is being prepared, and torch keeps them. The slowest of the first seven frames is now +6.2 ms over the median [+4.6, +8.9] (7 runs), it was +10.3 [+9.4, +13.9] (6 runs). The target was +4.5, **missed**; later changes are at +3 to +6 too, so what remains is the build itself. torch holds 7.1 GB from the start instead of after the first change.

### The first picture before everything is warm

Preparing every kernel took a second, in front of the first picture. Now `warm_up()` is made of named parts everywhere (§15), and only the first of them is behind the start card. §23 has what changed later: the kernel of the rows is in that first part, and the scene stands still until the others are through.

| Start to the first picture, warm caches | `b1a01c1` | Now | Difference |
|---|---|---|---|
| 1M, 8 pairs of 10 | 6.5 s | 5.5 s | −0.9 s [−2.2, −0.7] |
| N-body, 8,000, 5 pairs of 6 | 4.5 s | 4.2 s | −0.3 s [−0.4, −0.05] |

The pairs that are left out were disturbed: other programs held up one of the two runs for 4 to 12 s.

- With 1M everything is warm 2.2 to 2.5 s after the first picture, after 37 frames. The longest frame, 0.7 s, loads the kernel of the rows, and Taichi can only load a kernel as a whole. Four more take 120 to 180 ms (once 275): the smoothing and three of the steps with a gas, one kernel each. In the first second two frames are above 60 ms.
- N-body needs 0.55 to 0.7 s for the rest, no frame is above 100 ms. Its four force kernels stay behind the start card, 0.3 s: a frame each would have made it stutter at once.
- A press, the space bar, a menu or a number being typed stops the warm-up until it is over. The space bar pauses only if it is let go within a quarter of a second, and a kernel that was loaded in between made it longer: the action test found that. What is needed earlier is compiled there, by the call that needs it, and the part finds it done.
- With an empty cache everything has to be compiled, 40 s. If the first part takes more than 6 s, the others stay behind the start card, too (`app.FIRST_START`).

### All of it against `b1a01c1`

Whole frames at 4K, 7 pairs each, the median of the paired differences and in how many pairs the new one was faster. A star: measured before the 1,000 shades, which only change N-body.

| Scene | Difference |
|---|---|
| 1M | −1.02 ms [−1.35, −0.39], 7 of 7 |
| 1M, colours of the speed | −0.56 ms, 7 of 7 |
| 1M, physics and picture x2 * | −0.14 ms, 5 of 7. The target was −0.2, **missed** |
| 100,000 * | −0.82 ms, 7 of 7 |
| 16M * | −0.86 ms, 7 of 7 |
| 50M * | −0.53 ms, 6 of 7 |
| 100M, frames 60 to 160 * | −1.05 ms, 6 of 7 |
| 100M, frames 160 to 800 * | −0.68 ms, 5 of 7; slowest 1 % −0.84 |
| 100M, isothermal gas * | −2.42 ms, 7 of 7; slowest 1 % −5.35 |
| 100M, physics and picture x2 | −0.53 ms, 7 of 7 |
| N-body, 8,000 | −0.53 ms [−1.97, +0.42], 6 of 7; with the interface hidden −0.37, 7 of 7 |
| N-body, 25,000 | −0.18 ms, 5 of 7 |
| 1M, the laptop's settings and torch kernels, on this GPU | −0.34 ms [−1.47, +0.29], 5 of 7 |

- **Speed against density.** At 1M a frame in the colours of the speed takes 1.0 to 1.2 ms more than one of the density, it was 0.7 to 0.8 (blocks in one process, some of them disturbed). Both got faster, the density by more, because only its picture has three numbers in a texel. Read as a limit for that gap, the target is **missed**.
- **Memory of the GPU** at 1M, as `nvidia-smi` shows it: about 1,040 MiB more, the reserve for the first change of force. At 100M torch holds 120 MiB less.
- Nothing of this has been measured on the Arc.

## 18. Physics and state (2026-12-29)

### A gas that holds together

With the gas switched on, a painted disk grew to four times its size within three seconds and the start scene lost 7 % of its particles. Four causes:

- **Orbit speeds ignored the pressure.** A new disk turned as fast as its gravity asks for, and the pressure came on top. Now the solver measures the gas first, and `v² = r · (pull inwards − pressure outwards)`, at least 0.
- **Noise.** With about one particle per cell the pressure differs from particle to particle by as much as gravity is strong. Half of them start too slow, because v² cannot be negative, and the disk shrank by 30 %. So orbit speeds are set against a density that is smoothed four times as far (`ORBIT_SMOOTHING`, at most 12 cells): then it is 5 %.
- **The reference density** was 8 times the mean of the world, so a small dense disk had a polytropic gas many times too stiff. Now it is the mean density at the particles, `Σρ²/Σρ`. One `torch.dot` takes 0.18 ms at 8192², so it is measured in every 4th step.
- **The default sound speed** was 0.5 and is 0.25.

Measured with the finished code on the 8192 mesh and with 1/120 s: the largest change of the median radius within 3 s for painted disks (radius 150 and 400 with one particle per unit area, 400 with 0.1, 1000 with 2), particles kept by the start scene over 6 s, and how much larger the even sheet is after 1.5 s than without gas.

| | Isothermal | Polytropic |
|---|---|---|
| Disks (limit 15 %) | 3.2, 4.6, 1.4, 2.8 % | 10.9, 10.5, 14.1, 4.5 % |
| Kept, 200k / 1M / 4M / 16M (limit 99 %) | 100 / 100 / 99.95 / 99.4 % | 100 / 100 / 100 / 99.97 % |
| Sheet, 1M (limit 5 %) | +5.0 % | +5.9 % |

- **The smoothing is at least 4.6 world units** (`MIN_SMOOTHING`). With the lower sound speed 2.8 would have been enough for a million particles, but then the pressure needs all 8192² cells: 0.9 ms more per step with an isothermal gas, 2.2 with a polytropic one. It also makes the gas the same on every mesh: the 2048 one gives the numbers above within 2 points.
- **More than a million particles.** With 0.25 at every count the start scene kept only 99.0 % at 4M and 96.1 % at 16M: everything moves faster there, so more happens in six seconds. The sound speed is now multiplied by `(1M / N)^(1/6)` above a million (`registry.calmer`): 0.79 at 4M, 0.63 at 16M, 0.46 at 100M. The balanced scenes divide by it, because their size depends on it.
- **The sheet at other counts.** At 200k it has hardly begun to fall after 1.5 s, and the gas changes that by 1.1 to 1.4 %, which **misses** the 5 %. At 4M and 16M it has fallen through itself by then, and the gas changes it by 19 to 38 %.
- A polytropic gas whose reference follows it has no size of its own, like an isothermal one. The star of "Gas under gravity" is balanced at the start with the jet counted in, and the jet is as dense as it has to be for the star not to swell (`STAR_DENSITY`). Over 6 s the scene loses 2.3 to 2.6 %, it was 1.4 %. After 10 s it was an even fog, so the star is colder now (§23).
- **The time of a frame** of the whole app against `b1a01c1`, median of 7 pairs: 1M isothermal 10.9 -> 9.8 ms and polytropic 11.5 -> 10.1, 16M isothermal 11.4 -> 10.9 (its pairs spread widely), 100M isothermal 26.4 -> 24.9.

### Undo for settings

Ctrl+Z took back particles only, so a slider that had been pulled by mistake stayed where it was. Now there is one list with one type of level: a snapshot of the particles, or none, and the values of the settings before and after.

- **A setting costs nothing to keep** and does not count towards the memory budget. There are at most 20 levels with particles and 100 in all.
- **One change is what one hand does:** from press to release of a slider, or steps that follow each other within half a second.
- **Order when a level comes back:** settings first, then the particles and their force, so that the field kernel is built once, for the right numbers.
- **The brush is left out.** Otherwise Ctrl+Z after painting would first go through brush sizes.
- "Reset all settings" is one level, too. The force, the scene and the view stay.

### Twelve scenes

`scenes.py` with its two start scenes went into `scene_table.py`. A scene brings its force, parameters, gas and colours, and loading one is a single level of undo that gives all of it back.

- `load_scene` sets everything, `fill_scene` only the particles: for a restart, which keeps the present force and settings. The engine remembers a `SceneChoice` (key, count, seed), so a restart gives exactly the same particles. At the start of the program a scene that needs no other force or gas is filled with the configured settings.
- **Loading time** with the real app, until the device has finished: 19 to 29 ms with 1M particles (the limit is 60) and 50 to 61 ms with 100M (150). At 1M none of the 60 frames after it takes 5 ms more than their median. Only when a scene with another force is loaded for the first time, one to four of them can, by up to 10 ms (once 20). At 100M the frames with a sort do, as they always do.
- **Kept on the 8192 mesh** after 4 s at 1/60 s: at least 99 % of every scene, with its own count and with 100M. After 6 s 89 % of "Hot plasma" are left, which is meant to fly apart.
- A picture can turn about its middle ("Start turning"). Its particles arrive in pieces, and those that are there get new speeds in every step until the last piece has come, or the first ones would be too slow for the weight of the whole.
- The atlas of the interface has 1600 slots in reserve instead of 1300, because the menu of the scenes is the largest card now. That is 77 KB more per frame at scale 1.

### Another solver while the program runs

`Session.set_solver` goes from the mesh to exact forces and back. The buttons for it come with the next stage.

- **What comes along:** 8000 particles (`NBODY_INITIAL_PARTICLES`) by chance, one from each of 8000 equal parts of the sorted array. All atoms of a crystal come, or the switch is refused: a thinned crystal is none. Back on the mesh the same particles go on.
- **The force** gets stronger by as much as there are fewer particles, so everything moves as before: after one second radius and speed are within 5 % of a run without the switch. Gravity ends at 100, so more than 1.25 million particles at 0.64 become slower instead, by 8.9 times from 100 million, and the message says so.
- **It takes** 0.30 to 0.43 s from 1M and 0.33 s from 100M particles to exact forces the first time, 0.09 s later, 0.09 s back, and 1.4 s plus one later frame of 0.7 s if the program has begun without a mesh (with its kernels in Taichi's cache; the message says that it can take 20 s on a new computer). The limits were 1.0, 1.0 and 3.5 s.
- **Memory** with exact forces: 0.5 GB reserved by torch, besides what undo keeps (1.7 GB for a level of 100M). The arrays of the mesh go before the new ones are made.
- Undo and redo go through the same way: solver first, then the settings, then particles and force.

### Pinned masses

`engine.pins` holds up to 16 heavy bodies that attract and never move. The tool for them comes with the next stage.

- **A pin is a blob, not a point.** Matter that falls into a point crosses it in less than one step and is thrown out. The radius is four steps of a particle that falls towards the pin, `4 · sqrt(strength · mass) · dt`, at least 3 cells and in quarters of an octave. Its density is `(1 − d²/R²)²`. 2,000 particles start at rest 100 to 400 units away; after 480 steps of 1/120 s on the 2048 mesh with cells of 4, so many are beyond twice the distance of the outermost:

| Mass, time scale | with this width (R) | one cell wide |
|---|---|---|
| 10⁵, 1 | 0 % (13) | 0 % |
| 10⁵, 4 | 0 % (38) | 82 % |
| 10⁷, 1 | 0 % (91) | 97 % |
| 10⁷, 4 | 0 % (362) | 100 % |

  Exact forces give the same. The median energy changes by at most 0.6 % of `G · mass`.
- **On the mesh** the blobs are added to the density just before the transform, and what was there is copied back afterwards, in reverse order because pins may overlap. The picture and the gas know nothing of them. That writes to the density, so `stamp_density` follows, or every step would deposit all particles again.
- **With exact forces** the pull is the same law times the share of the mass within d, `1 − (1 − d²/R²)³`. Springs get no such share: their pull grows with the distance, and a round body pulls like a point in its middle even from inside.
- **Both agree** within 0.2 % from 20 cells on for gravity and Coulomb. With springs single places differ by up to 3 % at 20 cells and by less than 1 % from 60 cells on, because their field is huge and the mesh has single precision. Real particles scatter as much there; the mean over a circle agrees within 0.5 %.
- **Cost** per step at 8192²: nothing that could be measured for one pin with 1M particles, 0.24 ms for 16. With 8,000 bodies 0.2 ms, for one or 16. At 100M 0.8 and 1.3 ms, but the pins change where the matter is there, and with it the time of the particle pass.

### What is conserved

`Conservation` compares energy, momentum and spin with what they were after the last change that somebody made on purpose. Nobody calls it before the card of details gets its rows, and nothing is measured until then.

- **On the mesh** one fused kernel (`measure_kernel`) adds up everything in the frame of the field, half of the last kick taken back. Its first version added all particles straight to seven sums and took 7 ms, because a million threads waited for each other there. Now each thread adds up 128 particles first: 0.6 ms for the million that is looked at, of 1M particles or of 100M (0.9 ms there). It agrees with the same sums in torch to 1e-4 for every force, also with a sample.
- **With exact forces** the sum over all pairs is as much work as a step. The first frame copies the particles, the next ones solve for the forces and the table of the potential, and then 500,000 pairs are added per frame (0.7 ms of the GPU): about 130 frames for one measurement of 8,000 bodies. Above that only every so many-th body is held against all others.
- **In frames of the app** (4K, 12 blocks of 90 frames with it and 12 without, in one process), a frame that measures against the median of those that do not: -0.11 and +0.05 ms with 1M particles, +0.16 with 100M, +0.21 and +0.38 with 8,000 bodies. The slowest frame of a block, median of the blocks: -0.27 to +0.40 ms. Single frames were up to 20 ms slower, with and without, because the computer was busy with other programs.
- **A sample** has a standard error, which comes from how different the energies of the single particles are. The text says "about", and "about 0 %" for whatever could be chance (three standard errors). Each particle of a sample stands for n / (number looked at), not for the stride: with 2,000 bodies and every eleventh the difference was 0.1 % of the potential energy.
- **No number** while masses are pinned or a tool pushes, only the reason. Both do work on the matter, and nobody could tell that from a mistake.
- An exact check of the scenes, 480 steps of 1/120 s, change of the energy as a share of the kinetic: at most 0.1 % for the scenes of gravity, Coulomb and springs, all of them at 1M and each at 16M or 100M. Only "Hot plasma" shows more, because matter leaves the mesh.

### A time step that is too long

`StepGuard` looks at 200,000 particles every 60 steps: 0.74 ms on the CPU then, so 0.012 ms per frame on average. It says "Long time step: lower time scale or strength" under the force.

- **The first idea was wrong.** "More than one softening length per step" holds in every scene (4 to 12 units per step, the softening is 1.5), and there the energy stays the same within 0.0 %. Neither does the strongest cell of the field say anything: for atoms it lies inside of one, where nobody else is, and shows four times what the atoms feel.
- **What goes with a loss of energy**, over the scenes, dense disks and time scales 1 to 4:

| | silent | warns | change of the energy in 480 steps |
|---|---|---|---|
| smooth forces: strongest pull · dt / fastest speed (both of the 99.9th percentile) | up to 0.12 | above | up to 0.10: about 4 % at most, unless matter leaves the mesh; disks at 0.11 to 0.12: 10 %; 0.13 and more: 8 to 136 % |
| atoms: fastest speed · dt / size of an atom | up to 0.15 | above | up to 0.10: at most 4 %; 0.13 to 0.16: 4 to 10 %; more: 10 to 108 %, up to all of them flying apart |

- It takes the step of now, so a time scale that is raised is told about in the same frame. In a new scene of smooth forces it waits for 60 steps, because who starts at rest is turned by any pull. **What it misses:** a disk so dense that it has flown apart before that.
- Not with pinned masses. Near one of 10⁷ the number is 0.17 at time scale 1 and 0.37 at 4, but pins are as wide as the step asks for, and with these widths the matter of the table above keeps its energy.

### Atoms on a coarse mesh

With 10 cells for each atom the mesh adds 30 % (crystal) and 79 % (melting block) of the kinetic energy within 480 steps (measured in the iteration before). That is the default size on the base mesh, and on the desktop at physics x4.

- The two scenes take atoms of 20 cells, between 40 and 80 units, and so many that the crystal is as large as before: 1,000 of 80 units on the base mesh. The energy changes by less than 10 % in 480 steps there (`test_atoms_suit_the_mesh`), and by 1 to 4 % on the 8192 mesh with 4,000 of 40.
- At physics x8 even 80 units are too small. A note under the force gives the size that the mesh in use needs, or asks for smaller cells where the slider ends before that.
- **Pictures** under this force are laid on the lattice of the brush: one atom for each place where the picture is white, fewer where it is darker, none where there is no room. With the density of the slider they would lie on each other.

### A tool that nobody holds

The tools that push matter work in the same pass as the step, with eight more numbers for the kernel. Measured with the step alone, synchronised, as the 10th percentile of 600 steps, because the computer was busy and whole frames of one version differed by up to 5 ms (7 pairs, median of the differences, against the version before the tools):

| ms per step | before | nobody holds a tool | "Stir" is held |
|---|---|---|---|
| mesh, 1M | 5.53 | -0.09 | -0.09 |
| mesh, 16M | 5.78 | +0.04 | +0.04 |
| mesh, 100M | 8.62 | -0.12 | -0.11 |
| exact forces, 8,000 | 0.81 | -0.01 | +0.10 |

Whole frames, 7 pairs each, say the same but cannot show less than half a millisecond: +0.35, -0.16, -0.19 and -0.23 ms with nobody holding a tool.

## 19. Tools, gallery and choice of the solver (2026-12-31)

### All of it against `b1a01c1`, a second time

Whole frames at 4K with the interface open, 7 alternating pairs each: the median of the paired differences, and in how many pairs its sign is the same. Other programs kept the computer busy, so the pairs spread more widely than in §17, and less than half a millisecond cannot be told from nothing.

| Scene | Difference |
|---|---|
| 1M | −1.17 ms [−1.57, −0.33], 7 of 7 |
| 1M, physics x2 | −0.58 ms [−0.89, +1.31], 4 of 7 |
| 1M, physics x4 | −0.89 ms [−2.70, +0.57], 6 of 7 |
| 1M, physics and picture x2 | +0.37 ms [−1.66, +1.13], 4 of 7. Repeated once: +0.03 [−0.53, +3.05], 4 of 7 |
| 100,000 | −0.47 ms [−1.95, +2.06], 4 of 7 |
| 16M | −0.35 ms [−4.11, −0.02], 7 of 7 |
| 100M, frames 60 to 160 | −1.38 ms [−3.80, +0.65], 6 of 7 |
| 100M, frames 160 to 800 | −0.99 ms [−1.40, +1.83], 5 of 7 |
| N-body, 8,000 | −0.56 ms [−1.79, +0.98], 4 of 7; with the interface hidden −0.29, 6 of 7 |
| N-body, 25,000 | +0.02 ms [−1.35, +1.14], 4 of 7 |

- **No row is slower beyond the noise.** Only 1M and 16M are faster in every pair.
- **Single long frames at 100M.** In frames 160 to 800 some runs of both versions had one frame of 100 to 750 ms, more often the new one (the median of the pairs is +86 ms). Six runs of each on a quieter computer afterwards had none: at most 37 ms before and 47 ms now. So they came from the other programs.
- **A tool that is held**, against the same version without one: "Attract" +0.63, +0.44 and −0.12 ms (1M, 100M, N-body with 8,000), "Grab" +0.40, +0.26 and +0.14. Only the two at 100M have the same sign in 6 of 7 pairs.

### How the gallery opens

At 4K with 1M particles, where the median frame takes 8.7 ms, four times with the key and four times with the mouse. The limit was two frames, none of them longer than the median + 4 ms.

- No frame was longer than the median + 2.4 ms.
- With the mouse it is there in the next frame every time, because it is painted while the pointer is on its button. With the key too, from the second time on.
- **The first time with the key takes 7 frames**, about 60 ms, and **misses** the two. All at once it was one frame of 12 ms more.
- The gallery needs less room than the help, so it is still the largest card that makes the atlas grow, once: from 8,192 to 10,240 slots at 4K.

### Painting on a busy computer

Cards of another size are painted for as long as a frame has time. The clock was read before the first piece, so on a computer that was busy enough no frame painted any: 3,000 frames without a result. Now each frame paints at least one piece, and it takes 169 at most.

### What the pictures of all scenes showed

Twelve scenes and ten tools, offscreen at 1280x720, 1920x1080 and 3840x2160. What changed after looking at them:

- **Scenes of a fixed size** (crystal, melting block, star with a jet) reached under the cards in small windows. `SceneSpec.takes` tells the start view how much room they need.
- **Two blobs on springs** began with a bright line across each. Their orbit speeds came from a field with the pull of the other blob in it, and jumped to 0 where that is stronger. Now each turns as the springs alone ask for, and its side towards the other one more slowly.
- **Colours.** A scene without a palette kept the one of the scene before. It gets the last one that the user chose.
- **Left as it is:** particles under an isothermal gas show a grain like a fingerprint, at rest and in the moving disks of "Two galaxies".

## 20. Cards as a whole, files, settings and colours (2027-01-01)

### All of it against the versions before

Whole frames at 4K with the interface open, 7 alternating pairs each: the median of the paired differences, and in how many pairs its sign is the same. Other programs ran, so less than half a millisecond in a single row cannot be told from nothing. 50M, 100M with the physics at x2, frames 160 to 800 at 100M, and N-body with 25,000 were not measured again.

| Scene | Against `b1a01c1` |
|---|---|
| 1M | −0.82 ms [−1.72, −0.49], 7 of 7 |
| 1M, coloured by speed | −0.53 ms [−1.02, +0.14], 6 of 7 |
| 1M, physics and picture x2 | −0.07 ms [−1.23, +0.22], 4 of 7 |
| 100,000 | −0.72 ms [−2.59, +0.51], 5 of 7 |
| 16M | −0.85 ms [−1.47, +0.75], 6 of 7 |
| 100M, frames 60 to 160 | −0.83 ms [−1.18, +0.17], 6 of 7 |
| N-body, 8,000 | −0.46 ms [−0.88, +0.40], 5 of 7; with the interface hidden −0.75 [−1.15, +0.26], 5 of 7 |

| Scene | Against `33467cc` |
|---|---|
| 1M, physics x2 | −0.03 ms [−0.30, +0.80], 4 of 7 |
| 1M, physics x4 | **+0.37** ms [−0.54, +0.98], 5 of 7; repeated +0.25 [−0.30, +0.50], 6 of 7 |

- **Physics x4 misses the goal of +0.1 ms.** A third set of 8 pairs, with the versions between, says where it comes from: `e77f523`, before this section, has +0.52 (7 of 8), this one +0.50 (6 of 8), and the two differ by −0.33 (5 of 8). So it was there before. The likely cause is the newer interface: under a profiler its part of the frame takes 0.6 ms of Python, and a frame at x4 is among the shortest. The long frame of 20 ms that `33467cc` had in most runs is gone, so the means of the first two sets differ by less (+0.14 and +0.07).
- **Hiding and showing all cards:** the worst of the next 25 frames is 1.7 ms over the median with 1M particles, where it is 1.6 without (on a busier computer 3.5 and 2.6). With 8,000 N-body particles it is 3.3 to 3.6 against 1.8 to 2.2: about 1.4 ms more, where the worst frame was 6.5 over the median before. **The goal of 1.0 is missed** there. The first two frames have it: all cards are asked at once what has changed, and some of it is painted.
- **The card with all numbers:** its worst frames were +0.4 and +1.6 ms (1M), +0.9 and −0.4 ms (N-body, 8,000) against the closed card, so the goal of 0.5 is neither shown nor refuted.

### Saving while it runs

- 1M: the median frame changes by +0.27, +1.64, −0.18 and +0.27 ms in four saves, and the longest is 2.6 ms over the median in the first save, 0.7 to 2.7 in the others. Without saving it was 1.0 to 6.6 on the same busy computer, so the goal of 2 ms is not proven.
- 100M: not longer than without saving. A save takes 10 to 12 s.

### Dots and hues

- **Zooming in no longer darkens a thin scene as much.** At zoom 32, with an automatic exposure, 200,000 particles kept 0.27 of their light; now it is about 0.7. Dots grow faster (power 0.75 instead of 0.6), up to 27 pixels for a small number of particles, and the exposure does not count the height of a lone dot. The price: the blur takes 1.4 instead of 0.9 ms at 4K from zoom 32 on.
- **A dot gives the same light in every size of render cell**, within 10 %. Before, large cells lifted lone particles over their share. So at x4 with a million particles and more a lone particle is fainter than it was.
- **Dense places keep their colour.** The saturation (sRGB) of the brightest 1 % at 16M was 0.12 to 0.3; it is 0.72 to 0.93 by speed, 0.79 to 0.92 by direction, 0.69 to 0.71 by spread and 0.74 to 0.77 by charge (measured with `PURER` at 3; it is 5 now). Less white alone was not enough: the hues themselves are purer. They can give less light than white, so the difference in density inside dense places is smaller in these modes.

### How long the tests take

The suite takes 56 s on a quiet computer. Everything a user can do takes 166 s there, and took 172 to 252 s in other runs, so its limit of 170 s can fail without a change. (It is divided differently now: §22.)

## 21. The last measurement of iteration 5 (2027-01-01)

### All of it against `b1a01c1`, a last time

The code of `514400a`, whole frames at 4K offscreen with the interface open, gravity, start rectangle, frames 60 to 160, 7 alternating pairs of separate processes. The differences are medians of the paired ones, with their range and the number of pairs that were faster. Rows with 14 pairs were measured twice, because the first set was noisy; both sets count. Other programs ran meanwhile; runs in which the whole processor was more than 40 % busy were repeated.

| Scene | `b1a01c1` | Now | Difference | Goal |
|---|---|---|---|---|
| 100,000 | 9.49 | 8.51 | −0.90 ms [−2.18, −0.49], 7 of 7 | −0.3 |
| 1M | 9.75 | 8.88 | −1.03 ms [−1.31, −0.65], 7 of 7 | −0.4 |
| 16M | 9.89 | 9.32 | −0.63 ms [−0.82, −0.28], 7 of 7 | −0.2 |
| 50M | 11.24 | 10.50 | −0.79 ms [−1.48, −0.03], 7 of 7 | not slower |
| 100M | 13.97 | 13.06 | −1.06 ms [−1.49, +0.82], 6 of 7 | −0.3 |
| 100M, frames 160 to 800 | 17.13 | 16.15 | −0.80 ms [−1.62, +2.38], 5 of 7 | not slower |
| the same, 99th percentile | 23.51 | 24.14 | −0.71 ms [−1.72, +16.27], 4 of 7 | at most +0.5 |
| 100M, isothermal gas | 17.18 | 15.09 | −2.10 ms [−3.25, −1.43], 7 of 7 | −1.0 |
| the same, slowest of 100 frames | 25.90 | 21.58 | −4.61 ms [−6.04, −3.00], 7 of 7 | −3.0 |
| 1M, isothermal gas | 10.85 | 9.81 | −1.01 ms [−1.50, −0.48], 7 of 7 | |
| 1M, coloured by speed | 10.34 | 9.71 | −0.52 ms [−1.32, −0.30], 7 of 7 | see below |
| 1M, physics and picture x2 | 4.92 | 4.70 | 0.00 ms [−4.44, +0.98], 7 of 14 | not slower; the hope was −0.2, **missed** |
| 100M, physics x2 | 8.96 | 8.02 | −0.93 ms [−1.12, −0.66], 7 of 7 | −0.3 |
| 100M, physics and picture x2 | 8.80 | 8.09 | −0.66 ms [−1.54, −0.29], 7 of 7 | not slower |
| N-body, 8,000 | 4.83 | 4.86 | +0.03 ms [−1.10, +1.51], 6 of 14 | −0.25, **missed** |
| N-body, 8,000, interface hidden | 5.05 | 4.93 | −0.16 ms [−0.63, +0.60], 5 of 7 | −0.15, not proven |
| N-body, 25,000 | 6.16 | 5.69 | −0.48 ms [−0.94, +0.06], 5 of 7 | not slower |
| 1M, the laptop's settings and torch kernels, on this GPU | 4.90 | 4.74 | −0.07 ms [−0.78, +0.79], 6 of 7 | not slower |

Against `33467cc`, the version before the interface of our own:

| Scene | `33467cc` | Now | Difference | Goal |
|---|---|---|---|---|
| 1M, physics x2 | 5.14 | 5.23 | +0.10 ms [−0.61, +0.58], 6 of 14 faster | +0.1 |
| 1M, physics x4 | 4.64 | 5.19 | **+0.41 ms** [−0.65, +2.28], 3 of 14 faster | +0.1, **missed** |

- **N-body with 8,000 bodies is as fast as before, not faster.** §19 and §20 had −0.46 ms with 5 of 7 pairs, in which the range reached +0.40: that was less than it looked. A frame of 5 ms waits for Python, so what other programs do decides about it.
- **Physics x4** has missed in every set of pairs so far (§20 says why). The slowest of its 100 frames takes 8.3 ms, it was 22.7.
- **The colours of the speed** are faster than before, but the density gained twice as much. So the gap between them is wider, by 0.2 (medians) to 0.5 ms (pairs). If the goal meant the gap, it is **missed**.

### Within one run

| What | Cost | Goal |
|---|---|---|
| a tool held at 1M | −0.28 ms [−0.65, +0.18] | +0.1 |
| at 100M | +0.07 ms [−0.83, +14.90], 14 pairs | +0.1 |
| with 8,000 bodies | +0.35 ms [+0.03, +0.59], 7 of 7 slower | +0.2, **missed** |
| dragging the friction, 1M | +0.49 ms; `b1a01c1` has the same | +0.4, **missed** |
| dragging the exposure, 1M | +0.84 ms; `b1a01c1` +0.44 | +0.6, **missed** |
| dragging the friction, 8,000 bodies | +1.44 ms; `b1a01c1` +0.72 | +0.8, **missed** |
| dragging the exposure, 8,000 bodies | +1.39 ms; `b1a01c1` +1.11 | +0.9, **missed** |
| the first change of force, slowest of the next 40 frames | +8.0 ms over the median [+6.8, +9.9], 7 runs | +4.5, **missed** |
| hiding or showing all cards, 1M | slowest of 25 frames +1.55 ms over the median, without it +1.32 | +1.0 more |
| with 8,000 bodies | +3.35, without it +1.81: 1.5 more | +1.0 more, **missed** |
| the card with all numbers, 1M | slowest of 75 frames +1.95, closed +1.96 | +0.5 more |
| with 8,000 bodies | +2.62, closed +2.12: 0.5 more | +0.5 more, just met |

- The tool is measured with Attract held in the middle.
- A drag is measured in blocks of 40 frames between blocks without one, 7 rounds, `b1a01c1` right after. Its frames alone are 9.73 ms against 11.05 at 1M with the friction, and 6.31 against 6.24 with 8,000 bodies: with the mesh a drag is faster than it was, the cost is large only beside the faster frame. With few bodies it is as slow as before.
- §17 found +6.2 ms for the first change of force, in the first seven frames. In those it is +5.6 now [+4.2, +7.9]. In 6 of the 7 runs the slowest of the 40 frames comes later, near the 18th; why was not looked into. `b1a01c1` had +9.3 to +9.9.

### Start, switch, memory, tests

- **The first picture** comes after 4.8 s instead of 6.1 with 1M (the median of the pairs: −1.0 s), and between 0.8 and 1.0 s earlier in all other scenes on the large mesh. N-body: 3.3 to 3.9 s, 0.05 to 0.24 s less. The goal was 5.0 s.
- **Another solver:** 0.31 s to exact forces the first time, 0.07 to 0.10 s in both directions after that, 1.42 s from a start without a mesh to the mesh, and one of the frames after it takes 0.66 s. The goals were 1.0, 1.0 and 3.5 s.
- **GPU memory** of the whole computer: 1,063 MiB more than `b1a01c1` with 1M (the goal: at most 1,100), 37 less with 100M.
- **Tests:** the suite passes, with the laptop's profile, too. With the torch kernels forced 2 tests fail, because they are forced: one asks that Taichi is chosen on CUDA, the other calls a method that only Taichi's kernels have. The suite took 54 to 64 s in six runs beside other programs (the goal of 57 was met in two of them), the quick tests 22 to 25 s (the goal of 20 is **missed**). Everything a user can do, which has more to do than before, took about 158 and 170 s in two runs beside 3 to 5 busy cores, and 174 to 239 s in five others beside 4 to 7: its limit of 170 s is **missed** whenever the computer is busy.

### What the action test does now

- **Every tool everywhere:** each choice of each of the ten tools is used in the middle of the scene, at the edge of the world and beyond it, with the interface hidden in the middle of one drag and back in the middle of the next, and once more while the time stands still, with a single step in between.
- **Every scene with three numbers of particles:** the fewest that are offered, as many as suit it, and the most.
- **Undo of everything:** after every part, all that can be undone is undone with the interface hidden, then done again, and the state has to be the same as before.
- After each frame it also checks that no tool pulls while no button is down.
- It found nothing wrong in the program, only in itself: "Surprise me" loads any scene, and while its force was being built the script expected a button to work that the new force turns grey. That failed 7 of 24 loops of its table. Reading the code beside it did: a whole number of 400 digits in `config.json` or in the user's settings ended the program with an `OverflowError`; now it is refused like any other value that makes no sense. And no change of the energy was shown as "−0.00 %".
- 1,500 random actions with each solver passed, and so did 600 with the torch kernels and the laptop's settings, and every tool everywhere with up to 100M particles.

### Not measured

The Intel Arc laptop and a visible window. Every number above is from frames that GGUI draws into an offscreen window, with a read of its depth in place of `window.show()`.

## 22. After the last review of iteration 5 (2027-01-01)

Two reviews read the code of the whole iteration. Each finding was checked first and then repaired, and each repaired bug has a test that fails without the repair. No frame time was measured again.

### What was wrong

- **Undo between two scenes of atoms of another size** made up to seven steps with the field of the other atoms. A solver says now whether it is ready for the present law (`is_ready`).
- **Without memory for the faster solver of the 4096 mesh** the present one was left without a kernel. **With exact forces** the look at the length of a step failed if particles had been added while the time stood still.
- **Two copies of the program** overwrote each other's remembered settings. Each one writes only what it has changed.
- **A tool and a change at once:** a press in the frames before another solver, force or file took over crashed the brush or left a tool's force on. Whatever waits happens before a tool is used, and whatever begins to wait ends the drag.
- **Files:** Ctrl+S after another scene wrote over the file of the last one, and a save that failed while the program was closing was lost without a word. The file belongs to the scene now, for undo, too. Pins and a redo count as changes that the program asks about before it closes.
- **Another window in the middle of a drag** threw, clicked or opened what was held. Now it does nothing.
- **The preparation between frames** kept the old solver and its particles while the new one was made, if another edit had brought the change forward.

### The action test

Its limit of 170 s failed on a busy computer. The commands, widgets and sliders of the particle mesh are tried with the laptop's mesh now; only the situations and one walk have the large one. What nobody has used is looked up over both runs together, so the same things have to be used as before. The price: a slider or a button with a fault that only the 8192 mesh shows is no longer found by the tables, only by the situations and the walk.

All of it took 142, about 155, 155 and 163 s in four runs, and 162 s with one process more, which was given up. So there are only 7 to 28 s left up to the limit, and a computer that is busy enough will still miss it. Before, it was 158 to 252 s. The limit is the same. None of these runs was beside as many other programs as the slowest of before.

One of the four failed, for a reason of its own: Space pauses only if it is let go within 0.25 s, and a frame and its checks took longer. A delay of 0.3 s at that place gives the same message. The script presses Space again then, and counts it: once in the last run.

### Files near the limit of 450 lines

`settings.py`, `scene_builders.py` and `conservation.py` had 443 to 446. Parts of them are in `config_values.py`, `bound_scenes.py` and `measurement.py` now, and do the same as before.

### Left for the next iteration

Its forces and tools need a value for the edge of the world in `Push`, a place to change velocities before the pass over the particles, and potentials that have no field on the mesh. None of these was made in advance: their shape depends on what will use them.

## 23. The start, the gas scene and the words (2027-01-01)

A third review looked at speed and at the picture. Times: RTX 5090, 8192 mesh, 4K, offscreen, `c4045a2` against this version in alternating processes, while other programs ran.

### The start no longer jerks

The first picture came early, then one frame took 0.7 s for the kernel of the rows, and the scene jerked at 10 FPS for two seconds. That kernel is loaded behind the start card now, and the time of the scene begins when everything else is prepared, or as soon as the user presses a key or a button. Seven rounds, 1M, medians. One round before them was for warming up and is left out; there the new version was 0.25 s slower than `b1a01c1`.

| | `b1a01c1` | `c4045a2` | Now |
|---|---|---|---|
| start to the first picture | 5.46 s | 4.54 s | 5.04 s |
| start until every frame is short | not measured | 6.93 s | 6.64 s |
| frames above 15 ms while the scene moves | not measured | 27 to 30, the longest 0.65 to 0.81 s | none |
| longest frame while it stands | | | 0.15 to 0.17 s |

- Against `b1a01c1` the first picture comes 0.30 s earlier (the median of the pairs, −0.92 to +0.33, 5 of 7), and 0.63 s later than in `c4045a2`. The goal of 5.0 s is missed by a little.
- Until every frame is short it takes 0.10 s less than in `c4045a2` by the median of the pairs, 5 of 7: as good as nothing. The gain is that the scene does not jerk.
- A change from the exact forces to a mesh that has not been used yet blocks for 2.1 s instead of 1.4, and the frame of 0.66 s after it is gone: the longest is 0.16 s (3 runs each). The scene goes on there meanwhile.

### The budget of the cards

The first change of force let the interface work for 8 ms in one frame, although it has 2. Giving the widgets their places did not count, a new layout was handed over in the frame that had just painted its last piece, and the messages got the whole budget again. Now all of it counts. Seven pairs:

| Slowest of the next 45 frames | before | now | difference |
|---|---|---|---|
| first change, the interface alone | 8.24 ms | 5.19 ms | −3.19 ms, 6 of 7 |
| first change, whole frame over the median | +6.34 ms | +5.35 ms | −0.91 ms, 4 of 7: not proven |
| later changes, the interface alone | 5.60 ms | 4.94 ms | −0.73 ms, 7 of 7 |
| later changes, whole frame over the median | +4.48 ms | +4.49 ms | none |

The goal of +4.5 ms for the first change is still missed.

**Tried and dropped, because nothing came of it:**

- Messages that only move when the cards are hidden, instead of being painted anew: −0.07 ms [−2.3, +1.0] in the slowest frame with a message, 4 of 7 pairs.
- Asking all cards in one of 12 frames instead of 4 while nobody does anything: −0.03 ms in the median and −0.01 in the mean with 1M and physics x4, 8 of 14 blocks.
- Smaller pieces of a layout: the one that takes 2 ms at 4K is the upper edge of a card with the shadow of its neighbour, whatever its height. Plain ones take 0.2 to 0.4 ms.

### Gas under gravity

The star was in balance, but the reference density of a polytropic gas follows the gas, so what the jet heated grew without end. After 10 s it filled the window evenly and was dark, with 16 % of the particles gone. Now the sound speed is 0.67 of what balances it (`STAR_COLD`): star and jet fall together first and throw out shells around a bright core. The star is smaller (`STAR_RADIUS`), which brings the camera closer, and moves against the jet, so that their centre stays in the middle.

At 1920×1080 with 4M the 99th percentile of the brightness, in linear light, is 0.39 to 0.63 from 1.5 to 30 s (it was 0.11 to 0.16 from 6 s on), and no particle leaves. At 1280×720 with 4M and at 4K with 16M it is 0.43 to 0.63. Drag was tried, too: with 0.1 per second the gas shrinks to a dot within 30 s.

### Words and menus

- The menu behind the three dots shows all of its rows where the window has room. It hid the last three, Quit among them. Where it has to scroll it ends in the middle of a row. A row that says what it does next ("Hide the panels") has no tick.
- Choosing a scene says nothing while its card shows the name. What came of opening a file or of another solver takes the place of its announcement. A picture says its folder, not the whole path. No text on the screen names `config.json` or a key of it any more.

### Tests

3,401 passed and 5 skipped on the default profile (56 to 76 s, and 101 s when the computer was busiest), 3,392 and 14 on the `xpu` profile. The action tests found nothing, but `test_they_end_in_time` failed in two of three runs: 172, 177 and 157 s, with a limit of 170. Two runs of `c4045a2` in between took 184 and 170 s, and the first of them failed, too. So it is the busy computer and not this change. The limit stays as it is.

## 24. Reflecting walls (2027-01-01)

The user wanted walls that reflect, above all for Lennard-Jones atoms, which fly apart in an open world. They are an option, off by default: a square box in the middle of the world. Nothing wraps around, and the field does not know of them.

### In the particle pass

- After the drift, a particle outside the box is folded back in closed form, however often it crosses the box in a step (`taichi_particles._thrown_back`; `interface.reflect` is the same with torch and for the exact solver). Each step takes the factor `bounce` once per axis.
- Only particles slower than `TOO_FAST` (1e30) are folded. On CUDA `ti.max(NaN, low)` is `low`, so one with an infinite speed would stay at the wall for ever and spoil every sum. Now it is parked, as before.
- Off means a box as large as the mesh and a bounce of -1. One pass over 1M particles is then the same as before to the last bit: 12 combinations of kernel, gas, tool and charge.
- Five more kernel arguments, 45 of the 64 that Taichi 1.7.4 allows.

### The box (`physics/box.py`)

- The walls come in with 4,000 units per second each, or 300 where atoms need time to make room: a crystal that is cut at once gets 5 to 15 epsilon per atom. They begin around the matter and not at the edge of the world, from where they would need 7 seconds. `ParticleStore.extent` says where it is, some frames later and without a wait. The few outermost particles are folded in at once.
- They go out at once, and an empty world has them at once. While the time stands still they do not move, but they may be put around the matter: until the next step a few particles can then be outside of them.
- The side they have now is part of a snapshot and of a file (`SavedState.walls`; missing in older files: no walls).

### Gas at a wall

The smoothed density misses the half that would be behind the wall, so the pressure pushed gas against it: 1.49 times (isothermal) and 1.55 times (polytropic) the mean within 5 units of a wall, and 1.11 and 1.12 in the corners. Divided by the smoothed box, it is 1.00 at the wall and 1.02 or less in the corners (200,000 particles in a box of 1,000 units, mesh cells of 4 units, 2.5 s).

### Speed

Whole frames at 3840x2160, offscreen, cards open, RTX 5090, 7 alternating pairs of processes; medians in ms. Other programs ran, and disturbed runs were repeated.

| | `9da05b7` | walls off | median of the pairs |
|---|---|---|---|
| 1M | 8.20 | 8.21 | +0.00 |
| 100M | 12.40 | 12.47 | +0.11 |
| 1M, physics x4 | 4.61 | 4.79 | -0.16 [-1.30, +1.29] |
| exact forces, 8,000 | 5.18 | 5.14 | +0.09 [-9.27, +1.25] |
| 1M, isothermal gas | 9.69 | 9.71 | -0.06 |
| 4,000 atoms | 9.55 | 9.46 | -0.10 |
| 1M coloured by speed | 9.83 | 9.95 | +0.06 |

The rows with x4 and with exact forces scatter by more than the limit of 0.3 ms, so they only show that nothing large has changed.

| Walls on against off | off | on | median of the pairs |
|---|---|---|---|
| 1M, box of 4,096 | 8.92 | 8.96 | +0.05 |
| 100M, whole world | 12.50 | 12.55 | +0.03 |
| 1M, isothermal gas, box of 4,096 | 9.83 | 10.11 | +0.18, 6 of 7 |

The gas pays for the correction at the walls.

### The settings

The new section Boundary needs a header. They are 31 units high now, not 38, or the settings would scroll in a window of 900 lines. It is the first section to be folded where there is no room for all, which is so at 1440 lines and at 4K, too.

## 25. Hold, wheel and dots (2027-01-01)

The user wanted to grab particles and let them go, to change density and size with the wheel, and to know why some particles are large and fuzzy and others single pixels.

### A hand that holds (`physics/hand.py`)

- Grab had Follow and Calm down. Follow is called Sweep now, and Hold is new and the default: who is in the circle at the press stops, moves with the hand, and goes on after the release as it did before or from rest (`controls.let_go`).
- Who is held is written into its own velocity, times 2^64. So it goes along through sorts and deletions, needs no list and no wait, and the old speed comes back. A particle counts as held from 2^40 up to 1e35, and only while a hand holds something: otherwise the limit that the kernels get is infinite, every pass gives the same bits as before, and a free particle may be as fast as it likes. An infinite speed is parked, not held.
- The held skip force, friction and drift, but are part of the density. Whoever reads a speed (colours, conservation, the step guard, orbits) sees 0.
- Ways are whole multiples of 2^-10 units, so that what is held keeps its shape however long it is carried. Atoms go half their size per step at most and catch up. Nobody is carried out of the world or through a wall.
- Whatever ends a drag lets go: release, Esc, another scene, force or solver, undo, clear. So does saving. A hold is one level of undo.

### The wheel

- Ctrl changes the density of what a tool adds or the strength of one that pushes (x1.3 per notch), Shift the size (x1.2). The pointer says for 0.8 s what came of it, or why nothing did. Like the sliders of the brush this is no edit, so undo does not know it.
- The keys are asked for with `GetKeyState`, on both sides of the keyboard; AltGr counts as none. Spreading two fingers on a touch pad has to go on zooming. That Windows leaves the key up then is an assumption: nobody has tried it on a touch pad.

### Dots

They looked fuzzy because a dot was a plain Gaussian, and different from scene to scene because its size followed the number of particles steeply.

- **The rim:** the table of colours ends the light of a dot within about a pixel (`footprint.edge`, `tone._rim`). It lies where a dot gives nearly the same light as with the fading: within 10 %, at zoom 1 to 20 and render x1 to x4. The dots of a million are too small for it and look as before.
- **The size:** the same stroke among 200,000 and among a million differs by 1.6 in the width of its dots; it was 2.9. It follows the number of particles with a time constant of 0.15 s, and jumps only with another scene or an undo.
- **By hand:** `dot_size`, 1.3 to 12 screen pixels across (three standard deviations). `display.POINT_SIZE` is gone, and the error message says what to use. Large dots in a scene of many millions cover everything: the picture gets bright and smooth.
- Atoms have dots of 0.22 sigma instead of 0.15. The renderer asks the force for the size of a particle (`Potential.grain`).

A review of the dots found one mistake that mattered: with the smaller dots, up to 224,000 charges got the mean colour of their neighbourhood and turned grey where both signs are mixed. Now the number of particles decides that (`color_modes.LONE`). Two small ones are fixed as well: atoms changed their size all at once when their number passed 100,000, and zooming out from a million made a new table of colours with every notch.

### Speed

Measured once for the whole iteration, before the merge: see the end of §26.

## 26. Springs between neighbours (2027-01-01)

The user wanted blobs of particles on a square or hexagonal lattice, with springs only between adjacent ones, which let go beyond a maximum distance: two blobs that collide may stick, and may throw something out. The springs of before joined every particle to every other one. They are gone, because two forces called springs would confuse.

### Who is joined to whom (`ParticleStore.ties`)

- Each particle knows its body and its place on the lattice of that body. Two of one body whose places are adjacent are joined while they are close enough; any other two only push each other and cling a little. On a square lattice the diagonals count as adjacent, or it would have no resistance to shear and fold into a hexagonal one.
- So there is no list of bonds, and nothing to repair after a sort, an erasure, an undo or a file. What follows from it: a spring that has let go holds again if the two come back.
- Whether blobs stick depends on speed, place and stickiness, not on dice. What the user called a chance is that.
- One press of the brush, one throw or one picture is one body. Its lattice begins where the button went down and is turned with the block or the line. Places closer than 0.8 spacings to a particle stay empty. While the button is down the body stands still, whatever hits it.

### The law (`taichi_near.pair`)

- With `x = r - rest`: `k x` while two are too close, `k x (1 - (x/w)^2)` beyond, 0 from `w` on. `w` is the maximum distance less one spacing; for two that are not joined at most 0.4 spacings, and their pull is multiplied by the stickiness. The damping acts along the line between the two, so momentum is conserved.
- Closer than one spacing, `5 k (1 - r)^2` is added to the push, in spacings. The prototype also divided that by r. Then a heavy blob on a floor gained energy until it exploded, with a third of the substep, too. Walls that put a particle on the wall, instead of folding it back, did the same: in a corner many came to lie in one point.
- Two in exactly one place have no direction. The one from the lower slot goes left.

### Substeps (`kernels/near.py`)

- A step is cut into as many substeps as stiffness, damping, stickiness above 1.5 and the fastest particle need, at most 32. Where 32 are not enough, the step gets shorter, so the time goes slower, and a note under the force says so. With the usual springs at rest that begins at a time scale of 5.7.
- Nobody goes further than 0.15 spacings in a substep, or he would jump over others. That is 6,912 units per second in a whole step with the usual settings. The step is so short that somebody 1.15 times as fast as the fastest one could be followed: in the scene Spring blobs, as it begins, from a time scale of 3.6 on. At first the speeds were cut instead, without a word, and the scene lost momentum when the time ran faster. They still are for whoever is faster than 10,000 units per second and would hold up the time for all others, and for the one to three frames until a sudden jump is known.
- The top speed comes from the steps before, without a wait. Whoever makes particles fast says so (`NearForces.hurry`, `changed`).
- Every four substeps the particles are sorted into cells so large that whoever can touch a particle in the meantime is in its own cell or one of the eight around it. In a cell with more than 128 particles, eleven times as many as at rest, each looks only at every second, third ... of them, which bounds the work in a heap. Which ones is the same seen from either of two (their places in the run add up to a multiple of that number), so momentum is kept within 1e-5. The first version stopped after 256 in a row of three cells. Then everybody missed those on his right: a heap of 20,000 at rest flew off to one side by itself, at 1,480 units per second after three steps.
- Walls press springs together to half of their area at most (`Box.least`), and a note under the box size says so. Without that limit 25,000 particles in a box of 500 units fell into clumps and never came to rest. At half their area only those right at a wall still bounce, in every substep.
- The kernels work in `ti.ndarray`s of their own, the same on every device, about 75 MB for a million particles. Taichi does not give that memory back, so there is one set for the whole process, made when springs are first used.

### Around it

- The engine asks `engine.mover`, which is `NearForces` or the solver. So both solvers give the same motion, up to the rounding, which a collision amplifies: until shortly after the first hit they agree within 0.05 units.
- Another scene, a restart of one, or a file with the former springs becomes one body at rest: a particle for each place of the lattice that has one near it (`lattice.lay`). If there are more places than room, the spacing grows. The scene Spring blobs has fewer particles if they do not fit with the chosen spacing: laid closer than they rest, they burst.
- No gas, pins, force range or stream. The energy is not measured, momentum and spin are.
- The spacing is only for an empty world. "Back to the usual settings" leaves it out as long as there are particles.
- Compiled in the warm-up, the kernels made every start 1.1 s longer, with a warm cache, too. Now that happens when springs are chosen, a part per frame, or in the warm-up of a program that starts with them.
- At rest the particles tremble by about 0.2 units per second, and that had all the colours of the speed. With springs the scale ends at 0.5 % of the speed of a throw over one radius, or above.

### What blobs do

Looked at in pictures: two blobs of 2,500 particles with the usual settings, which meet a little off the middle. By their speed towards each other, as a part of the speed of sound (1,697 units per second):

| | 0.1 | 0.3 | 0.5 | 1 | 2 |
|---|---|---|---|---|---|
| hexagonal | bounce | stick | stick | pieces | pieces |
| square | hang together | part, a few change sides | part, a few change sides | one lump | pieces |

A throw over one radius has half the speed of sound. With a stickiness of 1 blobs stick clearly less often. What flies off is mostly clumps; single particles were 0 to 3 per collision, and not clearly more with less stickiness.

### A fault of the laptop's path

With Taichi on Vulkan, blobs burst when they were let go: whoever was held or being painted got a random speed. `store_kernel` left out the speed of those that are held. Taichi 1.7.4 copies an array of torch's to the device only if the kernel reads it, and all of it back if the kernel writes to it (`runtime/gfx/runtime.cpp`). The kernel now reads the old speed and writes it again. `tests/headless_vulkan.py` paints, holds and throws that way, twice, because the memory is only stale the second time.

### What the tests hold

The sum over all pairs with NumPy, particle by particle; momentum within 1e-5; a blob at rest keeps its shape, and a square comes back after a shear; without damping the energy of a collision stays within 2 % of the motion; at the ends of the ranges of stiffness, damping, reach and stickiness, in both lattices and at a time scale of 0.2, 1 and 10, a collision gains at most 5 %; a heap of up to 25,000 on a floor gains none; 40,000 on top of each other burst without moving as a whole.

The long run of all actions had not been adapted to these springs until the end: it looked for a mesh, a range and a softening with them. Now it passes, with both lattices and the ends of the spacing, but for `test_they_end_in_time`: 177 and 199 s with a limit of 170. Master took 186 s right after, so that is the busy computer. Walks of 1,500 random actions found nothing with either solver.

### Speed

Measured once for the whole iteration, before the merge: `a422613` against `9da05b7` on the RTX 5090, whole `App.frame` at 3840×2160, offscreen with the cards open, 8192² mesh x1. Seven alternating pairs of separate processes, 100 frames each, no repeats. In brackets the range of the pairs. Another program of the user took the GPU now and then.

| ms per frame | `9da05b7` | `a422613` | median of the paired differences | goal | met |
|---|---|---|---|---|---|
| 1M | 9.35 | 9.31 | +0.07 [-0.48, +0.50] | +0.3 at most | yes |
| 100M | 12.82 | 12.63 | -0.18 [-0.33, 0.00] | +0.3 at most | yes |
| 100M, slowest of 100 frames | 18.78 | 19.09 | +0.45 [-1.01, +1.10] | +1 at most | yes |
| 1M, isothermal gas | 9.93 | 10.02 | +0.09 [0.00, +0.21], never faster | +0.3 at most | yes |
| 4,000 atoms | 9.77 | 9.81 | 0.00 [-0.25, +0.27] | +0.3 at most | yes |
| exact forces, 8,000 | 5.16 | 5.64 | +0.29 [-1.11, +1.33] | +0.3 at most | **not decided** |
| 1M, walls on, against none | 8.71 | 8.62 | +0.02 [-0.59, +0.46] | +0.3 at most | yes |
| 1M, a hand holds still, against none | 8.67 | 8.67 | +0.03 [-0.38, +0.33] | +0.3 at most | yes |
| 1M, a hand carries, against none | 8.67 | 9.01 | +0.37 [-0.40, +0.58] | +0.3 at most | **no**, by 0.07 |
| start until the first picture, 1M | 5.40 s | 5.37 s | -0.15 s [-0.67, +0.14] | not later | yes |

Springs have nothing to be compared with. Two blobs with the usual settings, 5 runs of 200 frames each; 1M with a spacing of 7, or they would not fit. Fast: each goes at the other with the speed of sound. The goals were estimates.

| ms per frame | median | slowest frame, median of the runs (of all) | goal | met |
|---|---|---|---|---|
| 12,000 at rest | 7.45 | 13.0 (35.4) | 6 | **no** |
| 12,000 fast | 7.15 | 10.5 (23.9) | 6.5 | **no** |
| 100,000 at rest | 6.43 | 9.3 (11.5) | 6 | **no** |
| 100,000 fast | 6.95 | 10.9 (12.1) | 7 | yes |
| 1M at rest | 6.80 | 10.0 (28.4) | 7.5, and 16.7 at most | yes |
| 1M fast | 7.88 | 10.3 (11.3) | 10, and 16.7 at most | yes |

- The first choice of springs, from 1M under gravity: 6 long frames, 1.15 s in all, the longest about 375 ms. Without Taichi's cache 4.1 s, the longest 1.6 s (one run). Later choices: one frame of 13 to 16 ms.
- After these measurements the springs got the step for fast particles, the other rule for full cells and the limit for walls (`2449610`). That version against `a422613`, in alternating pairs: 12,000 at rest +0.59 ms in 4 pairs [+0.11, +1.23], and +0.06 in 9 more [-8.00, +1.39]; 1M at rest +0.15 in 4 [-0.76, +1.50]; 1M fast +0.17 in 4 [-17.62, +1.55]. So less than what other programs make of it. The step alone takes the same with 12,000, about 0.1 ms more with 1M at rest and 0.2 to 0.4 more in a fast collision. In these runs 12,000 at rest took 6.0 to 6.6 ms, still over the goal. The other rows were not timed again.
- Not measured: physics x4, colours by speed, strokes and dot sizes, 1M loose springs on top of each other, springs in the hand, memory, and the time until all frames are short after a start.

### Not tested

- The Intel Arc. Only its path ran here, with Taichi on Vulkan on the RTX 5090, torch on the CPU or CUDA, and up to 100,000 particles.
- A file with springs goes around "Getting ready: springs", by reading. If it has the first ones since the start, one frame may take about a second.
- Painting over the edge of another blob gives a small jolt: nobody moved more than 4.5 units in the one case that was looked at.

## 27. Temperature, the user's own scene and the colours of blobs (2027-01-01)

Two critics looked at iteration 6. They found no blocker and five majors, which are repaired here, with three of their ideas and the smaller findings that took a few lines: atoms could not be warmed, the colours of speed came too late for a collision, W put up walls that nobody saw, springs compiled more than they need, and nothing started a scene of the user's again.

### Atoms at a temperature (`physics/thermostat.py`)

- After each step every atom keeps the part `c = exp(-0.5 sqrt(epsilon) / sigma * dt)` of its speed and gets as much back by chance as the temperature asks for, so the mean of `v^2 / 2` goes to `temperature * epsilon`. These are a few torch operations after the step and not in a kernel: both solvers and both backends have it at once, and off it costs one comparison.
- A drag takes a part of the speed in the same step. The bath gives that back as well, or atoms that are to boil stay a crystal: in the first version they had 0.29 of the temperature asked for at a drag of 1.
- The tests hold that mean within 10 % at 0.1, 1 and 2, and at 1 with a drag of 1, in the last 5 of 15 seconds, with both solvers. At 0.1 the crystal stays, at 2 half of the atoms are more than two sizes from their places.
- A prototype on the CPU (295 atoms, a box of 1,500 units) came out 2 to 9 % too cold. It was still a crystal at 0.1 (5.6 neighbours each), looser at 0.6 (4.3), and boiled at 1.5 and 2. The help says that atoms melt from about 0.4 on and boil from 1 on: nobody has measured these two limits.
- Energy and momentum are not compared meanwhile. Who is held or parked keeps his speed.

### The colours of a collision

- The scale of a speed followed the fastest particles with the same delay up and down, so a collision was over before it had more than one colour. Up it takes 0.03 s now (`density.RISE`), down as long as before. In the test the speeds jump from 64 to 850: from 0.2 s on at most 10 % of the particles are beyond the end of the scale.
- A scale that goes up quickly would also show the last trembling of atoms at rest, so it has the lower limit that springs already had.
- **Blob** is a colour mode for springs only. The hue follows from the number of the body in steps of the golden ratio, so blobs that are made one after the other never look alike, and the pieces of one keep its colour. Where several are mixed it is grey.
- Automatic shows the speed of atoms with the mesh solver, too: they keep their distance, so their density is the same everywhere.

### Walls in view

- W lets the walls light up for half a second and sends the camera to them if they are not all between the cards. It always says how wide the box is: in the start view at 1920x1080 all four were outside. While a tool is at work the camera waits for its end, because it would drag along what the hand holds.
- G shows the box together with the particles, and the particles alone if the camera stands there already.
- Walls that the user has put up stay, with their size and bounce, when he loads a scene that has the present force. The app had offered him such a scene for his atoms, and it took them away. Any other scene without walls takes them away, and says so.

### The user's own scene (`ui/own_scene.py`)

- Whoever adds something to an empty world begins a scene. Its start is a snapshot of the moment after the last thing that was added, so a blob that was thrown is in flight already, and T begins again with the same places and speeds, to the last bit. What is painted into a scene from the gallery leaves the start of that one alone.
- T restores the snapshot, with the force, the spacing, the size of the atoms and the pins of then, or the blobs would be torn apart. Everything else keeps its present value: that is what T is for here. It is one level of undo.
- Every start has a number of its own, and the scene carries it through undo. If an undo or redo leads to a scene with another number than that of the start, the moment that is there again becomes the start: else T would bring back a throw that had been undone. A mass that is pinned counts as something added.
- B keeps any other moment. There is one start, of at most a quarter of `UNDO_MEMORY_MB`, which comes on top of that, and without undo there is none. If the solver is another one, or an undo has led to an empty world, T says so and changes nothing, and Clear does not promise it.
- The start is not in a saved file. After one has been opened, T brings back the scene that was chosen before, as it always did.

### The hand and the wheel

- After a hold, **Thrown** gives all particles the velocity that the hand had in the last 0.1 s, measured in the time of the simulation, and no more than three times the typical speed of the scene, as with Sweep. A hand that rests gives none, nor does one while the time stands still. Esc lets go without a throw.
- Ctrl and the wheel did nothing over Paint and Throw with atoms, and nothing with springs once there were some. Now they change the heat and the stiffness. What can be 0 changes by a twentieth of its range per notch, or no factor would lead away from there.

### Less to compile

- A step of the springs has an even number of substeps, so the groups of 1 and 3 are never used: four kernels instead of six. The price is one substep more wherever the law asks for an odd number.
- Back from springs to gravity the field kernel was made anew although it was still there. Now it stays if softening and range are the same.
- Taichi 1.7.4 writes the source code of every statement and expression into a text in case it fails. `runtime/taichi_texts.py` leaves only the file, the line and the function. The kernels and the names of their files in the cache stay the same. Any other version of Taichi is left alone.

### Tests

- The last run: 862 passed and 2 skipped, and in the three processes beside it 1,592 on the CPU, 489 and 974, with 4 skipped. With the profile of the laptop 89 of those for the machine passed and 7 were skipped. The ten action tests passed in 183 s.
- The action script compared the number of the user's own scene after everything had been undone and done again. After an undo its start gets another number, which nobody sees, so the script now asks only whether the scene is an own one.
- 1,500 random actions: no failure with the mesh. With exact forces the first walk failed ("particle outside the mesh or the walls"), and so did 2 of 12 short repeats. It was the check: atoms that fly apart can leave the world, come back before they are deleted, and leave again in just the step that the script looks at. Now it follows them through every step. After that the walk of 1,500 and 9 short repeats passed.
- The action test has a limit in frames now, a tenth above what was counted, and not in seconds: it failed whenever the computer had something else to do. Over 300 s it still fails, because then something hangs.
- The test of springs on another mesh ends after 90 steps, not 120. From step 80 on two runs on the same mesh part, too, because the GPU never adds up in the same order twice. The tolerance is the same.

### Speed

One set of 7 alternating pairs of `a69f39c` against `23129f4`: RTX 5090, whole `App.frame`, 4K, offscreen, cards open, mesh 8192. Medians in ms; the brackets have the range of the pairs. The last repairs came after it and change no kernel and no picture.

| What | `23129f4` | now | median of the paired differences | goal | met |
|---|---|---|---|---|---|
| 1M, gravity | 8.88 | 8.74 | 0.00 [-0.22, +0.22] | not slower, beyond 0.3 | yes |
| 1M, gravity, physics x4 | 4.67 | 4.66 | -0.24 [-0.85, +0.64] | not slower, beyond 0.3 | yes, but it scatters |
| exact forces, 8,000 | 5.27 | 5.00 | -0.08 [-1.19, +0.41] | not slower, beyond 0.3 | yes, but it scatters |
| 4,000 atoms, temperature off | 9.66 | 11.00 | +1.19 [+0.92, +2.22] | not slower, beyond 0.3 | **no** |
| the same, coloured by density on both sides | 9.67 | 9.69 | +0.01 [-0.13, +0.22] | | |
| 12,000 springs at rest | 5.72 | 5.68 | -0.01 [-0.78, +0.14] | not slower, beyond 0.3 | yes |
| 1M springs in a fast collision | 7.88 | 7.90 | -0.01 [-0.50, +0.23] | +0.3 at most | yes |
| first choice of springs, warm cache, all frames together | 1,326 | 708 | -618 [-650, -540] | 800 at most | yes |
| first frame back to gravity, 1M | 28.4 | 10.3 | -17.9 [-22.4, -16.0] | 15 at most | yes |
| first picture, 1M | 6,670 | 5,970 | -730 [-1,090, -630] | 300 sooner at least | yes, but no gain shows at physics x4 |
| 4,000 atoms, temperature 0.4 against off | | 11.01 against 11.00 | +0.03 [-1.20, +0.74] | +0.3 at most | yes, but it scatters |
| 1M springs at rest, coloured by blob against by speed | | 8.49 against 8.02 | +0.86 [-11.30, +1.47] | +0.3 at most | **no** |

- **Atoms.** The step is as fast as before. The picture costs more, because atoms show their speed by themselves now and a picture of the speed needs a second sum per cell, blurred like the first: 0.6 ms more at 4K with dots as large as those of atoms (sigma 8.8), and the steps from there to the colours. That is accepted: the frame stays far below 16.7 ms, and with the density all atoms look alike.
- **Tried and taken back:** to hand that picture over as three numbers in a texel (`color_modes.few_shades`), as with exact forces. The row was timed again with it and was no faster: +1.58, and +1.54 in the 4 pairs that nothing disturbed.
- **By blob.** In the first set 5 of 7 pairs were disturbed, so this row was timed again. There the 3 pairs that nothing disturbed gave +0.86 to +0.98. It has a third sum per cell, and its picture goes over with two numbers in a texel; how much either costs was not measured. Nobody gets these colours without choosing them. Springs have no charges, so speed is what they are compared with.
- Other programs used the computer during both sets. Where a row scatters, a loss of some tenths is not excluded.

A critic timed 100M particles under gravity from the start rectangle before this iteration: the step takes about 1.8 times as long after 1,000 steps as at the start, because the particles clump. No cheap cure is known.

### Left out

- A view that follows the matter: how that feels cannot be judged without a window. W, G and T make it less needed.
- Warming with the hand: it needs a limit for the speed, and has to warn the springs.
- Slow motion on a key, the path of a throw, trails, copying a piece.
- The Intel Arc and a visible window: still not tested.
