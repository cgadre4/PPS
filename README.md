# PPS

Personal particle physics simulation projects.

- `Particle Mesh/`: an interactive 2D particle sandbox on the GPU, described below
- `Ep1/`: early particle simulation / YouTube tutorial work

## Setup

Run once per machine from the repo root. It detects the GPU (NVIDIA → CUDA build, Intel Arc → XPU build, otherwise
CPU) and installs the matching PyTorch build with uv:

```bash
uv run --no-project setup_env.py
```

Then start the sandbox:

```bash
cd "Particle Mesh"
uv run python main.py
```

With an NVIDIA card, the first start takes about 20 s longer, while the GPU kernels are compiled.

## Particle Mesh

Up to 100 million particles (on an RTX 5090) that attract or repel each other: gravity, Lennard-Jones, springs or
Coulomb charges, with optional gas pressure. There are two solvers: a particle mesh for many particles, and exact
pairwise forces for up to 25,000. The world has open edges: what leaves it is gone.

### Controls

| Input | What it does |
|---|---|
| Left button | click: one disk of particles. Hold or drag: spray more (Spray rate, disks per second) |
| Right button | erase |
| Wheel, Ctrl + left drag, up/down arrows | zoom, out until the whole world is in view |
| Middle drag, Space + left drag | pan |
| Ctrl + right drag | brush size |
| Space | pause, and go on. You can paint and erase meanwhile |
| N or . | one step |
| - and + (or J and K) | slower, faster |
| Ctrl + Z or U | undo: painting, erasing, an image, another force, clear, restart |
| Ctrl + Y or Y | redo |
| C | remove all particles |
| T | start again with the same scene |
| G | fit: show all particles |
| R | reset the view |
| P, F | potential view, force arrows (particle mesh only) |
| V | what the colours stand for: density, speed, direction, spread of the velocities, charge. Automatic: the charge if there is one, the density with the particle mesh, the speed with N-body |
| Left/right arrows | colour palette |
| E | automatic exposure: the densest places are just below white, and the colours of the potential cover what is on the screen. Off: both stay as they are |
| M | show or hide the panel; twice puts it back at the left edge |
| F1, H, ? | list of all keys |
| Esc | end a drag; twice in a row: quit |
| Ctrl + Q | quit |

The bar in the lower right corner shows the colours from the lowest to the highest value; the numbers are in the panel under
VIEW. Everything else is in the panel, too: what the colours show, palettes, exposure and contrast, forces and their strength, time scale, drag, gas, spawning from an image, resolution and
frame rate cap.

What the brush paints depends on the force:

- **Gravity, springs:** a disk that turns and holds its size (Spawn velocity 1).
- **Coulomb:** positive charges, which push each other apart. The panel's Paint buttons switch to negative or mixed ones.
- **Lennard-Jones:** a piece of crystal, about 40 particles with the default brush, wherever there is room. A held brush
  fills every place once.

**Gas** pushes back when it is compressed. Its sound speed is relative to how fast things move in the scene, so 0.5 does
something visible with a hundred thousand particles and with a hundred million. A sound that is too fast for the time step is
slowed down, and the panel says so.

### Resolution

Two multipliers trade detail for speed. The panel's RESOLUTION buttons change them while the app runs; the particles
stay where they are.

- **Physics x1, x2, x4, x8** makes the cells of the physics mesh that many times as large. On the desktop that is
  8192 x 8192 cells at x1, 4096 x 4096 at x2, and so on, over the same world. It costs accuracy at short range: between
  particles less than about two cells apart, the force is too weak and points slightly wrong. Larger cells push that
  distance out, so clumps come out softer; forces over longer distances stay the same. Lennard-Jones needs a sigma of
  about 20 cells. The default sigma of 40 gives that up to x2 on the desktop, and only 10 cells at x1 on the laptop.
- **Render x1, x2, x4** makes the cells of the picture that many screen pixels wide. It changes only what you see: the
  picture gets coarser. Its brightness stays the same, except that single particles look bigger. It works with the exact
  solver, too.

Milliseconds per frame on an RTX 5090 with a 3840 x 2160 picture, gravity. They were measured without a visible window,
so the real ones may differ. 8.3 ms are 120 frames per second.

| Physics | Render | 1 million | 100 million |
|---|---|---|---|
| x1 | x1 | 9.8 | 17.8 |
| x1 | x2 | 8.5 | 16.1 |
| x2 | x1 | 5.3 | 11.6 |
| x2 | x2 | 4.0 | 9.7 |
| x4 | x1 | 5.1 | 8.5 |

### Settings

`Particle Mesh/config.json` is read at start-up. If something in it is wrong, the app stops with a message that lists
every problem. `profiles` holds what differs per machine: `cuda` for NVIDIA cards, `xpu` for Intel Arc.

| Key | Meaning |
|---|---|
| `display.WIDTH`, `HEIGHT` | window size in pixels |
| `display.FPS_TARGET` | one frame simulates 1/`FPS_TARGET` seconds |
| `display.FPS_CAP` | most frames per second; `0` is no limit, `null` is the same as `FPS_TARGET`. Every frame simulates the same time, so above `FPS_TARGET` the simulation also runs faster |
| `display.HOLD_UPLOAD_HEAP` | `"auto"` fills about 200 MB of GPU memory that slow down the picture's upload otherwise, which about halves the frame time at 4K with a few million particles. Only on NVIDIA cards under Windows without Resizable BAR. Other programs cannot use that memory meanwhile; `false` turns it off |
| `display.POINT_SIZE` | radius of the smallest dot for a particle, in screen pixels. `"auto"`: 2 with up to 100,000 particles, less with more, single pixels from 700,000 on |
| `simulation.initial_particles`, `MAX_PARTICLES` | particles at the start, and at most |
| `simulation.START_SCENE` | `"two_disks"` (two galaxies that fall past each other) or `"rectangle"` (evenly filled) |
| `simulation.SOLVER` | `"pm"` (particle mesh) or `"nbody"` (exact, at most `NBODY_MAX_PARTICLES`; starts with `NBODY_INITIAL_PARTICLES`) |
| `simulation.UNDO_MEMORY_MB` | GPU memory that undo may use; 100 million particles need 1700 per level. `0`: no undo |
| `simulation.PHYSICS_CELL_MULTIPLIER`, `RENDER_CELL_MULTIPLIER` | the resolution at the start, see above |
| `sliders` | `[lowest, highest, start value]` of every slider |

### More

`Particle Mesh/AGENTS.md` describes the architecture, the tests and the benchmark tools. `Particle Mesh/AUDIT.md` holds
what was measured and tried.

```bash
cd "Particle Mesh"
uv run pytest         # about a minute
uv run ruff check
```
