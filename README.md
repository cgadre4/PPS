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

With an NVIDIA card, the first start takes about 25 s longer, while the GPU kernels are compiled.

## Particle Mesh

Up to 100 million particles (on an RTX 5090) that attract or repel each other: gravity, Lennard-Jones, springs or
Coulomb charges, with optional gas pressure. Springs join neighbours to soft blobs, which stick or break when they collide.
There are two solvers: a particle mesh for many particles, and exact pairwise forces for up to 25,000. One can change between
them while a scene runs. The world has open edges: what leaves it is gone. Or it has walls that throw everything back.

Gravity and the electric force fall with 1/r here. That is their law in two dimensions, where a field spreads over a circle and
not over a sphere. In space it is 1/r².

| | |
|---|---|
| ![Two galaxies after their first meeting](docs/galaxies.jpg) | ![The same a little later, coloured by direction](docs/direction.jpg) |
| 16 million particles: two galaxies have fallen past each other | A little later, coloured by the direction of motion |
| ![The potential with contour lines and force arrows](docs/potential.jpg) | ![8,000 particles with exact forces](docs/exact.jpg) |
| The potential with contour lines, and the forces | 8,000 particles with exact forces, coloured by speed |
| ![The gallery over a spiral galaxy](docs/gallery.jpg) | ![A droplet of atoms has hit a crystal](docs/crystal.jpg) |
| The gallery of twelve scenes | 4,000 atoms: a droplet has hit a crystal |

### Controls

| Keys and mouse | What they do |
|---|---|
| Left button | **Use the tool**, which is Paint at the start |
| Right button | **Erase**. All particles under the brush, whatever the tool is |
| Middle drag, Space + left drag | **Pan** |
| Wheel | **Zoom to the pointer**. Out until the whole world is in view |
| Ctrl + wheel | **Density, heat or strength**. Of what the tool adds, or how hard it pushes. Paint and Throw change the heat of what they add with atoms. With springs they change the stiffness, or the spacing as long as the world is empty: upwards is denser. The pointer says what came of it. It counts at once, also while you paint |
| Shift + wheel | **Size**. That of the brush or of the picture, or the mass of a pin |
| Ctrl + left drag, Up/Down | **Smooth zoom**. The drag about where it began, the keys about the pointer |
| Ctrl + right drag | **Size, or mass of a pin**. The size is that of the brush, or of the picture |
| Shift + drag a slider | **Fine steps** |
| Double click a slider | **Back to its default** |
| Click its number | **Type a value** |
| 1 | **Paint**. Click: one disk of particles, or a ring, a block, a line or a cloud. Hold or drag: spray more (Spray rate, disks per second) |
| 2 | **Erase**. For the left button, too |
| 3 | **Picture**. Click: a picture made of particles, more of them where it is brighter. Its settings are the file, how high it is on the screen, and particles per pixel |
| 4 | **Move view**. The left button pans |
| 5 | **Attract**. Pulls everything under the brush towards its middle |
| 6 | **Repel**. Blows everything under the brush away |
| 7 | **Swirl**. Turns everything under the brush into a whirl, to the left or to the right |
| 8 | **Grab**. Hold: what is in the circle stops and moves with your hand, while it still pulls on everything else. Let go, and it goes on as it did before, from rest, or with the speed of your hand. Sweep: what is under the brush moves along and keeps that speed. Calm: it comes to rest |
| 9 | **Throw**. Drag and let go: what the brush adds flies off that way, the faster the longer the drag. Or hold to pour a stream |
| 0 | **Pin**. Click: a heavy mass that pulls and never moves, up to 16 of them. A click on one removes it, and so does the eraser |
| Space | **Pause**. Stop the time, or let it go on. You can paint and erase meanwhile |
| N, . | **One step**. Pause, and go on by a single step |
| -, J | **Slower**. Smaller time steps |
| +, K | **Faster**. Larger time steps |
| Ctrl+Z, U | **Undo**. Back to before the last edit: painting, erasing, a picture, another force or scene, clear, restart. A changed setting comes back, too, and then nothing else moves |
| Ctrl+Y, Ctrl+Shift+Z, Y | **Redo**. Bring back what was undone |
| C | **Clear**. Remove all particles |
| T | **Restart**. The scene again as it began, with the settings as they are now. Also one that you laid into an empty world yourself, see below |
| B | **Keep as start**. T comes back to this moment, in any scene |
| W | **Reflecting walls**. A box that throws particles back. It lights up for a moment, and the view goes to it if it is not all in sight. Without it, what leaves the world is gone |
| Ctrl+N | **Scenes**. The gallery: twelve scenes, each with its force and colours, and with how many particles they begin |
| Ctrl+S | **Save**. The scene with its force, its settings and the view, to the file that it is from. A scene that has none yet asks for a name |
| Ctrl+Shift+S | **Save as...**. The same, to another file |
| Ctrl+O | **Open...**. A scene that has been saved. An undo brings the one before back |
| F12 | **Picture of the scene**. A PNG file of the whole window without the panels, in the folder `Particle Mesh` among your pictures |
| Shift+F12 | **Picture with the panels**. The same with everything that the window shows |
| P | **Potential**. The potential of the field as a landscape with contour lines (particle mesh only, and not with springs) |
| F | **Force arrows**. Where the particles are being pulled, and how hard (particle mesh only, and not with springs) |
| V | **Next colour mode**. What the colours stand for: density, speed, direction, spread of the velocities, charge, and with springs a colour for every blob. Automatic: the charge if there is one, the speed with atoms, with springs and with the exact solver, else the density |
| E | **Automatic exposure**. The densest places are just below white, and the colours of the potential cover what is on the screen. Off: both stay as they are |
| Left | **Previous colours**. Another palette |
| Right | **Next colours**. Another palette |
| G | **Fit**. Show all particles, as large as they can be. With walls, all of the box; pressed again, only the particles |
| R | **Reset view**. The view of the start: all of the scene, beside the panels |
| M | **Show the panels**, or hide them for a view of the scene alone |
| F1, H, ? | **Keys and mouse**. A list like this one |
| Ctrl++ | **Larger buttons and texts**. In steps of 10 %, up to twice the usual size, as far as the window has room |
| Ctrl+- | **Smaller buttons and texts**. In steps of 10 %, down to 75 % |
| Ctrl+0 | **Usual size** |
| Esc | **Cancel or close**. End a drag, or close what is open; twice in a row: quit |
| Ctrl+Q | **Quit**. Close the program. If you have changed the scene, it asks once |

Around the scene are:

- at the top the scene, with a gallery of twelve that each bring their own force and settings, undo, the time, and what is shown;
- on the left the tools;
- on the right the forces, gas, colours, the solver and the resolution;
- at the bottom the numbers of the simulation, the settings of the tool, and what the colours stand for. A click on the
  numbers shows all of them, with how well energy and momentum have been conserved since your last edit.

Saving, opening, pictures, the frame rate cap and the size of buttons and texts are behind the three dots. In a small window,
clear and restart are there, too.

A section whose settings are not what `config.json` says has a round arrow after its name: it takes them back. The button with
the two parts at the upper right edge hides the settings, and M hides everything but the scene.

The size of the interface, the colours, the frame rate cap, the brush, the strength of the tools, what Grab does, the number of
particles of a scene and the folded sections are the same again at the next start. "Reset all settings" goes back to `config.json`. So does
an entry of `config.json` that you edit, for itself. They are kept in `%APPDATA%\ParticleMesh\settings.json`.

A saved scene is one file with every particle, 17 bytes each: a million make 17 MB, a hundred million 1.7 GB. With springs it is
25 bytes each. The file keeps the force and its settings, the pinned masses, the colours and the view, and brings its solver with
it. The simulation goes on while it is written. A file that comes from elsewhere can do no harm: what makes no sense in it is not
used.

Rest the pointer on anything to read what it does. What does nothing at the moment is grey, and says why.

What the brush paints depends on the force:

- **Gravity:** a disk with a soft edge that turns and holds its size (Spin 1).
- **Coulomb:** positive charges, which push each other apart. The bar of the tool switches to negative or
  mixed ones.
- **Lennard-Jones:** a piece of crystal, about 40 particles with the default brush, wherever there is room. A held brush
  fills every place once. **Temperature** keeps the atoms as warm as you set it: from about 0.4 on they melt, from 1 on they boil.
  Off, where it begins, they keep their energy.
- **Springs:** a blob of joined particles at rest, see below.

**Gas** pushes back when it is compressed. Its sound speed is relative to how fast things move in the scene, so the usual
0.25 does something visible with a hundred thousand particles and with a hundred million. A sound that is too fast for the time step is
slowed down, and a line under it says so.

### Your own scene

What you lay into an empty world is a scene of your own, and the button at the top left says "Your scene". It starts right
after the last thing that you added, with a blob that you threw already in flight. So you can see the same throw again: press T,
change a setting, press T. The settings stay as they are now. Only the force, the spacing, the atom size and the pinned masses are
those of the start again.

If you undo what you added last, T goes back to the moment that the undo has led to.

B makes any other moment the start, also in a scene from the gallery. There is one start at a time. It may take a quarter as much
memory as undo, in addition to that: on the desktop this is enough for about 60 million particles. A saved file does not hold it:
after you have opened one, press B if T is to come back to that.

### Walls

W, or the section Boundary, puts a square box in the middle of the world. What reaches a wall is thrown back. That suits atoms, which
melt and fill their box instead of flying away: the scene Melting block begins with it.

- **Box size:** the walls glide in and gather what is outside, slowly for atoms and springs, which need time to make room. A
  finer line shows where they are going. They go out at once. At the upper end the box is the whole world. Springs are pressed
  together to half of their area at most: if the box cannot get as small as you have set, a line under the slider says so.
- **Bounce:** with 1 a particle keeps its speed, with 0 it stays at the wall.

Walls that you have put up stay if you load a scene with the same force as now. Any other scene takes them away, unless it has
walls of its own.

Only the particles meet the walls. Forces reach through them, and a pinned mass may stand outside. Nothing ever comes back in at the
opposite side.

### Holding particles

Grab (key 8) has three ways, which the bar of the tool shows:

- **Hold** takes the particles that are in the circle when you press, and nobody who comes there later. They stand still and move
  with your hand, also while the time is paused; with springs they follow only when it goes on. Nothing acts on them meanwhile, but
  they still pull on the others. Atoms follow slowly, or they would jump into others. Of a blob of springs you can take a part: pull
  slowly and the rest comes along, pull quickly and the part tears off. **After release** says how they go on: with the speed that they had (Goes on),
  from rest (At rest), or with the speed of your hand (Thrown): swing a blob at another one and let go.
- **Sweep** drags along what is under the brush, and it keeps that speed.
- **Calm** brings it to rest.

### Springs

With the force Springs, every press of the brush makes one blob: particles on a lattice, each joined to its neighbours by springs.
It wobbles and bends, and breaks where it is pulled too far. Two blobs push each other away where they touch, and cling a little.

To make two blobs collide:

1. Choose Springs in the section Force, and clear the world (C). Switch on the walls (W) and make the box smaller if you want to
   keep what flies off.
2. Paint (key 1). A click lays a blob as large as the brush. Hold and drag for a longer one: it stands still until you let go.
3. Throw (key 9). Press beside the first blob, drag towards it and let go. The longer the drag, the faster the second one flies.
4. Press T for the same collision again, with another stickiness for example. Blob, among the choices of Colour by in the section
   Appearance, gives every blob a colour of its own, which its pieces keep.

With the usual settings, blobs stuck together after a drag over a third of the brush's radius. A drag over one radius made one lump
of two hexagonal blobs, and one over three radii broke them into pieces. The scene Spring blobs begins with such a collision.

Disk, ring, block and line all make blobs, and so does a picture. Places that are already taken stay empty. The settings are in the
section Force:

- **Lattice:** Hexagonal gives each particle six neighbours. Square gives it four, and four more across the corners, which keep the
  square in shape. It counts for the next blobs.
- **Stiffness (k):** stiff blobs wobble faster, and take harder hits before they break.
- **Damping:** how fast a blob stops wobbling.
- **Max distance:** how long a spring can get before it lets go, in spacings. With less, blobs break sooner. It holds again if the
  two particles come back. The diagonals of a square are longer from the start, and let go that much later.
- **Stickiness:** how strongly blobs cling when they touch. With 0 they bounce.
- **Spacing:** the distance between neighbours, and so how dense a blob is. It can only be changed while the world is empty.

Stiff, damped or sticky springs need short time steps, and so do fast blobs. Then the time may not run as fast as you have set, and
a line under the force says so.

Springs are the same with both solvers. There can be up to 1,000,000 particles on the desktop, 100,000 on the laptop, and 25,000
with exact forces. There is no gas with springs, no pinned mass and no potential to look at.

If you choose Springs in another scene, all of it becomes one blob at rest. So does a scene that was saved with the former springs,
which joined every particle to every other one: its particles are laid anew on a lattice. If there are too many for the springs,
the spacing grows until they fit.

### Dot size

A particle is a dot with a sharp rim. In the section Appearance, **Dot size** says how wide it is, from 1.3 to 12 pixels of the
screen. It grows when you zoom in. At the left end it is Automatic: smaller with more particles, and while you paint it changes
little by little. Atoms and springs are drawn larger there, by their Atom size and their Spacing. The dot size is saved with a scene.

### Resolution

Two multipliers trade detail for speed. The section Solver and resolution changes them while the app
runs; the particles stay where they are.

- **Physics x1, x2, x4, x8** makes the cells of the physics mesh that many times as large. On the desktop that is
  8192 x 8192 cells at x1, 4096 x 4096 at x2, and so on, over the same world. It costs accuracy at short range: between
  particles less than about two cells apart, the force is too weak and points slightly wrong. Larger cells push that
  distance out, so clumps come out softer; forces over longer distances stay the same. Lennard-Jones needs an atom
  size of about 20 cells. The default of 40 gives that up to x2 on the desktop, and only 10 cells at x1 on the laptop.
  With fewer the mesh heats the atoms, and a note under the force says so. The two scenes of atoms take larger ones there.
- **Render x1, x2, x4** makes the cells of the picture that many screen pixels wide. It changes only what you see: the
  picture gets coarser. It stays as bright, within about 10 %, and single particles look bigger. It works with the exact solver, too.

Milliseconds per frame on an RTX 5090 with a 3840 x 2160 picture, gravity, evenly filled start scene. They were measured
without a visible window, so the real ones may differ. 8.3 ms are 120 frames per second.

| Physics | Render | 1 million | 100 million |
|---|---|---|---|
| x1 | x1 | 8.5 | 12.4 |
| x1 | x2 | 8.0 | 13.6 |
| x2 | x1 | 5.2 | 8.1 |
| x2 | x2 | 4.6 | 8.1 |
| x4 | x1 | 5.0 | 7.1 |

Matter under gravity clumps, and that takes longer: with 100 million particles at x1 a step of the simulation takes about 1.8 times
as long after 1,000 steps as at the start.

### Settings

`Particle Mesh/config.json` is read at start-up. If something in it is wrong, the app stops with a message that lists
every problem. `profiles` holds what differs per machine: `cuda` for NVIDIA cards, `xpu` for Intel Arc.

| Key | Meaning |
|---|---|
| `display.WIDTH`, `HEIGHT` | window size in pixels. `"auto"` is that of the main monitor |
| `display.UI_SCALE` | how large buttons and texts are, 0.75 to 2. `1` suits the height of the window. Ctrl and + or - change it while the app runs |
| `display.MOTION` | `false`: menus and messages appear at once instead of fading in, and the view jumps instead of gliding |
| `display.FPS_TARGET` | one frame simulates 1/`FPS_TARGET` seconds |
| `display.FPS_CAP` | most frames per second; `0` is no limit, `null` is the same as `FPS_TARGET`. Every frame simulates the same time, so above `FPS_TARGET` the simulation also runs faster |
| `display.INDEXED_IMAGE` | `"auto"` hands the picture over as numbers of colours on NVIDIA cards, which saves about 1 ms of a 4K frame; `false` hands over the colours themselves. Both look the same |
| `display.UI_COMPOSITOR` | `"auto"` lets the window draw the buttons over the picture; `"torch"` puts them together before, which takes about 1 ms longer at 4K |
| `display.GLASS` | whether the picture shows through the cards, blurred. `"auto"`: on NVIDIA cards with the particle mesh |
| `display.HOLD_UPLOAD_HEAP` | `"auto"` fills about 200 MB of GPU memory that slow down the picture's upload otherwise, which about halves the frame time at 4K with a few million particles. Only on NVIDIA cards under Windows without Resizable BAR. Other programs cannot use that memory meanwhile; `false` turns it off |
| `simulation.initial_particles`, `MAX_PARTICLES` | particles at the start, and at most |
| `simulation.START_SCENE` | what the program begins with: `"two_disks"` (two galaxies that fall past each other), `"rectangle"` (evenly filled), `"spiral"`, `"collapse"`, `"ring"`, `"star_cloud"`, `"charges"`, `"plasma"`, `"crystal"`, `"melt"`, `"springs"` or, only with the particle mesh, `"rain"` |
| `simulation.SPRINGS_MAX_PARTICLES` | particles at most with springs |
| `simulation.SOLVER` | what the program starts with: `"pm"` (particle mesh) or `"nbody"` (exact, at most `NBODY_MAX_PARTICLES`; starts with `NBODY_INITIAL_PARTICLES`) |
| `simulation.UNDO_MEMORY_MB` | GPU memory that undo may use; 100 million particles need 1700 per level. `0`: no undo, and no start of your own scene |
| `simulation.PHYSICS_CELL_MULTIPLIER`, `RENDER_CELL_MULTIPLIER` | the resolution at the start, see above |
| `sliders` | `[lowest, highest, start value]` of every slider. At the lowest value of `dot_size` the program chooses how wide the dot of a particle is: 4.8 pixels in a scene of few, less with more particles, single pixels from about 1.6 million on. Atoms and springs are then drawn larger, by their size or spacing |
| `nbody_sliders` | other start values with the exact solver: its few particles need stronger forces to move as fast |

### More

`Particle Mesh/AGENTS.md` describes the architecture, the tests and the benchmark tools. `Particle Mesh/AUDIT.md` holds
what was measured and tried in the last iteration, and how everything works in detail. What came before is in
`docs/audit-iterations-1-4.md`, and the first audit in `docs/audit-early.md`.

```bash
cd "Particle Mesh"
uv run pytest              # about a minute on the desktop
uv run pytest -m actions   # three minutes: everything a user can do, every tool everywhere, 1,200 random actions
uv run ruff check
```
