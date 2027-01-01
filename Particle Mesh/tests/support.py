"""
What the tests are run with: the settings, the sizes that follow from them, and how an engine is made. No test takes a
size from anywhere else. Needs particle_mesh on sys.path (conftest.py, or the headless scripts themselves).

Tests run on the base profile, whatever the machine: a 2048 mesh is quick, and a failure here is one there. Those about
the machine's own profile are marked `machine` and use machine_settings().
"""
import dataclasses
import functools
import math
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import torch

from particle_mesh.kernels.interface import SpringLaw
from particle_mesh.physics import spawner
from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.orbits import Disk
from particle_mesh.physics.outcome import Outcome, full, outside
from particle_mesh.physics.registry import POTENTIALS, ForceParams
from particle_mesh.runtime.device import get_torch_device
from particle_mesh.settings import PROFILE_ENV, load_settings
from particle_mesh.ui import win32
from particle_mesh.view_state import ViewState

TEST_SETTINGS = dataclasses.replace(load_settings(environ={PROFILE_ENV: "base"}), hold_upload_heap=False)
DEVICE = get_torch_device()
GRID = TEST_SETTINGS.grid
CS = GRID.cell_size
WORLD_W, WORLD_H = int(GRID.world_w), int(GRID.world_h)
VIEW = TEST_SETTINGS.view
# The forces that every particle feels from every other, through a field or one by one. What tests a law or a field takes these;
# a force between neighbours only (`near`) has neither.
FIELD_FORCES = {key: potential for key, potential in POTENTIALS.items() if not potential.near}


def forbid_dialogs():
    """From now on nothing in this process can open a window of the system: the functions of win32 that do raise instead.
    Every harness calls it first. Nobody is handed the real dialogs in a test anyway (ui.dialogs); this is the second lock.
    Returns the real functions by name."""
    def forbidden(*_):
        raise AssertionError("a test reached a real dialog")
    real = {name: getattr(win32, name) for name in ("ask_for_file", "ask_to_save")}
    for name in real:
        setattr(win32, name, forbidden)
    return real


@functools.cache
def machine_settings():
    """What the app starts with here: $PPS_PROFILE, or the profile of the installed torch build."""
    return load_settings()


class Beside:
    """A Python process that runs while the other tests do: most of what it takes is starting. A module with such processes
    lists them in BESIDE. conftest.py starts them once those tests are through that nothing may disturb, or as soon as the tests
    are collected if they are in AT_ONCE as well, and runs those of the module last."""
    _threads = ThreadPoolExecutor(max_workers=5)

    def __init__(self, *args, timeout=600, lane=None, **options):
        """args: after the interpreter. lane: an executor of one thread, for processes that run one after the other.
        options: of subprocess.run."""
        self._command = functools.partial(subprocess.run, [sys.executable, *args], capture_output=True, text=True,
                                          timeout=timeout, **options)
        self._lane = lane or self._threads
        self._future = None
        self.began = self.ended = None

    def _run(self):
        self.began = time.perf_counter()
        try:
            return self._command()
        finally:
            self.ended = time.perf_counter()

    def start(self):
        if self._future is None:
            self._future = self._lane.submit(self._run)

    @property
    def started(self) -> bool:
        return self._future is not None

    def result(self) -> subprocess.CompletedProcess:
        """Waits until it has ended."""
        self.start()
        return self._future.result()


def let_it_arrive():
    """Waits for the device. What a step has asked it for is then there in the next one, also when other programs keep it busy."""
    if DEVICE.type != "cpu":
        getattr(torch, DEVICE.type).synchronize()


def add_disk(engine, x, y, radius, count=5000, vel_mult=0.0, charge="+") -> Outcome:
    """
    Add a disk of particles. vel_mult: for a potential with orbits a multiple of the circular orbit speed, which each
    particle gets in the next step (physics.orbits); for the others of Potential.thermal_speed. charge: one of
    registry.CHARGES, for a potential that uses them.
    With a potential on a lattice the disk becomes a piece of crystal, which has as many particles as there is room for,
    whatever count is. The brush of the app is a physics.strokes.Stroke.
    """
    count, editor = int(count), engine.editor
    if not engine.particles.reaches_inside(x, y, radius):
        return Outcome(count, 0, outside(engine.particles.box))
    if engine.potential.lattice:
        lattice = editor.new_lattice((x, y))
        return editor.add_places(lattice, lattice.take(x, y, radius), vel_mult, charge)
    room = editor.free_slots(count)
    start = end = engine.num_active
    if room > 0:
        pos = spawner.disk(room, x, y, radius, engine.uniform_spawn, engine.device, soft=engine.potential.orbits)
        # What would lie outside the mesh is not wanted. Only looked for if the brush reaches over an edge
        wanted = None if engine.particles.contains_disk(x, y, radius) else engine.particles.inside(pos)
        start, end = editor.spawn(pos, vel_mult, charge, wanted)
    if start < end and engine.potential.orbits and vel_mult != 0.0:         # once the field has been measured
        engine.orbits.disks.append(Disk(start, end, (x, y), vel_mult))
    return Outcome(count, end - start, "" if room == count else full(engine.num_active, engine.capacity()))


def make_engine(n=0, solver='pm', settings=TEST_SETTINGS, device=None, **overrides):
    """A deterministic engine with n particles, evenly over a rectangle: no uniform gravity, no sorting unless a test turns
    it on. overrides: fields of the settings to replace."""
    torch.manual_seed(0)
    values = {"initial_particles": n, "nbody_initial_particles": n, "start_scene": "rectangle", "solver": solver, **overrides}
    eng = SimulationEngine(dataclasses.replace(settings, **values), device)
    eng.uniform_gravity_mag = 0.0
    eng.sorting.interval = 0
    return eng


# The commands that no card and no menu has, and why
NO_WIDGET = {"cancel": "Esc", "slower": "the slider of the time scale", "faster": "the slider of the time scale",
             "color_by_next": "a key for what the choice shows at once", "palette_previous": "likewise",
             "palette_next": "likewise"}


def make_session(engine, settings=TEST_SETTINGS, camera=None, renderer=None, palettes=None, **options):
    """A ui.session.Session around an engine (or something like one), without a window. renderer: default, one that has a
    picture and nothing else. options: of the Session; without pictures, none is on offer."""
    from particle_mesh.render.camera import SimulationCamera
    from particle_mesh.ui.pictures import Pictures
    from particle_mesh.ui.session import Session
    from particle_mesh.ui.state import Controls
    camera = camera or SimulationCamera(settings.width, settings.height, settings.grid.world_w, settings.grid.world_h)
    renderer = renderer or SimpleNamespace(picture=settings.view, render_multiplier=settings.render_multiplier,
                                           scale=None, legend=None, frosted=False)
    palettes = palettes or SimpleNamespace(names=["one", "two", "three"], cycle=lambda index, step=1: (index + step) % 3)
    if not hasattr(engine, "settings"):
        engine.settings = settings
    return Session(engine, camera, Controls.from_settings(settings), ViewState.from_settings(settings), palettes, renderer,
                   **{"pictures": Pictures(scan=lambda folder: []), **options})


def fullest_row(pos, law):
    """The most particles in three cells side by side, as kernels.taichi_near looks at them under this SpringLaw."""
    from particle_mesh.kernels.near import _cell
    x, y = (pos / _cell(law)[1]).long().unbind(1)
    wide = int(x.max()) + 3
    counts = torch.bincount(y * wide + x + 1, minlength=(int(y.max()) + 1) * wide).view(-1, wide)
    return int((counts[:, :-2] + counts[:, 1:-1] + counts[:, 2:]).max())


def choose_force(session, kind):
    """Another force law, without the few frames that building its field takes in the app."""
    session.set_potential(kind)
    session.finish_change()


def depths(history):
    """How many levels there are to undo and to redo."""
    assert (history.can_undo, history.can_redo) == (bool(history._undo), bool(history._redo))
    return len(history._undo), len(history._redo)


def add_all(eng, points):
    """Add particles at rest at those of these (n, 2) world positions that are on the mesh, as a picture does."""
    pos = torch.as_tensor(points, dtype=torch.float32, device=eng.device)
    points = pos[eng.particles.inside(pos)].cpu().numpy()
    while len(points):
        outcome = eng.editor.add_points(points, wait=True)
        points = points[outcome.done:]
        if outcome.reason:
            break


def dense_disk(eng, x, y, radius, count):
    """Add count particles at rest in a disk, whatever the potential: the brush paints crystals for Lennard-Jones."""
    add_all(eng, spawner.disk(count, x, y, radius, False, eng.device))


def force_params(**values):
    """ForceParams with round numbers, all but `values`."""
    return ForceParams(**{"gravity": 1.0, "coulomb": 1.0, "epsilon": 1000.0, "sigma": 40.0,
                          "softening_length": 1.5, "force_range": math.inf,
                          "springs": SpringLaw(20_000.0, 0.1, 1.5, 1.5, 12.0), **values})


def force_law(potential, distance, params):
    """The acceleration towards a unit source, as an exact number."""
    return float(POTENTIALS[potential].attraction(params, torch.tensor(float(distance), dtype=torch.float64)))


def lit_fraction(image):
    """Share of the pixels of a frame ([x, y, rgba] in 0..1) that are not black."""
    return float((image[::3, ::3, :3].max(axis=-1) > 0.05).mean())       # a ninth of them: 4K images take 0.1 s


class SlowEvent:
    """Stands in for the event of a sort: done after `queries` questions."""

    def __init__(self, queries):
        self.queries, self.waited = queries, False

    def query(self):
        self.queries -= 1
        return self.queries < 0

    def synchronize(self):
        self.waited = True
