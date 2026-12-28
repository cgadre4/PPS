"""
Scripted end-to-end action test: drives the real App.frame (input handling, engine, renderers, ImGui panel) through
everything a user can do, checking after every frame that nothing crashed and the state is sane. Used by test_actions.py (one
subprocess per solver: GGUI allows one window per process).

    uv run python tests/headless_actions.py <pm|nbody> [--particles N] [--walk N] [--seed N] [--torch-kernels]
                                                          [--visible] [--quick]

Three parts:
  the tables    every command by its key and by its widget in the panel, every slider at both of its ends
  the scenes    what takes more than one press: drags, strokes, limits of the camera, meshes, a full and an empty world
  the walk      --walk (1500) actions at random, the same ones for the same --seed

--torch-kernels uses the kernels of the Intel GPUs; with PPS_PROFILE=xpu this is the laptop's way through the program.
--visible opens a real window and presents every frame (window.show()); otherwise the window is offscreen. --quick runs fewer
frames per step (the pytest default). Prints one JSON line with the result; exit code 1 on any crash or broken invariant.

Input is scripted per step: keys and buttons held, the cursor (moved linearly over the step for drags), widgets pressed (by
their label; those of commands come from the table, see click()) and sliders set (parameters by their name in params.PARAMS,
others by their label; "min", "max" and "default" pick what the parameter table says). The panel runs on a proxy of the
real ImGui object, so its widgets are drawn and its own code paths run. The window has no Windows message loop to hook, so
only the keys that GGUI reports by itself can be pressed; test_win32.py has the others.
"""
import argparse
import dataclasses
import functools
import json
import math
import os
import random
import sys
import time
import traceback

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PM_DIR, os.path.join(PM_DIR, "tools")]
os.chdir(PM_DIR)

parser = argparse.ArgumentParser()
parser.add_argument("solver", choices=["pm", "nbody"])
parser.add_argument("--particles", type=int, default=None)
parser.add_argument("--walk", type=int, default=1500, help="actions of the random walk")
parser.add_argument("--seed", type=int, default=1, help="of the random walk")
parser.add_argument("--torch-kernels", action="store_true")
parser.add_argument("--visible", action="store_true")
parser.add_argument("--quick", action="store_true")
ARGS = parser.parse_args()

from particle_mesh.runtime import bootstrap
from particle_mesh.settings import load_settings

bootstrap.configure_torch_env()
bootstrap.init_taichi(load_settings().taichi_backend)

import numpy as np
import taichi as ti
import torch

from _offscreen import SCENE, OffscreenWindow
from particle_mesh.app import build_app
from particle_mesh.geometry import RENDER_MULTIPLIERS
from particle_mesh.kernels.interface import PARKED
from particle_mesh.physics import registry
from particle_mesh.ui import commands
from particle_mesh.ui.adapters import ParamValue
from particle_mesh.ui.commands import COMMANDS
from particle_mesh.ui.image_loader import Images
from particle_mesh.ui.input import GGUI_KEYS
from particle_mesh.ui.keymap import KEYMAP
from particle_mesh.ui.session import QUIT_SECONDS
from support import lit_fraction, machine_settings

LMB, RMB, MMB, CTRL, SHIFT, SPACE = ti.ui.LMB, ti.ui.RMB, ti.ui.MMB, ti.ui.CTRL, ti.ui.SHIFT, ti.ui.SPACE
UP, DOWN, ESCAPE = ti.ui.UP, ti.ui.DOWN, ti.ui.ESCAPE
FRAMES = 2 if ARGS.quick else 4     # frames per "hold" step
SWITCHING = 3                       # frames until another resolution is in use
ZOOM_SLIDER = "Zoom (log2)"
PANEL = (0.05, 0.5)                 # a cursor position over the panel

SETTINGS = dataclasses.replace(machine_settings(), solver=ARGS.solver)
if ARGS.particles is not None:
    SETTINGS = dataclasses.replace(SETTINGS, initial_particles=ARGS.particles, nbody_initial_particles=ARGS.particles)
if ARGS.torch_kernels:
    SETTINGS = dataclasses.replace(SETTINGS, kernel_backend="torch")
PM = ARGS.solver == "pm"
RNG = random.Random(ARGS.seed)


# ====================================================================== the harness

class ScriptedGui:
    """Proxy of the real ImGui object: draws every widget, but button presses and slider values come from the
    script. Records every label it saw, to check coverage."""

    def __init__(self, gui):
        self._gui = gui
        self.press = set()
        self.sliders = {}
        self.seen_buttons, self.seen_sliders = set(), set()
        self.used_buttons, self.used_sliders = set(), set()

    def __getattr__(self, k):
        return getattr(self._gui, k)

    def button(self, label):
        self._gui.button(label)
        return self._pressed(label)

    def checkbox(self, label, value):
        self._gui.checkbox(label, value)
        return value != self._pressed(label)

    def _pressed(self, label):
        self.seen_buttons.add(label)
        hit = label in self.press
        if hit:
            self.press.discard(label)          # one click
            self.used_buttons.add(label)
        return hit

    def slider_float(self, label, value, lo, hi):
        value = self._gui.slider_float(label, value, lo, hi)
        name = label.split("###")[-1]
        self.seen_sliders.add(name)
        if name in self.sliders:
            want = self.sliders.pop(name)
            value = lo if want == "min" else hi if want == "max" else self._place(name, want)
            self.used_sliders.add(name)
        return value

    @staticmethod
    def _place(name, want):
        """The slider value that stands for `want` of a parameter."""
        spec = SETTINGS.params.get(name)
        want = spec.default if want == "default" else float(want)
        return math.log10(want) if spec is not None and spec.scale == "log" else want


class ScriptedWheel:
    """Mouse wheel for the script (the offscreen window has no Windows message loop to hook)."""

    def __init__(self):
        self.pending = 0.0

    def add(self, notches):
        self.pending += notches

    def take(self):
        n, self.pending = self.pending, 0.0
        return n


APP = build_app(SETTINGS, window_factory=functools.partial(OffscreenWindow, visible=ARGS.visible, read_back=False))
GUI = APP.imgui = ScriptedGui(APP.imgui)
ENG, CAM, WIN, SESSION, VIEW = APP.engine, APP.camera, APP.window, APP.session, APP.view
SESSION.images = Images(browse=lambda: (None, None))        # nobody is there to answer the file dialog
WHEEL = ScriptedWheel()
APP.reader.wheel = WHEEL.take

RAN = []                    # the ids of all commands that have run, whoever asked for them
POSSIBLE = set()            # those that this solver can run at all
_run_command = commands.run


def _run_and_note(session, command_id):
    RAN.append(command_id)
    _run_command(session, command_id)


commands.run = _run_and_note


def _sync_sections():
    """ACTIONS_SYNC=1: synchronise and time each frame section, so an asynchronous GPU failure is attributed to
    the section that caused it, and slow sections are reported."""
    def wrap(obj, name):
        fn = getattr(obj, name)

        def timed(*a, **k):
            t0 = time.perf_counter()
            try:
                return fn(*a, **k)
            finally:
                try:
                    torch.xpu.synchronize()
                except Exception:
                    print(f"SYNC FAILED after {name}", file=sys.stderr, flush=True)
                    raise
                ms = (time.perf_counter() - t0) * 1e3
                if ms > 200:
                    print(f"SLOW {name} {ms:.0f} ms n={ENG.num_active} zoom={CAM.zoom:.4g}", file=sys.stderr, flush=True)
        setattr(obj, name, timed)
    for obj, name in ((ENG, "step"), (ENG, "add_disk"), (ENG, "remove_particles"), (APP.mesh_renderer, "render_particles"),
                      (APP.panel, "render")):
        wrap(obj, name)


if os.environ.get("ACTIONS_SYNC") and torch.xpu.is_available():
    _sync_sections()
FAILURES = []
LEAVING = None                      # (particle store, slots, step) of some that have left the mesh: see _all_leave
LEAVE_WITHIN = 6                    # steps
STATS = {"frames": 0, "max_active": 0, "min_zoom": CAM.zoom, "max_zoom": CAM.zoom, "steps": 0, "seconds_of": {}}
T0 = time.perf_counter()


def expect(true, message):
    if not true:
        FAILURES.append(message)


def _all_leave(inside):
    """N-body deletes who is off the mesh without a wait, so a few steps late. In a scene that blows up somebody is outside
    all the time, so this follows those of one step: none of them may still be there after LEAVE_WITHIN steps."""
    global LEAVING
    if LEAVING is None or LEAVING[0] is not ENG.particles:
        slots = (~inside).nonzero().flatten()
        LEAVING = (ENG.particles, ENG.particles.track(slots), ENG.step_count) if len(slots) else None
        return True
    _, tracked, since = LEAVING
    if ENG.step_count < since + LEAVE_WITHIN:
        return True
    LEAVING = None
    return bool(inside[tracked.index[tracked.index >= 0]].all())        # one that came back may stay


def check(label):
    """Invariants after every frame."""
    n = ENG.num_active
    problems = []
    if not 0 <= n <= ENG.capacity():
        problems.append(f"num_active {n} outside [0, {ENG.capacity()}]")
    if n:
        p = ENG.pos[:n]
        # Every row is on the mesh, or parked at exactly PARKED until the next sort and counted as such
        parked = (p == PARKED).all(dim=1)
        inside = ENG.particles.inside(p)
        finite_pos, finite_vel, at_home, dead, counted = torch.stack([       # one wait for all of them
            torch.isfinite(p).all(), torch.isfinite(ENG.vel[:n]).all(), (inside | parked).all(),
            parked.sum(), ENG.particles.escaped.reshape(())]).tolist()
        if not finite_pos:
            problems.append("non-finite positions")
        if not finite_vel:
            problems.append("non-finite velocities")
        if not (_all_leave(inside) if ENG.solver_type == "nbody" else at_home):
            problems.append("particle outside the mesh (open boundary)")
        if dead != counted:
            problems.append(f"{dead} parked particles, but {counted} counted")
        if not n - dead <= ENG.live_count <= n:
            problems.append(f"live_count {ENG.live_count} outside [{n - dead}, {n}]")
    if not all(math.isfinite(v) for v in (CAM.cam_x, CAM.cam_y, CAM.zoom)):
        problems.append("non-finite camera")
    if CAM.zoom < CAM.min_zoom * (1 - 1e-9):
        problems.append(f"zoom {CAM.zoom} below the limit {CAM.min_zoom}")
    legend = SESSION.legend
    if legend is not None and not (math.isfinite(legend.low) and math.isfinite(legend.high)):
        problems.append(f"the colours stand for {legend.text}")
    for key, spec in SETTINGS.params.items():
        if not spec.low <= SESSION.param(key) <= spec.high:
            problems.append(f"{key} is {SESSION.param(key)}, outside [{spec.low}, {spec.high}]")
    for p in problems:
        FAILURES.append(f"{label}: {p}")
    STATS["max_active"] = max(STATS["max_active"], n)
    STATS["min_zoom"] = min(STATS["min_zoom"], CAM.zoom)
    STATS["max_zoom"] = max(STATS["max_zoom"], CAM.zoom)
    return not problems


def step(label, frames=1, held=(), cursor=None, to=None, press=(), sliders=None, wheel=0.0):
    """Run `frames` frames with this input. cursor -> to moves linearly (a drag; the first frame latches it)."""
    if os.environ.get("ACTIONS_TRACE"):
        mem = torch.xpu.memory_allocated() / 2**30 if torch.xpu.is_available() else 0.0
        print(f"STEP {label} n={ENG.num_active} zoom={CAM.zoom:.4g} mem={mem:.2f}GiB", file=sys.stderr, flush=True)
    STATS["steps"] += 1
    WHEEL.add(wheel)
    GUI.press = set(press)
    GUI.sliders = dict(sliders or {})
    start = cursor or WIN.cursor
    end = to or start
    for i in range(frames):
        t = i / (frames - 1) if frames > 1 else 1.0
        WIN.held = set(held)
        WIN.cursor = (start[0] + (end[0] - start[0]) * t, start[1] + (end[1] - start[1]) * t)
        try:
            APP.frame()
            ok = check(f"{label} [frame {i}]")
        except Exception:
            FAILURES.append(f"{label} [frame {i}]: CRASH\n{traceback.format_exc()}")
            finish()
        STATS["frames"] += 1
        if not ok:
            return
    WIN.held = set()


def click(*command_ids):
    """The labels of these commands, for step(press=...)."""
    return {COMMANDS[id_].label for id_ in command_ids}


def look(label, lit=True):
    """One more frame, which is read back: all of its colours are numbers and, if it is to be lit, not all of the scene is
    black. Offscreen only: reading the image buffer of a visible window outside show() breaks ImGui's frame scope (an
    assertion abort), and there the frame is on screen anyway."""
    WIN.read_back = not ARGS.visible
    step(label)
    WIN.read_back = False
    if not ARGS.visible:
        width, height = WIN.last_image.shape[:2]
        scene = WIN.last_image[width // 5:, height // 20:]          # without the panel and the legend
        expect(np.isfinite(scene[::3, ::3]).all(), f"{label}: a frame with colours that are no numbers")
        expect(not lit or lit_fraction(scene) > 0.0, f"{label}: empty frame")


def release():
    step("release")


def tap(label, *keys):
    """Press keys for a frame."""
    step(label, held=set(keys))
    release()


def drag(label, keys, start, end, frames=3):
    step(label, frames, held=keys, cursor=start, to=end)
    release()


def paint(label, frames=FRAMES, cursor=SCENE):
    step(label, frames, held={LMB}, cursor=cursor)
    release()


def erase(label, frames=FRAMES, cursor=SCENE):
    step(label, frames, held={RMB}, cursor=cursor)
    release()


def both_views(label, frames=1):
    """Switch the potential view and the arrows on, or off again. N-body has neither."""
    if PM:
        step(label, frames, press=click("view_potential", "arrows"))


def reset_view():
    step("reset", FRAMES, press=click("reset_view"))
    CAM.update(1.0)                     # it glides


def reopen():
    """Go on after something has closed the window."""
    WIN.running, SESSION.quit = True, False


def finish():
    print(json.dumps({
        "solver": ARGS.solver, "visible": ARGS.visible, "ok": not FAILURES, "failures": FAILURES[:20],
        "seconds": round(time.perf_counter() - T0, 1), **STATS,
        "commands_never_run": sorted(POSSIBLE - set(RAN)),
        "buttons_never_pressed": sorted(GUI.seen_buttons - GUI.used_buttons),
        "sliders_never_set": sorted(GUI.seen_sliders - GUI.used_sliders),
    }), flush=True)
    os._exit(0 if not FAILURES else 1)


def wait_rebuild(label):
    """Frames until the kernel follows the parameters: enough for the one that is being built and the one after it
    (physics.kernel_build)."""
    def current():
        return ENG.pm_solver is None or ENG.pm_solver.kernel_params == ENG.potential.shape(ENG.force_params)
    for _ in range(8):
        if current():
            return
        step(label)
    expect(current(), f"{label}: the kernel does not follow the parameters")


# ====================================================================== the tables

# (keys to hold, command) for every chord that a window without a hook can report
_GGUI_NAMES = {name: key for key, name in GGUI_KEYS.items()}
CHORDS = [({_GGUI_NAMES[chord.key], *[CTRL] * chord.ctrl, *[SHIFT] * chord.shift}, id_)
          for chord, id_ in KEYMAP if chord.key in _GGUI_NAMES]
SWITCHES = [id_ for id_, command in COMMANDS.items()
            if command.active is not None and "." not in id_ and id_ != "view_density"]
CHOICES = [id_ for id_, command in COMMANDS.items() if command.active is not None and id_ not in SWITCHES]


def commands_by_key():
    for keys, id_ in CHORDS:
        before = len(RAN)
        tap(f"key of {id_}", *keys)
        expect(id_ in RAN[before:], f"{sorted(keys)} did not run {id_}")
        if id_ in SWITCHES:                         # and back again
            tap(f"key of {id_}, again", *keys)
    expect(not WIN.running, "Ctrl+Q did not close the window")
    reopen()
    if SESSION.playback.paused:                     # by the key for a single step
        tap("go on", SPACE)
    expect(not SESSION.playback.paused, "Space did not let the simulation go on")
    step("the usual colours", press=click("color.auto", "palette.ember"))


def commands_in_the_panel():
    """Every command that has a widget, first without charges, then with them."""
    done = {"quit"}
    for kind in ("gravity", "coulomb"):
        step(f"commands with {kind}", press=click(f"potential.{kind}"))
        for id_, command in COMMANDS.items():
            if not command.enabled(SESSION):
                continue
            POSSIBLE.add(id_)
            if id_ in done or command.label not in GUI.seen_buttons:
                continue
            done.add(id_)
            before, ran = command.active(SESSION) if command.active is not None else None, len(RAN)
            step(f"press {id_}", SWITCHING if id_.startswith(("physics.", "render.")) else FRAMES, press=click(id_))
            expect(id_ in RAN[ran:], f"the widget of {id_} did not run it")
            if id_ in CHOICES:
                expect(command.active(SESSION), f"{id_} was chosen, but is not active")
            elif id_ in SWITCHES:
                expect(command.active(SESSION) != before, f"{id_} was pressed, but nothing changed")
                step(f"press {id_} again", press=click(id_))
                expect(command.active(SESSION) == before, f"{id_} did not go back")
            if id_.startswith(("color.", "palette.", "render.")):
                look(f"with {id_}")
    first = ["tool.paint", "potential.gravity", "color.auto", "palette.ember", "render.x1",
             *["physics.x1", "gas.none"] * PM, "scene.two_disks"]
    step("back to the start", SWITCHING, press=click(*first))
    if SESSION.playback.paused:
        step("go on", press=click("play_pause"))


def sliders_at_their_ends():
    """Every slider of the panel, those of the forces with each potential and each gas model, painting at both ends."""
    own = {key for potential in registry.POTENTIALS.values() for key in potential.params} | {"sound_speed", "polytropic_gamma"}
    pictures = ["exposure", "contrast"]
    elsewhere = {"brush_radius", "spawn_rate", *pictures}               # brush_and_zoom, time_and_strokes
    shared = [key for key in SETTINGS.params if key not in own | elsewhere]
    for kind, potential in registry.POTENTIALS.items():
        step(f"potential {kind}", FRAMES, press=click(f"potential.{kind}"))
        paint(f"{kind}: spawn")
        erase(f"{kind}: erase", 1)
        if PM:                      # with the range that follows the picture, and with one that stays
            both_views(f"{kind}: views", FRAMES)
            look(f"{kind}: views")
            step(f"{kind}: views, their ranges stay", FRAMES, press=click("auto_exposure"))
            step(f"{kind}: views, their ranges follow", press=click("auto_exposure"))
            both_views(f"{kind}: views off")
        if potential.uses_charge:
            for charge in ("mixed", "minus", "plus"):       # ends with the default
                step(f"{kind}: charge {charge}", press=click(f"charge.{charge}"))
                paint(f"{kind}: paint {charge}")
            step(f"{kind}: show the charge", FRAMES, press=click("color.charge"))
            look(f"{kind}: show the charge")
        for key in (*potential.params, *shared):
            for end in ("min", "max"):
                step(f"{kind}: {key} {end}", sliders={key: end})
                spec = ParamValue(SESSION, key).spec        # its range may depend on the force
                wanted = spec.low if end == "min" else spec.high
                expect(SESSION.param(key) == wanted, f"{kind}: {key} is {SESSION.param(key)} at its {end}")
                wait_rebuild(f"{kind}: {key} {end} (rebuilt)")
                paint(f"{kind}: {key} {end} + spawn")
        step(f"{kind}: defaults", sliders=dict.fromkeys((*potential.params, *shared), "default"))
        wait_rebuild(f"{kind}: defaults (rebuilt)")
    # The last one has charges. Without them the colours cannot stand for them
    step("colours of the charge", press=click("color.charge"))
    expect(VIEW.color_by == "charge", "the colours do not stand for the charge")
    step("no charges any more", FRAMES, press=click("potential.gravity"))
    expect(VIEW.color_by == "auto", "the colours stand for charges that are not there")

    for model, row in registry.GAS_MODELS.items() if PM else ():
        step(f"gas {model}", FRAMES, press=click(f"gas.{model}"))
        for key in ("sound_speed", *["polytropic_gamma"] * row.uses_gamma):
            for end in ("min", "max", "default"):
                step(f"gas {model}: {key} {end}", sliders={key: end})
                paint(f"gas {model}: {key} {end}")
    if PM:
        step("no gas", FRAMES, press=click("gas.none"))
    for key in pictures:
        for end in ("min", "max", "default"):
            step(f"{key} {end}", FRAMES, sliders={key: end})


def other_widgets():
    """Those that are no commands: images and caps. The script does not throttle, so the caps are only set."""
    for name in sorted(SESSION.images.files):
        step(f"spawn image {name}", 2, press={f"Spawn {name}"})
    for cap in SESSION.fps_caps:
        step(f"FPS cap {cap:g}", press={f"At most {cap:g} FPS" if cap else "No limit"})
        expect(APP.controls.fps_cap == cap, f"FPS cap {cap:g}: the cap is {APP.controls.fps_cap}")


# ====================================================================== the scenes

def brush_and_zoom():
    """The smallest and the largest brush, and each at both ends of the zoom, all of them by drags."""
    before = len(RAN), ENG.num_active
    step("click on panel does not spawn", held={LMB}, cursor=PANEL)
    release()
    expect(ENG.num_active <= before[1], "a click on the panel painted")
    limits = SETTINGS.params["brush_radius"]
    for size, start, end, limit in (("max", 0.0, 1.0, limits.high), ("min", 1.0, 0.0, limits.low)):
        for _ in range(2):
            drag(f"brush {size}", {CTRL, RMB}, (0.6, start), (0.6, end))
        expect(SESSION.param("brush_radius") == limit, f"the brush is {SESSION.param('brush_radius')} at its {size}")
        paint(f"spawn at {size} brush")
        erase(f"erase at {size} brush")
    for end, start, stop, key in (("min", 1.0, 0.0, DOWN), ("max", 0.0, 1.0, UP)):
        for _ in range(4):
            drag(f"zoom to {end}", {CTRL, LMB}, (0.6, start), (0.6, stop))
        step(f"zoom to {end} with the arrow", 3 * FRAMES, held={key})
        for size in ("min", "max"):
            step(f"{size} brush", sliders={"brush_radius": size})
            paint(f"spawn with {size} brush at {end} zoom")
            erase(f"erase with {size} brush at {end} zoom")
        both_views(f"both views at {end} zoom", FRAMES)
        both_views("views off")
        drag(f"pan at {end} zoom", {SPACE, LMB}, (0.3, 0.3), (0.9, 0.9))
        look(f"{end} zoom", lit=end == "min")
        reset_view()
    step("brush default", sliders={"brush_radius": "default"})


def wheel_and_views():
    """The wheel (towards the cursor, both limits, not over the panel), the panel's zoom controls, and panning far away."""
    step("wheel in", cursor=SCENE, wheel=3)
    CAM.update(1.0)
    expect(CAM.zoom > 1.0, f"wheel in: zoom {CAM.zoom} did not grow")
    for notches in (-200, 500):
        step("wheel to the limit", cursor=SCENE, wheel=notches)
        step("on the way there", 3 * FRAMES)
        paint("spawn after the wheel")
        erase("erase after the wheel")
    step("fit", press=click("fit"))
    step("the view fits", 3 * FRAMES)
    CAM.update(1.0)
    zoom = CAM.zoom
    step("wheel over the panel", cursor=PANEL, wheel=5)
    expect(CAM.zoom == zoom, "wheel over the panel zoomed the view")
    for end in ("min", "max", 0.0):
        step(f"zoom slider {end}", 2, sliders={ZOOM_SLIDER: end})
        paint(f"spawn at zoom slider {end}")
    for keys, start, end in (({SPACE, LMB}, (0.9, 0.9), (0.2, 0.1)), ({MMB}, (0.2, 0.1), (0.9, 0.9))):
        for _ in range(6):
            drag("pan", keys, start, end)
        paint("spawn far away")
        erase("erase far away")
    reset_view()
    for key in ("speed", "direction", "spread"):        # the sums of the colours at any zoom
        step(f"show {key}", FRAMES, press=click(f"color.{key}"))
        for notches in (4, -6, 2):
            step(f"show {key}, wheel", FRAMES, cursor=SCENE, wheel=notches)
        look(f"show {key}")
    step("automatic colours", press=click("color.auto"))
    reset_view()


def time_and_strokes():
    """Pause, in which everything else goes on; and strokes, at both ends of the spray rate."""
    step("pause", press=click("play_pause"))
    now = ENG.sim_time
    paint("paused: spawn")
    erase("paused: erase")
    if PM:
        both_views("paused: views", 3)
        step("paused: another force range", 6, sliders={"gravity_range": 100.0})
        step("paused: force range back", 6, sliders={"gravity_range": "default"})
        both_views("paused: views off")
    expect(ENG.sim_time == now, "the time went on while paused")
    step("one step", 2, press=click("single_step"))
    expect(ENG.sim_time > now, "a single step did nothing")
    for command in ("play_pause", "slower", "faster"):
        step(command, press=click(command))
    expect(not SESSION.playback.paused and APP.controls.time_scale == 1.0, "the simulation did not go on at its old speed")

    for rate in ("min", "max"):
        step(f"spray rate {rate}", sliders={"spawn_rate": rate})
        before = ENG.num_active
        paint(f"spray in one place, rate {rate}", 12)
        drag(f"spray along a line, rate {rate}", {LMB}, (0.95, 0.9), (0.3, 0.1), 12)
        step(f"spray onto the panel, rate {rate}", 4, held={LMB}, cursor=SCENE, to=PANEL)
        step(f"spray from the panel, rate {rate}", 4, held={LMB}, cursor=PANEL, to=SCENE)
        release()
        expect(ENG.num_active > before, f"spray rate {rate}: nothing was painted")
    step("spray rate default", sliders={"spawn_rate": "default"})


def tools_in_hand():
    """What the left button does with each of them, and what the others go on doing."""
    paint("tool: something to erase", 1)
    step("tool: erase", press=click("tool.erase"))
    before = ENG.live_count
    drag("tool: erase with the left button", {LMB}, SCENE, (0.6, 0.6))
    step("tool: count what is left", 6)
    expect(ENG.live_count < before, "the eraser in the left hand erased nothing")
    step("tool: move view", press=click("tool.move"))
    before, corner = ENG.num_active, CAM.cam_x
    drag("tool: move the view", {LMB}, SCENE, (0.7, 0.5))
    expect(CAM.cam_x != corner and ENG.num_active <= before, "the view did not move, or something was painted")
    erase("tool: erase with the right button")
    step("tool: paint again", press=click("tool.paint"))
    before = ENG.num_active
    paint("tool: paint again", 1)
    expect(ENG.num_active > before, "the brush painted nothing")
    reset_view()


def panel_window():
    """The panel's title bar, after which the panel is a new window in its old place; hiding it; the
    button that brings it back."""
    number = APP.panel_layer.guard.number
    drag("drag the panel by its title", {LMB}, (0.05, 0.998), (0.6, 0.6))
    expect(APP.panel_layer.guard.number == number + 1, "the panel was dragged by its title, but is not a new one")
    for _ in range(2):
        step("the new panel works", press=click("play_pause"))
    tap("hide panel (M)", 'm')
    expect(not APP.controls.ui_open, "M did not hide the panel")
    paint("spawn with panel hidden", cursor=(0.1, 0.5))
    step("reopen panel with the button", held={LMB}, cursor=(0.02, 0.97))
    release()
    expect(APP.controls.ui_open, "a click on the button did not reopen the panel")


def edits():
    """What undo and redo bring back."""
    step("clear", press=click("clear"))
    expect(not ENG.num_active, "clear left particles")
    step("undo", 2, press=click("undo"))
    expect(ENG.num_active, "undo did not bring them back")
    step("undo while painting", 2, held={LMB}, cursor=SCENE)
    step("undo while painting", 2, held={LMB, 'u'})
    release()
    for command in ("undo", "redo", "restart", "clear", "undo"):
        step(command, FRAMES, press=click(command))


def resolution(physics, render):
    """Press the buttons; the frame after them shows the notice, and the next one is drawn in the new resolution."""
    ids = [f"render.x{render}", *[f"physics.x{physics}"] * PM]
    step(f"press {ids}", SWITCHING, press=click(*ids))
    _expect_resolution(physics, render)


def _expect_resolution(physics, render):
    now = ENG.physics_multiplier, APP.mesh_renderer.render_multiplier
    expect(now == (physics, render), f"the multipliers are {now} and not {(physics, render)}")


def resolutions():
    """Every cell size of the mesh and of the picture, with everything going on."""
    sizes = ENG.base_grid.multipliers() if PM else (1,)
    for physics in sizes:
        for render in RENDER_MULTIPLIERS:
            resolution(physics, render)
            at = f"x{physics}/x{render}"
            paint(f"{at}: spawn")
            erase(f"{at}: erase")
            both_views(f"{at}: views", FRAMES)
            step(f"{at}: wheel in", FRAMES, cursor=SCENE, wheel=5)
            look(f"{at}: wheel in", lit=PM)
            both_views(f"{at}: views off")
            step(f"{at}: zoom out", FRAMES, held={DOWN})
            reset_view()
            look(at)
    if not PM:
        resolution(1, 1)
        return
    step("another resolution while painting", 2, held={LMB}, cursor=SCENE, press=click("physics.x2", "render.x2"))
    step("another resolution while painting", 4, held={LMB}, cursor=SCENE, to=(0.8, 0.7))
    release()
    _expect_resolution(2, 2)
    for kind in registry.POTENTIALS:
        step(f"{kind} with another mesh", press=click(f"potential.{kind}"))
        for physics in reversed(sizes):
            resolution(physics, 1)
            paint(f"{kind} x{physics}: spawn")
            for end in ("min", "max"):
                step(f"{kind} x{physics}: range {end}", sliders={"gravity_range": end})
                wait_rebuild(f"{kind} x{physics}: range {end} (rebuilt)")
    step("gas with another mesh", press=click("potential.gravity", "gas.isothermal"))
    for physics in reversed(sizes):
        resolution(physics, 1)
        paint(f"gas x{physics}: spawn")
    step("no gas, and a mesh with the panel hidden", press=click("gas.none", "physics.x2", "render.x2"))
    step("hide panel (M)", SWITCHING, held={'m'})
    release()
    tap("show panel (M)", 'm')
    _expect_resolution(2, 2)
    resolution(1, 1)


def worst_case():
    """Strongest gravity, longest time step, no friction, smallest softening and range."""
    everything = {"gravity": "max", "time_scale": "max", "friction": "min", "softening_length": "min", "gravity_range": "min"}
    step("worst case", press=click("potential.gravity"), sliders=everything)
    wait_rebuild("worst case (rebuilt)")
    paint("worst case + spawn", 3 * FRAMES)
    step("worst case run", 2 * FRAMES)
    CAM.zoom_around_mouse(0, 0, 1e-9)
    paint("worst case at min zoom", 2 * FRAMES)
    look("worst case")
    step("defaults", sliders=dict.fromkeys(everything, "default"))
    reset_view()


def full_and_empty():
    """Fill to capacity, clear everything, and frames of an empty universe."""
    step("large dense disks", sliders={"spawn_density": "max", "brush_radius": "max"})
    for _ in range(60):                 # one disk per click
        if ENG.num_active >= ENG.capacity():
            break
        paint("fill to capacity", 1)
    paint("at capacity")
    notice = SESSION.notices.current    # only said once there is no room left
    expect(notice is not None and notice.text.startswith("Full: "),
           f"at capacity: {ENG.num_active} particles, and the notice is {notice}")
    CAM.zoom_around_mouse(0, 0, 1e-9)
    erase("erase everything", 6)
    step("clear", press=click("clear"))
    expect(ENG.num_active == 0, "clear left particles")
    step("empty universe", FRAMES)
    both_views("empty universe: views", FRAMES)
    both_views("empty universe: views off")
    paint("spawn into empty universe")
    look("a new start")
    step("defaults", sliders=dict.fromkeys(("spawn_density", "brush_radius"), "default"))
    reset_view()


def leave():
    """A second Escape ends the loop, and so does the button."""
    time.sleep(QUIT_SECONDS)            # the walk may have ended with an Escape
    tap("escape", ESCAPE)
    expect(WIN.running, "escape: the first one closed the window")
    tap("escape again", ESCAPE)
    expect(not WIN.running, "escape: window still running")
    reopen()
    step("quit button", press=click("quit"))
    expect(not WIN.running, "quit button: window still running")


# ====================================================================== the walk

WALK_KEYS = [(keys, id_) for keys, id_ in CHORDS if id_ not in ("quit", "cancel")]
WALK_MOST = 5_000_000       # more particles than this are cleared away, or the walk would take an hour


def _anywhere():
    """A place on the screen, one in seven of them on the panel."""
    return RNG.random(), RNG.random()


def _some_stroke():
    """A drag with any button and modifier; sometimes the key of a command is pressed in the middle of it."""
    held = {RNG.choice([LMB, LMB, RMB, MMB]), *RNG.choice([(), (), (), (CTRL,), (SPACE,)])}
    start, middle, end = _anywhere(), _anywhere(), _anywhere()
    step(f"drag {sorted(held)}", RNG.randint(1, 6), held=held, cursor=start, to=middle)
    if RNG.random() < 0.3:
        keys, id_ = RNG.choice(WALK_KEYS)
        step(f"drag {sorted(held)}, and the key of {id_}", held=held | keys)
        step(f"drag {sorted(held)}", RNG.randint(1, 4), held=held, cursor=middle, to=end)
    if RNG.random() < 0.8:                      # otherwise the next action finds the button down
        release()


def _some_slider():
    key = RNG.choice([ZOOM_SLIDER, *SETTINGS.params])
    if key == ZOOM_SLIDER:
        value = RNG.uniform(math.log2(CAM.min_zoom), math.log2(CAM.max_zoom))
    else:
        value = RNG.choice(["min", "max", "default", SETTINGS.params[key].from_unit(RNG.random())])
    step(f"{key} to {value}", RNG.randint(1, 3), sliders={key: value})


def _some_widget():
    id_ = RNG.choice([id_ for id_, command in COMMANDS.items() if command.enabled(SESSION) and id_ != "quit"])
    step(f"press {id_}", RNG.randint(1, 3), press=click(id_))


def _some_key():
    keys, id_ = RNG.choice(WALK_KEYS)
    tap(f"key of {id_}", *keys)


def _some_wheel():
    step("wheel", RNG.randint(1, 3), cursor=_anywhere(), wheel=RNG.choice([-30, -5, -1, 1, 5, 30]))


def _some_history():
    for _ in range(RNG.randint(1, 4)):
        id_ = RNG.choice(["undo", "undo", "redo"])
        step(id_, RNG.randint(1, 2), press=click(id_))


def _some_resolution():
    """Another mesh and picture at once, now and then with a button down."""
    ids = [f"render.x{RNG.choice(RENDER_MULTIPLIERS)}"]
    if PM:
        ids.append(f"physics.x{RNG.choice(ENG.base_grid.multipliers())}")
    step(f"press {ids}", SWITCHING, press=click(*ids), held=RNG.choice([(), (), {LMB}, {RMB}]), cursor=_anywhere())


def _some_image():
    if SESSION.images.files:
        name = RNG.choice(sorted(SESSION.images.files))
        step(f"spawn image {name}", 2, press={f"Spawn {name}"})


def _escape():
    tap("escape", ESCAPE)
    reopen()                                    # it may have been the second one


# How often each of them, relative to the others
WALK = {_some_stroke: 30, _some_slider: 20, _some_widget: 20, _some_key: 10, _some_wheel: 8, _some_history: 6,
        _some_resolution: 4, _escape: 2, _some_image: 1}


def random_walk():
    """Anything after anything. A failure names the action by its number: the same --seed brings it back."""
    known = len(FAILURES)
    for number in range(ARGS.walk):
        action, = RNG.choices(list(WALK), list(WALK.values()))
        action()
        if ENG.num_active > WALK_MOST:
            tap("clear", 'c')
        if not APP.controls.ui_open and RNG.random() < 0.3:
            tap("show panel (M)", 'm')
        if number % 100 == 99:
            look(f"walk {number}", lit=False)
        if len(FAILURES) > known:
            FAILURES.append(f"... in action {number} of the walk with seed {ARGS.seed}")
            break
    release()
    if not APP.controls.ui_open:
        tap("show panel (M)", 'm')
    if APP.panel_layer.typing.active:           # or it would take the first key of whatever comes next
        tap("close the text field", ti.ui.RETURN)
    if APP.controls.help_open:
        tap("close the help", 'h')


# ====================================================================== all of it

step("the first frames", 3)
for part in (commands_by_key, commands_in_the_panel, sliders_at_their_ends, other_widgets, brush_and_zoom, wheel_and_views,
             time_and_strokes, tools_in_hand, panel_window, edits, resolutions, worst_case, full_and_empty, random_walk, leave):
    started = time.perf_counter()
    part()
    STATS["seconds_of"][part.__name__] = round(time.perf_counter() - started, 1)
finish()
