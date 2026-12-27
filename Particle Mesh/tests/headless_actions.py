"""
Scripted end-to-end action test: drives the real App.frame (input handling, engine, renderers, ImGui panel) through
every user action and the extremes of every slider, checking after each frame that nothing crashed and the state is
sane. Used by test_actions.py (one subprocess per scenario: GGUI allows one window per process).

    uv run python tests/headless_actions.py <pm|nbody> [--particles N] [--visible] [--quick]

--visible opens a real window and presents every frame (window.show()); otherwise the window is offscreen.
--quick runs fewer frames per step (the pytest default). Prints one JSON line with the result; exit code 1 on any
crash or broken invariant.

Input is scripted per step: keys/buttons held, the cursor (moved linearly over the step for drags), panel buttons and
choices pressed (by their label; those of commands come from the table, see click()) and panel sliders set (parameters by their name in params.PARAMS, others by their label; "min", "max" and
"default" pick what the parameter table says). The panel runs on a proxy of the
real ImGui object, so its widgets are drawn and its own code paths run.
"""
import argparse
import dataclasses
import functools
import json
import math
import os
import sys
import time
import traceback

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PM_DIR, os.path.join(PM_DIR, "tools")]
os.chdir(PM_DIR)

parser = argparse.ArgumentParser()
parser.add_argument("solver", choices=["pm", "nbody"])
parser.add_argument("--particles", type=int, default=None)
parser.add_argument("--visible", action="store_true")
parser.add_argument("--quick", action="store_true")
ARGS = parser.parse_args()

from particle_mesh.runtime import bootstrap
from particle_mesh.settings import load_settings

bootstrap.configure_torch_env()
bootstrap.init_taichi(load_settings().taichi_backend)

import taichi as ti
import torch

from _offscreen import SCENE, OffscreenWindow
from particle_mesh.app import build_app
from particle_mesh.geometry import RENDER_MULTIPLIERS
from particle_mesh.kernels.interface import PARKED
from particle_mesh.physics import registry
from particle_mesh.render.color_modes import MODES
from particle_mesh.render.palettes import PALETTES
from particle_mesh.ui.commands import COMMANDS
from support import lit_fraction, machine_settings

LMB, RMB, MMB, CTRL, SPACE = ti.ui.LMB, ti.ui.RMB, ti.ui.MMB, ti.ui.CTRL, ti.ui.SPACE
UP, DOWN, LEFT, RIGHT = ti.ui.UP, ti.ui.DOWN, ti.ui.LEFT, ti.ui.RIGHT
FRAMES = 2 if ARGS.quick else 4   # frames per "hold" step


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


SETTINGS = dataclasses.replace(machine_settings(), solver=ARGS.solver)
if ARGS.particles is not None:
    SETTINGS = dataclasses.replace(SETTINGS, initial_particles=ARGS.particles, nbody_initial_particles=ARGS.particles)


def build():
    app = build_app(SETTINGS, window_factory=functools.partial(OffscreenWindow, visible=ARGS.visible))
    app.imgui = ScriptedGui(app.imgui)
    return app


APP = build()
ENG, CAM, WIN, GUI = APP.engine, APP.camera, APP.window, APP.imgui


class ScriptedWheel:
    """Mouse wheel for the script (the offscreen window has no Windows message loop to hook)."""

    def __init__(self):
        self.pending = 0.0

    def add(self, notches):
        self.pending += notches

    def take(self):
        n, self.pending = self.pending, 0.0
        return n


WHEEL = ScriptedWheel()
APP.controller.wheel = WHEEL.take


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
                    print(f"SLOW {name} {ms:.0f} ms n={APP.engine.num_active} zoom={CAM.zoom:.4g}",
                          file=sys.stderr, flush=True)
        setattr(obj, name, timed)
    for obj, name in ((APP.engine, "step"), (APP.engine, "add_disk"), (APP.engine, "remove_particles"),
                      (APP.mesh_renderer, "render_particles"),
                      (APP.brush, "draw_ring"), (APP.panel, "render")):
        wrap(obj, name)


if os.environ.get("ACTIONS_SYNC") and torch.xpu.is_available():
    _sync_sections()
FAILURES = []
STATS = {"frames": 0, "max_active": 0, "min_zoom": CAM.zoom, "max_zoom": CAM.zoom, "steps": 0}
T0 = time.perf_counter()


def check(label):
    """Invariants after every frame."""
    eng = APP.engine
    n = eng.num_active
    problems = []
    if not 0 <= n <= eng.capacity():
        problems.append(f"num_active {n} outside [0, {eng.capacity()}]")
    if n:
        if not bool(torch.isfinite(eng.pos[:n]).all()):
            problems.append("non-finite positions")
        if not bool(torch.isfinite(eng.vel[:n]).all()):
            problems.append("non-finite velocities")
        # Every row is on the mesh, or parked at exactly PARKED until the next sort and counted as such
        p = eng.pos[:n]
        parked = (p == PARKED).all(dim=1)
        if not bool((eng.particles.inside(p) | parked).all()):
            problems.append("particle outside the mesh (open boundary)")
        if int(parked.sum()) != int(eng.particles.escaped):
            problems.append(f"{int(parked.sum())} parked particles, but {int(eng.particles.escaped)} counted")
        if not n - int(parked.sum()) <= eng.live_count <= n:
            problems.append(f"live_count {eng.live_count} outside [{n - int(parked.sum())}, {n}]")
    if not all(math.isfinite(v) for v in (CAM.cam_x, CAM.cam_y, CAM.zoom)):
        problems.append("non-finite camera")
    min_zoom = getattr(CAM, "min_zoom", 0.0)
    if CAM.zoom < min_zoom * (1 - 1e-9):
        problems.append(f"zoom {CAM.zoom} below the limit {min_zoom}")
    for p in problems:
        FAILURES.append(f"{label}: {p}")
    STATS["max_active"] = max(STATS["max_active"], n)
    STATS["min_zoom"] = min(STATS["min_zoom"], CAM.zoom)
    STATS["max_zoom"] = max(STATS["max_zoom"], CAM.zoom)
    return not problems


def step(label, frames=1, held=(), cursor=None, to=None, press=(), sliders=None, call=None):
    """Run `frames` frames with this input. cursor -> to moves linearly (a drag; the first frame latches it)."""
    if os.environ.get("ACTIONS_TRACE"):
        mem = torch.xpu.memory_allocated() / 2**30 if torch.xpu.is_available() else 0.0
        print(f"STEP {label} n={APP.engine.num_active} zoom={CAM.zoom:.4g} mem={mem:.2f}GiB", file=sys.stderr, flush=True)
    STATS["steps"] += 1
    if call is not None:
        call()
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


def frame_ok(label):
    """The last drawn frame has content. Offscreen only: reading the image buffer of a visible window outside
    show() breaks ImGui's frame scope (an assertion abort), and there the frame is on screen anyway."""
    if ARGS.visible:
        return None
    lit = lit_fraction(WIN.last_image)
    if not lit > 0.0:
        FAILURES.append(f"{label}: empty frame")
    return lit


def release():
    step("release", 1)


def drag(label, keys, start, end, frames=3):
    step(label, frames, held=keys, cursor=start, to=end)
    release()


def finish():
    unused_b = sorted(GUI.seen_buttons - GUI.used_buttons)
    unused_s = sorted(GUI.seen_sliders - GUI.used_sliders)
    print(json.dumps({
        "solver": ARGS.solver, "visible": ARGS.visible, "ok": not FAILURES, "failures": FAILURES[:20],
        "seconds": round(time.perf_counter() - T0, 1), **STATS,
        "buttons_pressed": sorted(GUI.used_buttons), "sliders_set": sorted(GUI.used_sliders),
        "buttons_never_pressed": unused_b, "sliders_never_set": unused_s,
    }), flush=True)
    os._exit(0 if not FAILURES else 1)


# ====================================================================== the script

PM = ARGS.solver == 'pm'
step("warm-up", 3)

# --- brush: spawn, erase, both brush modes
step("spawn", FRAMES, held={LMB}, cursor=SCENE)
step("erase", FRAMES, held={RMB}, cursor=SCENE)
step("toggle spawn mode", 1, press=click("spawn_mode"))
step("spawn uniform disk", FRAMES, held={LMB})
step("toggle spawn mode back", 1, press=click("spawn_mode"))
step("click on panel does not spawn", 1, held={LMB}, cursor=(0.05, 0.5))
release()

# --- brush size: Ctrl+RMB drag to both limits, spawn/erase at each
drag("brush max", {CTRL, RMB}, (0.6, 0.0), (0.6, 1.0))
drag("brush max more", {CTRL, RMB}, (0.6, 0.0), (0.6, 1.0))
step("spawn at max brush", FRAMES, held={LMB}, cursor=SCENE)
step("erase at max brush", FRAMES, held={RMB}, cursor=SCENE)
release()                       # otherwise the button keeps erasing, whatever Ctrl does
drag("brush min", {CTRL, RMB}, (0.6, 1.0), (0.6, 0.0))
drag("brush min more", {CTRL, RMB}, (0.6, 1.0), (0.6, 0.0))
step("spawn at min brush", FRAMES, held={LMB}, cursor=SCENE)
step("erase at min brush", FRAMES, held={RMB}, cursor=SCENE)
step("brush default", 1, sliders={"brush_radius": 500.0})

# --- zoom out to the limit (Ctrl+LMB drag down, then the Down arrow), act there
for k in range(4):
    drag(f"zoom out drag {k}", {CTRL, LMB}, (0.6, 1.0), (0.6, 0.0))
step("zoom out arrow", 3 * FRAMES, held={DOWN})
step("spawn at min zoom", FRAMES, held={LMB}, cursor=SCENE)
step("erase at min zoom", FRAMES, held={RMB}, cursor=SCENE)
release()
drag("brush max at min zoom", {CTRL, RMB}, (0.6, 0.0), (0.6, 1.0))
step("spawn max brush at min zoom", FRAMES, held={LMB}, cursor=SCENE)
step("erase max brush at min zoom", FRAMES, held={RMB}, cursor=SCENE)
step("brush default", 1, sliders={"brush_radius": 500.0})
if PM:
    step("potential view at min zoom", FRAMES, held={'p'})
    release()
    step("field view at min zoom", FRAMES, held={'f'})
    release()
    step("views off", 1, held={'p'})
    release()
    step("views off 2", 1, held={'f'})
    release()
step("pan at min zoom", 3, held={SPACE, LMB}, cursor=(0.3, 0.3), to=(0.9, 0.9))
release()
frame_ok("min zoom frame")

# --- reset, then zoom in to the limit (Ctrl+LMB drag up, then the Up arrow), act there
step("reset R", 1, held={'r'})
release()
for k in range(4):
    drag(f"zoom in drag {k}", {CTRL, LMB}, (0.6, 0.0), (0.6, 1.0))
step("zoom in arrow", 3 * FRAMES, held={UP})
step("spawn at max zoom", FRAMES, held={LMB}, cursor=SCENE)
step("erase at max zoom", FRAMES, held={RMB}, cursor=SCENE)
if PM:
    step("potential view at max zoom", 1, held={'p'})
    release()
    step("field view at max zoom", 1, held={'f'})
    release()
    step("both views at max zoom", FRAMES)
    step("views off", 1, held={'p'})
    release()
    step("views off 2", 1, held={'f'})
    release()
frame_ok("max zoom frame")
step("reset button", 1, press=click("reset_view"))

# --- mouse wheel (towards the cursor, both limits, ignored over the panel) and the panel's zoom controls
step("wheel in", 1, cursor=SCENE, call=lambda: WHEEL.add(3))
if not CAM.zoom > 1.0:
    FAILURES.append(f"wheel in: zoom {CAM.zoom} did not grow")
step("wheel out to the limit", 1, cursor=SCENE, call=lambda: WHEEL.add(-200))
step("on the way out", 3 * FRAMES, cursor=SCENE)
step("spawn after wheel out", FRAMES, held={LMB}, cursor=SCENE)
step("wheel in to the limit", 1, cursor=SCENE, call=lambda: WHEEL.add(500))
step("on the way in", 3 * FRAMES, cursor=SCENE)
step("erase after wheel in", FRAMES, held={RMB}, cursor=SCENE)
step("reset R", 1, held={'r'})
release()
step("fit G", 1, held={'g'})
step("the view fits", 3 * FRAMES)
CAM.update(1.0)
_z = CAM.zoom
step("wheel over the panel", 1, cursor=(0.05, 0.5), call=lambda: WHEEL.add(5))
if CAM.zoom != _z:
    FAILURES.append("wheel over the panel zoomed the view")
step("zoom slider min", 2, sliders={"Zoom (log2)": "min"})
step("zoom slider max", 2, sliders={"Zoom (log2)": "max"})
step("spawn at slider max zoom", FRAMES, held={LMB}, cursor=SCENE)
step("zoom slider 1x", 1, sliders={"Zoom (log2)": 0.0})
step("fit button", FRAMES, press=click("fit"))
step("zoom in button", 1, press=click("zoom_in"))
step("zoom out button", 1, press=click("zoom_out"))
step("reset button again", 1, press=click("reset_view"))

# --- time: pause (everything else goes on), single steps, slower and faster
step("pause", 1, held={SPACE})
release()
if not APP.session.playback.paused:
    FAILURES.append("space did not pause")
_t = ENG.sim_time
step("paused: spawn", FRAMES, held={LMB}, cursor=SCENE)
step("paused: erase", FRAMES, held={RMB}, cursor=SCENE)
step("paused: views", 3, press=click("view_potential", "arrows") if PM else ())
step("paused: views off", 1, press=click("view_potential", "arrows") if PM else ())
if ENG.sim_time != _t:
    FAILURES.append("the time went on while paused")
step("one step", 2, press=click("single_step"))
step("one step (N)", 1, held={'n'})
release()
step("go on", 1, press=click("play_pause"))
step("slower", 1, press=click("slower"))
step("faster", 1, press=click("faster"))
if APP.session.playback.paused or APP.controls.time_scale != 1.0:
    FAILURES.append("the simulation did not go on at its old speed")

# --- strokes: held in one place, across the scene, over the panel, at both ends of the spray rate
for rate in ("min", "max"):
    step(f"spray rate {rate}", 1, sliders={"spawn_rate": rate})
    _n = ENG.num_active
    step(f"spray in one place, rate {rate}", 12, held={LMB}, cursor=SCENE)
    release()
    step(f"spray along a line, rate {rate}", 12, held={LMB}, cursor=(0.95, 0.9), to=(0.3, 0.1))
    release()
    step(f"spray over the panel and back, rate {rate}", 4, held={LMB}, cursor=SCENE, to=(0.05, 0.5))
    step(f"spray over the panel and back, rate {rate}", 4, held={LMB}, cursor=(0.05, 0.5), to=SCENE)
    release()
    if not ENG.num_active > _n:
        FAILURES.append(f"spray rate {rate}: nothing was painted")
step("spray rate default", 1, sliders={"spawn_rate": "default"})

# --- the panel's title bar: afterwards the panel is a new window in its old place
_number = APP.controller.panel_guard.number
drag("drag the panel by its title", {LMB}, (0.05, 0.998), (0.6, 0.6))
if APP.controller.panel_guard.number != _number + 1:
    FAILURES.append("the panel was dragged by its title, but is not a new one")
step("the new panel works", 1, press=click("play_pause"))
step("the new panel works", 1, press=click("play_pause"))

# --- edits, and undoing them
step("clear (C)", 1, held={'c'})
release()
if ENG.num_active:
    FAILURES.append("clear left particles")
step("undo (U)", 2, held={'u'})
release()
if not ENG.num_active:
    FAILURES.append("undo did not bring them back")
step("undo while painting", 2, held={LMB}, cursor=SCENE)
step("undo while painting", 2, held={LMB, 'u'}, cursor=SCENE)
release()
for command in ("undo", "redo", "restart", "clear", "undo"):
    step(f"{command} button", FRAMES, press=click(command))

# --- panning far away (Space+LMB and MMB), act off the mesh, come back
for k in range(6):
    drag(f"pan space {k}", {SPACE, LMB}, (0.9, 0.9), (0.2, 0.1))
step("spawn off the mesh", FRAMES, held={LMB}, cursor=SCENE)
step("erase off the mesh", FRAMES, held={RMB}, cursor=SCENE)
for k in range(6):
    drag(f"pan mmb {k}", {MMB}, (0.2, 0.1), (0.9, 0.9))
step("reset R", 1, held={'r'})
release()

# --- keyboard toggles, panel hide / arrow click, palettes
for key in ('p', 'f', 'p', 'f'):
    step(f"key {key}", 1, held={key})
    release()
step("palette right", 1, held={RIGHT})
release()
step("palette left", 1, held={LEFT})
release()
step("list of keys", 1, press=click("help"))
step("list of keys away", 1, press=click("help"))
if PM:
    step("potential in the panel", 1, press=click("view_potential", "arrows"))
    step("density in the panel", 1, press=click("view_density", "arrows"))
for index in reversed(range(len(PALETTES))):
    step(f"colours: {PALETTES[index].name}", FRAMES, press=click(f"palette.{PALETTES[index].name.lower()}"))
    if APP.view.palette != index:
        FAILURES.append(f"the palette is not {PALETTES[index].name}")
for key in ("auto", *MODES):
    if key != "charge":                                         # only with charges, see the potentials
        step(f"show {key}", FRAMES, press=click(f"color.{key}"))
        step(f"show {key}, zoom in", FRAMES, cursor=SCENE, call=lambda: WHEEL.add(4))
        step(f"show {key}, zoom out", FRAMES, cursor=SCENE, call=lambda: WHEEL.add(-6))
        frame_ok(f"show {key}")
        if APP.view.color_by != key:
            FAILURES.append(f"the colours do not stand for {key}, but for {APP.view.color_by}")
for _ in MODES:                                                 # as many as there are with "auto" and without the charge
    step("show something else (V)", 1, held={'v'})
    release()
step("show automatic", 1, press=click("color.auto"))
step("reset R", 1, held={'r'})
release()
step("exposure stays (E)", 1, held={'e'})
release()
for lab in ("exposure", "contrast"):
    for end in ("min", "max", "default"):
        step(f"{lab} {end}", FRAMES, sliders={lab: end})
step("automatic exposure", FRAMES, press=click("auto_exposure"))
if not APP.view.auto_exposure:
    FAILURES.append("the exposure is not automatic again")
step("hide panel (M)", 1, held={'m'})
release()
step("spawn with panel hidden", FRAMES, held={LMB}, cursor=(0.1, 0.5))
release()
step("reopen panel via arrow", 1, held={LMB}, cursor=(0.02, 0.97))
if not APP.controls.ui_open:
    FAILURES.append("panel arrow click did not reopen the panel")
release()

# --- image spawning (folder scan + the real loader)
step("rescan images", 1, press={"Rescan Images"})
for name in sorted(APP.session.images.files):
    step(f"spawn image {name}", 2, press={f"Spawn {name}"})

# --- every potential, with each potential's own sliders at both extremes
OWN_SLIDERS = {p.key: list(p.params) for p in registry.POTENTIALS.values()}
SHARED = ["gravity_range", "friction", "softening_length", "time_scale", "uniform_gravity_mag", "uniform_gravity_angle",
          "spawn_velocity", "spawn_density"]


def wait_rebuild(label):
    """Frames until the kernel follows the parameters: enough for the one that is being built and the one after it
    (physics.kernel_build)."""
    def current():
        return ENG.pm_solver is None or ENG.pm_solver.kernel_params == ENG.potential.shape(ENG.force_params)
    for _ in range(8):
        if current():
            return
        step(label)
    if not current():
        FAILURES.append(f"{label}: the kernel does not follow the parameters")


for kind in registry.POTENTIALS:
    step(f"potential {kind}", FRAMES, press=click(f"potential.{kind}"))
    step(f"{kind}: spawn", FRAMES, held={LMB}, cursor=SCENE)
    step(f"{kind}: erase", 1, held={RMB}, cursor=SCENE)
    release()
    if PM:                      # with the range that follows the picture, and with one that stays
        step(f"{kind}: potential view", FRAMES, press=click("view_potential"))
        frame_ok(f"{kind}: potential view")
        step(f"{kind}: potential view and arrows, their ranges stay", FRAMES, press=click("auto_exposure", "arrows"))
        step(f"{kind}: potential view off", 1, press=click("view_potential", "auto_exposure", "arrows"))
    if registry.POTENTIALS[kind].uses_charge:
        for charge in ("mixed", "minus", "plus"):       # ends with the default
            step(f"{kind}: paint {charge}", FRAMES, press=click(f"charge.{charge}"), held={LMB}, cursor=SCENE)
        step(f"{kind}: show the charge", FRAMES, press=click("color.charge"))
        frame_ok(f"{kind}: show the charge")
    for lab in OWN_SLIDERS[kind] + SHARED:
        for end in ("min", "max"):
            step(f"{kind}: {lab} {end}", 1, sliders={lab: end})
            wait_rebuild(f"{kind}: {lab} {end} (rebuilt)")
            step(f"{kind}: {lab} {end} + spawn", FRAMES, held={LMB}, cursor=SCENE)
    # back to the defaults
    step(f"{kind}: defaults", 1, sliders=dict.fromkeys(OWN_SLIDERS[kind] + SHARED, "default"))
    wait_rebuild(f"{kind}: defaults (rebuilt)")

step("colours of the charge, and no charges any more", FRAMES, press=click("potential.gravity"))
if APP.view.color_by != "auto":
    FAILURES.append("the colours stand for charges that are not there")
step("charges again", FRAMES, press=click("potential.coulomb"))

# --- gas pressure models with their sliders at the extremes (PM)
if PM:
    for model in ("isothermal", "polytropic"):
        step(f"gas {model}", FRAMES, press=click(f"gas.{model}"))
        for lab in ("sound_speed", "polytropic_gamma"):
            for end in ("min", "max"):
                step(f"gas {model}: {lab} {end}", FRAMES, sliders={lab: end}, held={LMB}, cursor=SCENE)
    step("gas defaults", 1, sliders={"sound_speed": "default", "polytropic_gamma": "default"})
    step("no gas", FRAMES, press=click("gas.none"))

# --- frame rate caps (the script does not throttle, so this only presses the buttons)
for cap in APP.session.fps_caps:
    step(f"FPS cap {cap:g}", 1, press={f"FPS cap: {cap:g}" if cap else "FPS cap: off"})
    if APP.controls.fps_cap != cap:
        FAILURES.append(f"FPS cap {cap:g}: the cap is {APP.controls.fps_cap}")


# --- every cell size of the mesh and of the picture, with everything going on (PM)
def resolution(physics, render):
    """Press the buttons; the frame after them shows the notice, and the next one is drawn in the new resolution."""
    step(f"physics x{physics}, render x{render}", 3, press=click(f"physics.x{physics}", f"render.x{render}"))
    now = ENG.physics_multiplier, APP.mesh_renderer.render_multiplier
    if now != (physics, render):
        FAILURES.append(f"physics x{physics}, render x{render}: the multipliers are {now}")


if not PM:
    for render in reversed(RENDER_MULTIPLIERS):
        step(f"render x{render}", 3, press=click(f"render.x{render}"))
        if APP.mesh_renderer.render_multiplier != render:
            FAILURES.append(f"render x{render}: the multiplier is {APP.mesh_renderer.render_multiplier}")
        step(f"render x{render}: spawn", FRAMES, held={LMB}, cursor=SCENE)
        step(f"render x{render}: wheel in", FRAMES, cursor=SCENE, call=lambda: WHEEL.add(5))
        frame_ok(f"render x{render}")
        step("reset R", 1, held={'r'})
        release()

if PM:
    PHYSICS_MULTIPLIERS = ENG.base_grid.multipliers()
    for physics in PHYSICS_MULTIPLIERS:
        for render in RENDER_MULTIPLIERS:
            resolution(physics, render)
            at = f"x{physics}/x{render}"
            step(f"{at}: spawn", FRAMES, held={LMB}, cursor=SCENE)
            step(f"{at}: erase", FRAMES, held={RMB}, cursor=SCENE)
            for key in ('p', 'f'):                                  # both views on, then off
                step(f"{at}: {key} on", FRAMES, held={key})
                release()
            step(f"{at}: views, wheel in", FRAMES, cursor=SCENE, call=lambda: WHEEL.add(5))
            frame_ok(f"{at}: views")
            for key in ('p', 'f'):
                step(f"{at}: {key} off", 1, held={key})
                release()
            step(f"{at}: zoom out", FRAMES, held={DOWN})
            step(f"{at}: reset", 1, held={'r'})
            release()
            frame_ok(at)
    for kind in registry.POTENTIALS:
        step(f"{kind} with another mesh", 1, press=click(f"potential.{kind}"))
        for physics in reversed(PHYSICS_MULTIPLIERS):
            resolution(physics, 1)
            step(f"{kind} x{physics}: spawn", FRAMES, held={LMB}, cursor=SCENE)
            step(f"{kind} x{physics}: another range", 1, sliders={"gravity_range": "min"})
            wait_rebuild(f"{kind} x{physics}: another range (rebuilt)")
            step(f"{kind} x{physics}: full range", 1, sliders={"gravity_range": "max"})
            wait_rebuild(f"{kind} x{physics}: full range (rebuilt)")
    step("gas with another mesh", 1, press=click("gas.isothermal"))
    for physics in PHYSICS_MULTIPLIERS:
        resolution(physics, 1)
        step(f"gas x{physics}: spawn", FRAMES, held={LMB}, cursor=SCENE)
    step("no gas", 1, press=click("gas.none"))
    step("a mesh with the panel hidden", 1, press=click("physics.x1", "render.x1"))
    step("hide panel (M)", 3, held={'m'})
    release()
    step("show panel (M)", 1, held={'m'})
    if (ENG.physics_multiplier, APP.mesh_renderer.render_multiplier) != (1, 1):
        FAILURES.append("the multipliers did not go back to 1 with the panel hidden")
    release()

# --- worst case together: strongest gravity, longest time step, no friction, smallest softening and range
step("worst case", 1, press=click("potential.gravity"), sliders={
    "gravity": "max", "time_scale": "max", "friction": "min", "softening_length": "min", "gravity_range": "min"})
wait_rebuild("worst case (rebuilt)")
step("worst case + spawn", 3 * FRAMES, held={LMB}, cursor=SCENE)
step("worst case run", 2 * FRAMES)
step("worst case at min zoom", 1, call=lambda: CAM.zoom_around_mouse(0, 0, 1e-9))
step("worst case at min zoom", 2 * FRAMES, held={LMB}, cursor=SCENE)
frame_ok("worst case frame")

# --- fill to capacity, then clear everything, then empty-universe frames
step("defaults", 1, sliders={**dict.fromkeys(("gravity", "time_scale", "gravity_range", "softening_length", "friction"),
                                             "default"), "spawn_density": "max", "brush_radius": "max"})
step("reset R", 1, held={'r'})
release()
for _ in range(60):                 # one disk per click
    if ENG.num_active >= ENG.capacity():
        break
    step("fill to capacity", 1, held={LMB}, cursor=SCENE)
    release()
step("at capacity", FRAMES, held={LMB}, cursor=SCENE)
_notice = APP.session.notices.current
if _notice is None or not _notice.text.startswith("Full: "):       # only said once there is no room left
    FAILURES.append(f"at capacity: {ENG.num_active} particles, and the notice is {_notice}")
step("zoom out", 1, call=lambda: CAM.zoom_around_mouse(0, 0, 1e-9))
step("erase everything", 6, held={RMB}, cursor=SCENE)
step("empty universe", FRAMES)
if PM:
    step("empty universe views", FRAMES, held={'p'})
    release()
step("spawn into empty universe", FRAMES, held={LMB}, cursor=SCENE)
frame_ok("final frame")

# --- a second Escape ends the loop
step("escape", 1, held={ti.ui.ESCAPE})
release()
if not WIN.running:
    FAILURES.append("escape: the first one closed the window")
step("escape again", 1, held={ti.ui.ESCAPE})
if WIN.running:
    FAILURES.append("escape: window still running")
WIN.running = True
step("quit button", 1, press=click("quit"))
if WIN.running:
    FAILURES.append("quit button: window still running")
finish()
