"""
Scripted end-to-end action test: drives the real App.frame (input handling, engine, renderers, user interface) through
everything a user can do, checking after every frame that nothing crashed and the state is sane. Used by test_actions.py (each
run in a process of its own: GGUI allows one window per process).

    uv run python tests/headless_actions.py <pm|nbody> [--particles N] [--walk N] [--seed N]
                                                          [--only PART] [--size WxH] [--torch-kernels]
                                                          [--visible] [--quick]

The parts:
  the tables    every command by its key and by its widget, every row of the menus, every slider at both of its ends, typed and
                reset
  the scenes    what takes more than one press: drags, strokes, limits of the camera, meshes, a full and an empty world
  the grid      every tool with each of its choices at three places and while paused, every scene with three numbers of
                particles, and a tour of every card, menu and tool and of the help with the smallest and the largest interface
  the walk      --walk (1500) actions at random, the same ones for the same --seed

After every table and scene all of it is undone, as far as that goes, and done again.

--only tables scenes, for example, leaves out the others. --only tour: the tour with the usual interface, which suits another
--size of the window than the machine's.

--torch-kernels uses the kernels of the Intel GPUs; with PPS_PROFILE=xpu this is the laptop's way through the program.
--visible opens a real window and presents every frame (window.show()); otherwise the window is offscreen. --quick runs fewer
frames per step (the pytest default). Prints one JSON line with the result; exit code 1 on any crash or broken invariant.

Input is what a hand does: the buttons and keys that are down, the wheel, and the cursor, which moves in a straight line
during a step. Widgets get no other treatment: press() and slide() look up where one is, open the menu or the card that it is
on, and click or drag there over real frames, so everything goes through the router, the hit test and the UI kit. The window
has no Windows message loop to hook, so a fakes.FakeHook reports the keys, the text and the wheel; one part goes without it, as
on systems that have none. test_win32.py has the real hook.
"""
import argparse
import dataclasses
import functools
import json
import math
import os
import random
import sys
import tempfile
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
parser.add_argument("--only", choices=["tables", "scenes", "grid", "walk", "tour"], nargs="+", help="these parts, instead of all")
parser.add_argument("--size", type=lambda text: tuple(map(int, text.split("x"))), help="of the window, as 1280x720")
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
from PIL import Image

from _offscreen import SCENE, OffscreenWindow
from fakes import FakeHook, place_of
from particle_mesh.app import build_app
from particle_mesh.geometry import RENDER_MULTIPLIERS
from particle_mesh.kernels.interface import NO_FORCE, PARKED
from particle_mesh.physics import registry
from particle_mesh.physics.emitters import SHAPES
from particle_mesh.physics.force_tools import FORCE_TOOLS
from particle_mesh.physics.kernel_build import STAGES
from particle_mesh.physics.scene_table import SCENES, count_for, counts_on_offer
from particle_mesh.render.ui_tiles import TILE, UiTiles
from particle_mesh.ui import commands, paint_schedule, store
from particle_mesh.ui.adapters import ParamValue
from particle_mesh.ui.app_ui import PAGES
from particle_mesh.ui.canvas_layer import RING_COLORS
from particle_mesh.ui.commands import COMMANDS
from particle_mesh.ui.dialogs import Dialogs
from particle_mesh.ui.input import GGUI_KEYS, InputReader
from particle_mesh.ui.keymap import KEYMAP
from particle_mesh.ui.kit.events import KeyPress, Wheel
from particle_mesh.ui.kit.popovers import TOASTS
from particle_mesh.ui.kit.tokens import Motion
from particle_mesh.ui.kit.widgets.buttons import SectionHeader
from particle_mesh.ui.kit.widgets.sliders import Dial
from particle_mesh.ui.menus import EDIT_MENU, MORE_MENU, PICTURE_MENU
from particle_mesh.ui.router import Tap
from particle_mesh.ui.screens.gallery import count_choices
from particle_mesh.ui.session import QUIT_SECONDS
from particle_mesh.ui.tools import CHARGES, TOOLS, amount_of
from support import NO_WIDGET, forbid_dialogs, lit_fraction, machine_settings

forbid_dialogs()


class _Interface:
    """The cards that are on the screen now: another size of them is another AppUi."""

    def __getattr__(self, name):
        return getattr(APP.app_ui, name)


UI = _Interface()

LMB, RMB, MMB, CTRL, SHIFT, SPACE = ti.ui.LMB, ti.ui.RMB, ti.ui.MMB, ti.ui.CTRL, ti.ui.SHIFT, ti.ui.SPACE
UP, DOWN, ESCAPE = ti.ui.UP, ti.ui.DOWN, ti.ui.ESCAPE
FRAMES = 2 if ARGS.quick else 4     # frames per "hold" step
SWITCHING = 3                       # frames until another resolution is in use

SETTINGS = dataclasses.replace(machine_settings(), solver=ARGS.solver)
if ARGS.particles is not None:
    SETTINGS = dataclasses.replace(SETTINGS, initial_particles=ARGS.particles, nbody_initial_particles=ARGS.particles)
if ARGS.size:
    SETTINGS = dataclasses.replace(SETTINGS, width=ARGS.size[0], height=ARGS.size[1])
if ARGS.torch_kernels:
    SETTINGS = dataclasses.replace(SETTINGS, kernel_backend="torch")
PM = ARGS.solver == "pm"
PUSHERS = [key for key in TOOLS if key in FORCE_TOOLS]
RNG = random.Random(ARGS.seed)


# ====================================================================== the harness

FOLDER = tempfile.TemporaryDirectory(prefix="pps_actions_", ignore_cleanup_errors=True)     # for the files of this run
SAVED, PHOTOS = os.path.join(FOLDER.name, "scene.npz"), os.path.join(FOLDER.name, "pictures")


def _file_for(owner, title, kind, patterns):
    """What a user would choose: nobody is there. No picture, and the scene that has been saved."""
    return SAVED if patterns == store.PATTERNS and os.path.exists(SAVED) else None


DIALOGS = Dialogs(open=_file_for, save=lambda *_: SAVED)
APP = build_app(SETTINGS, window_factory=functools.partial(OffscreenWindow, visible=ARGS.visible, read_back=False),
                dialogs=DIALOGS, pictures_folder=PHOTOS)
ENG, CAM, WIN, SESSION, VIEW = APP.engine, APP.camera, APP.window, APP.session, APP.view
assert SESSION.pictures.loader.dialogs is SESSION.store.dialogs is DIALOGS and APP.memory is None     # nothing of the user's
HOOK = FakeHook()
APP.reader = InputReader(WIN, CAM.width, CAM.height, HOOK)


def panel():
    """A cursor position over the settings, near their upper edge and beside their widgets."""
    card, window = UI.inspector.rect, UI.ui.window
    return (card.x + 6.0) / window.w, 1.0 - (card.y + min(40.0, card.h / 2)) / window.h


RAN = []                    # the ids of all commands that have run, whoever asked for them
POSSIBLE = set()            # those that this solver can run at all
PRESSED, SET = set(), set()     # the commands that ran because their widget was clicked, the sliders that were moved
CLICKED, ON_MENUS = set(), set()        # the names of all widgets that were clicked, and of all rows of the menus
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
    for obj, name in ((ENG, "step"), (ENG.editor, "spawn"), (ENG.editor, "remove_particles"),
                      (APP.mesh_renderer, "render_particles"), (UI, "draw")):
        wrap(obj, name)


if os.environ.get("ACTIONS_SYNC") and torch.xpu.is_available():
    _sync_sections()
FAILURES = []
LEAVING = None                      # (particle store, slots, step) of some that have left the mesh: see _all_leave
LEAVE_WITHIN = 6                    # steps
COMPARE_EVERY = 50                  # frames between two comparisons of the tiles with the cards, each of which takes a while
COMPARED = 0                        # the frame of the last one
BUTTONS = {LMB, RMB, MMB}
STATS = {"steps": 0, "step": 0, "frames": 0, "presses": 0, "slow_taps": 0, "slides": 0, "compared": 0, "ways_back": 0,
         "max_active": 0, "min_zoom": CAM.zoom, "max_zoom": CAM.zoom, "seconds_of": {}}
T0 = time.perf_counter()


def expect(true, message):
    if not true:
        FAILURES.append(message)


def _all_leave(inside):
    """N-body deletes who is off the mesh without a wait, so a few steps late. In a scene that blows up somebody is outside
    all the time, so this follows those of one step: none of them may be outside all of the next LEAVE_WITHIN steps. One that
    comes back before it is deleted may stay, and leave once more."""
    global LEAVING
    if LEAVING is None or LEAVING[0] is not ENG.particles:
        slots = (~inside).nonzero().flatten()
        LEAVING = (ENG.particles, ENG.particles.track(slots), ENG.step_count) if len(slots) else None
        return True
    _, tracked, since = LEAVING
    slots = tracked.index
    tracked.index = torch.where((slots >= 0) & ~inside[slots.clamp(min=0)], slots, -1)
    if ENG.step_count < since + LEAVE_WITHIN:
        return True
    LEAVING = None
    return not bool((tracked.index >= 0).any())


def _beyond(rect, window):
    """Whether a part of a card is not on the screen, but for what rounding does."""
    return rect.x < -1.0 or rect.y < -1.0 or rect.right > window.w + 1.0 or rect.bottom > window.h + 1.0


def _wrong_tiles():
    """The layers whose tiles, which the window draws, are not what the kit has painted. None: something is on its way."""
    tiles, cards, wrong = APP.interface, UI.ui.cards.surface, []
    if not cards.told or any(card.dirty for card in cards.panels):
        return None
    if not np.array_equal(tiles.image()[:tiles.height, :tiles.width], cards._packed):
        wrong.append("cards")
    for layer in (UI.ui.cards.bare, *UI.ui.floating.layers):
        place, image = tiles._layers.get(layer.name), layer._surface
        if place and image and layer._painted and layer._told:
            x0, y0, x1, y1 = place.box
            there = tiles.image(layer.name)[y0 - place.y * TILE:, x0 - place.x * TILE:][:y1 - y0, :x1 - x0]
            if not np.array_equal(there, image._packed[y0 - image.y:y1 - image.y, x0 - image.x:x1 - image.x]):
                wrong.append(layer.name)
    return wrong


def _check_cards():
    """What is true of the user interface after every frame."""
    global COMPARED
    ui = UI.ui
    floating = [card for layer in ui.floating.layers if layer.open for card in layer.panels]
    problems = [f"the card {card.name!r} is not all on the screen: {card.rect}" for card in (*ui.cards.live, *floating)
                if card.visible and _beyond(card.rect, ui.window)]
    if len(ui.floating.messages) > TOASTS:
        problems.append(f"{len(ui.floating.messages)} messages at once")
    if not BUTTONS & WIN.held:
        if APP.router.owner is not None:
            problems.append("a layer still has the drag, but no button is down")
        if ENG.tool_force != NO_FORCE:
            problems.append("a tool still pulls, but no button is down")
    if STATS["frames"] >= COMPARED + COMPARE_EVERY and isinstance(APP.interface, UiTiles):
        wrong = _wrong_tiles()
        if wrong is not None:
            COMPARED, STATS["compared"] = STATS["frames"], STATS["compared"] + 1
            problems += [f"the tiles of {name!r} are not what was painted" for name in wrong]
    return problems


def check(label):
    """Invariants after every frame."""
    n = ENG.num_active
    problems = _check_cards()
    if not 0 <= n <= ENG.capacity():
        problems.append(f"num_active {n} outside [0, {ENG.capacity()}]")
    if n:
        p = ENG.pos[:n]
        # Every row is on the mesh, or parked at exactly PARKED until the next sort and counted as such. After a step it is within
        # the walls, if there are any; while the time stands still they may have begun further in than the outermost ones
        parked = (p == PARKED).all(dim=1)
        inside = (ENG.particles.on_mesh if ENG.step_count == STATS["step"] else ENG.particles.inside)(p)
        finite_pos, finite_vel, at_home, dead, counted = torch.stack([       # one wait for all of them
            torch.isfinite(p).all(), torch.isfinite(ENG.vel[:n]).all(), (inside | parked).all(),
            parked.sum(), ENG.particles.escaped.reshape(())]).tolist()
        if not finite_pos:
            problems.append("non-finite positions")
        if not finite_vel:
            problems.append("non-finite velocities")
        if not (_all_leave(inside) if not ENG.solver.has_field else at_home):
            problems.append("particle outside the mesh or the walls")
        if dead != counted:
            problems.append(f"{dead} parked particles, but {counted} counted")
        if not n - dead <= ENG.live_count <= n:
            problems.append(f"live_count {ENG.live_count} outside [{n - dead}, {n}]")
    STATS["step"] = ENG.step_count
    if not all(math.isfinite(v) for v in (CAM.cam_x, CAM.cam_y, CAM.zoom)):
        problems.append("non-finite camera")
    if CAM.zoom < CAM.min_zoom * (1 - 1e-9):
        problems.append(f"zoom {CAM.zoom} below the limit {CAM.min_zoom}")
    legend = SESSION.legend
    if legend is not None and not (math.isfinite(legend.low) and math.isfinite(legend.high)):
        problems.append(f"the colours stand for {legend}")
    for key, spec in SETTINGS.params.items():
        if not spec.low <= SESSION.param(key) <= spec.high:
            problems.append(f"{key} is {SESSION.param(key)}, outside [{spec.low}, {spec.high}]")
    for p in problems:
        FAILURES.append(f"{label}: {p}")
    STATS["max_active"] = max(STATS["max_active"], n)
    STATS["min_zoom"] = min(STATS["min_zoom"], CAM.zoom)
    STATS["max_zoom"] = max(STATS["max_zoom"], CAM.zoom)
    return not problems


def step(label, frames=1, held=(), cursor=None, to=None, wheel=0.0, keys=(), text=""):
    """Run `frames` frames with this input. cursor -> to moves linearly (a drag; the first frame latches it). keys: that go
    down in the first frame, as KeyPress; those of `held` that were up before do so by themselves."""
    if os.environ.get("ACTIONS_TRACE"):
        mem = torch.xpu.memory_allocated() / 2**30 if torch.xpu.is_available() else 0.0
        print(f"STEP {label} n={ENG.num_active} zoom={CAM.zoom:.4g} mem={mem:.2f}GiB", file=sys.stderr, flush=True)
    STATS["steps"] += 1
    down = [key for key in held if key in GGUI_KEYS and key not in WIN.held]
    HOOK.keys += [*keys, *(KeyPress(GGUI_KEYS[key], CTRL in held, SHIFT in held) for key in down)]
    HOOK.text += text
    HOOK.wheel = Wheel(**{"ctrl" if CTRL in held else "shift" if SHIFT in held else "plain": wheel})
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
    # Only what is let go in a frame of its own has come up for the reader


# ---- widgets

def tap(label, *keys):
    """Press keys for a frame: names of GGUI, or KeyPress for those that it does not know. Space once more if the frame and its
    checks took so long, beside other processes, that the app rightly saw a hold and no tap."""
    presses, paused, began = [key for key in keys if isinstance(key, KeyPress)], SESSION.playback.paused, time.perf_counter()
    step(label, held={key for key in keys if not isinstance(key, KeyPress)}, keys=presses)
    release()
    if keys == (SPACE,) and SESSION.playback.paused == paused and time.perf_counter() - began >= Tap.SECONDS:
        STATS["slow_taps"] += 1
        tap(label, *keys)


def _click(label, at, double=False):
    """At a place of the window, which may be over anything."""
    if WIN.cursor != at or WIN.held:
        release(at)
    for _ in range(1 + double):
        step(label, held={LMB}, cursor=at)
        release(at)


def _close_what_is_open():
    """A menu, the overlay or a number field gets every press, wherever it is."""
    for _ in range(3):
        if not UI.takes_keys():
            return
        tap("close what is open", ESCAPE)
    expect(not UI.takes_keys(), "Esc did not close what was open")


# Which button opens the menu that has rows with these beginnings, or the gallery
MENUS = {"scene.": "scene", "count.": "scene", "image.": "options.menu", "fps_cap.": "more", "ui_scale.": "more",
         "reset_view": "more", "quit": "more", "settings.reset": "more", "start.keep": "more",
         "save": "more", "open": "more", "picture.": "more"}
IN_THE_MENU_OF_A_SMALL_WINDOW = "clear", "restart"
# What does not need the card of the settings, so that the walk goes on without it for a while
ON_TOP = "toggle_settings", "undo", "redo", "clear", "play_pause", "single_step", "help", "fit", "brush_radius", "spawn_density"
MENU_ROWS = "scene", "image", "fps_cap", "ui_scale", "save", "save_as", "open", "picture", "quit", "reset_view"


def _settle(name):
    """place_of() once it stays the same with the cursor over it: a bar may still be moving because of the click before, and
    a hand would wait, too."""
    before = None
    for _ in range(8):
        found = place_of(UI, name)
        place = found and found[1]
        if place is not None and place == before:
            break
        before = place
        release(place)
    return found


def _wait_for_another_size():
    """Cards of another size are painted a little at a time (interface_sizes). Here all of it in one frame, or the walk would
    be longer."""
    usual, paint_schedule.BUDGET, paint_schedule.ROOM = (paint_schedule.BUDGET, paint_schedule.ROOM), math.inf, math.inf
    for _ in range(8):
        if APP.app_ui.scale == APP.controls.ui_scale:
            break
        _close_what_is_open()
        release()
    paint_schedule.BUDGET, paint_schedule.ROOM = usual
    expect(APP.app_ui.scale == APP.controls.ui_scale, "the cards do not get their new size")


def _open(label, name):
    """Click a button that something is behind."""
    if found := _settle(name):
        _click(label, found[1])


def _tool_for(name):
    """The tool that has this command or parameter among its settings, the present one if it does. None: there is none, or
    not with the present force."""
    def has(tool):
        return tool.enabled(SESSION) and (name in tool.params or any(name in group for group in tool.choices))
    return next(filter(has, (TOOLS[APP.controls.tool], *TOOLS.values())), None)


def _reach(name):
    """The place of the widget that runs this command or sets this parameter, after opening whatever it is on. None: it
    belongs to something else than what is chosen now."""
    _wait_for_another_size()
    _close_what_is_open()
    if not APP.controls.ui_open and name != "toggle_panel":
        tap("show the panels", 'm')
    if name == "toggle_panel" and APP.controls.ui_open:         # the button is only there while they are hidden
        _open("open the menu more", "more")
        return place_of(UI, name)
    if not APP.controls.settings_open and name not in ON_TOP and name.partition(".")[0] not in ("tool", *MENU_ROWS):
        _open("show the settings", "toggle_settings")
    if "details" in UI._parts.opened and name != "status":      # that card lies over others, and has lines of the same names
        _open("close the numbers", "status")
    if name.startswith("image."):
        if APP.controls.tool != "picture":
            press("picture", "tool.picture")
        if name == "image.browse" and (found := place_of(UI, name)):       # it has a button, too, where there is room
            return found
    button = next((button for start, button in MENUS.items() if name.startswith(start) and name != "scene.gallery"), None)
    if name in IN_THE_MENU_OF_A_SMALL_WINDOW and place_of(UI, name) is None:
        button = "more"
    if button:
        _open(f"open the menu {button}", button)
        return place_of(UI, name)
    if (found := place_of(UI, name)) is not None:
        return found
    for section in list(UI.inspector.folded):                   # the walk folds them
        _open(f"unfold {section}", section)
    if tool := _tool_for(name):
        if name == "brush_angle":                       # only for what is not round, which a crystal and a nozzle always are
            _until_the_force_acts(name)                 # one that is still waiting may have no such shapes
            if ENG.potential.lattice and not ENG.potential.near:
                return None
            press("a shape with an angle", "tool.paint", "shape.line")
            tool = TOOLS["paint"]
        if APP.controls.tool != tool.key:
            press(tool.key, f"tool.{tool.key}")
        if place_of(UI, name) is None and UI.options.has_more and not UI.options.card.visible:
            _open("more settings of the tool", "options.more")
    return place_of(UI, name)


def _aim(name):
    """The place of a widget, with the cursor over it."""
    return (_reach(name) and _settle(name)) or (_reach(name) and _settle(name))


def _until_the_force_acts(label):
    """Another force waits for its field (Session._with_force). When it acts, the settings get other rows, and what is below
    them moves."""
    for _ in range(STAGES):
        if SESSION.pending.waits:
            step(label)
    expect(not SESSION.pending.waits, f"{label}: the force that was chosen does not act")


def _possible(name):
    return name not in COMMANDS or COMMANDS[name].enabled(SESSION)


def press(label, *command_ids, frames=1):
    """Click the widgets of these commands, one after the other, and go on for some frames."""
    for id_ in command_ids:
        possible = _possible(id_)
        _until_the_force_acts(label)
        found = _aim(id_)
        if possible and not _possible(id_):             # as the colours of another palette are not, where charges have theirs
            continue
        if found is None:
            expect(False, f"{label}: there is no widget for {id_}")
            continue
        STATS["presses"] += 1
        CLICKED.add(id_)
        before = len(RAN)
        _click(f"{label}: {id_}", found[1])
        if id_ not in RAN[before:] and (now := place_of(UI, id_)) and now[1] != found[1]:
            _click(f"{label}: {id_}", now[1])           # a note has come up over it, just then
        if id_ in RAN[before:]:
            PRESSED.add(id_)
        elif id_ in COMMANDS:       # what is chosen already is not chosen again
            active = COMMANDS[id_].active
            expect(active is not None and active(SESSION), f"{label}: a click on the widget of {id_} did not run it")
        if id_.startswith(("potential.", "color.")):    # the legend follows two frames later, and it moves other things
            _until_the_force_acts(label)
            step(label, 3)
        elif id_.startswith("scene.") and SESSION.pending.waits:        # that of springs comes some frames later
            _until_the_force_acts(label)
            step(label)
    if frames > 1:
        step(label, frames - 1)


def _slide(label, key, value, widget):
    scale = 1.0 / UI.ui.window.w, 1.0 / UI.ui.window.h

    def at(x, y, panel=widget.panel, scale=scale):
        """A place of the widget's card for the cursor."""
        return (panel.rect.x + x) * scale[0], 1.0 - (panel.rect.y - panel.scroll + y) * scale[1]
    if isinstance(widget, Dial):
        (x, y), r = widget.rect.centre, widget.rect.w / 2 - 4
        if value == "default":
            for _ in range(5):      # if the frames took too long for a double click, it was two clicks
                _click(f"{label}: {key}", at(x, y - r / 2), double=True)
                if math.isclose(widget.value.get(), widget.value.default):
                    break
                time.sleep(1.2 * Motion.DOUBLE_CLICK)       # or the next click would belong to the last one
        else:                       # almost to the right, from above or from below
            side = -1.0 if value == "min" else 1.0
            step(f"{label}: {key} {value}", 2, held={LMB}, cursor=at(x, y + side * r), to=at(x + r, y + side * 0.06 * r))
            release()
    elif value in ("min", "max"):
        left, width, middle = widget.track()
        start, end = (left, left - 40.0) if value == "min" else (left + width - 1.0, left + width + 40.0)
        release(at(start, middle))
        step(f"{label}: {key} {value}", 2, held={LMB}, cursor=at(start, middle), to=at(end, middle))
        release()
    elif value == "default" and _double_click(f"{label}: {key} default", widget, at):
        pass
    else:
        number = widget.value.default if value == "default" else value
        time.sleep(max(0.0, _last_typed.get(key, 0.0) + 1.2 * Motion.DOUBLE_CLICK - time.perf_counter()))
        _click(f"{label}: the number of {key}", at(*widget.number_box().centre))
        _last_typed[key] = time.perf_counter()
        step(f"{label}: {key} {number}", text=repr(float(number)), keys=[KeyPress("enter")])


def slide(label, frames=1, **values):
    """Set parameters by their sliders. A value is "min" or "max": the knob is dragged there and beyond; "default": a double
    click; or a number, which is typed. Returns whether all of them could be found."""
    known = True
    for key, value in values.items():
        found = _aim(key)
        if found is None:
            known = False
            continue
        STATS["slides"] += 1
        SET.add(key)
        _slide(label, key, value, found[0])
        if (now := place_of(UI, key)) and now[1] != found[1]:
            _slide(label, key, value, now[0])           # a note has come or gone above it, just then
    if frames > 1:
        step(label, frames - 1)
    return known


_last_typed = {}


def _double_click(label, slider, at):
    """On its label. Returns whether that has set the default: it does not if the frames took too long for it."""
    _click(label, at(slider.rect.x + 3.0, slider.rect.y + slider.rect.h / 2 - 6.0), double=True)
    done = math.isclose(slider.value.get(), slider.value.default)
    if not done:
        _close_what_is_open()
    return done


def look(label, lit=True):
    """One more frame, which is read back: all of its colours are numbers and, if it is to be lit, not all of the scene is
    black. Offscreen only: reading the image buffer of a visible window outside show() aborts in GGUI, and there the frame is
    on screen anyway."""
    WIN.read_back = not ARGS.visible
    was_open = APP.controls.ui_open
    APP.controls.ui_open = False                    # the cards are light enough, and so is the ring
    step(label, cursor=panel() if APP.controls.page else (0.5, 0.0))
    APP.controls.ui_open = was_open
    UI.hit(0.0, 0.0)                                # they come back
    WIN.read_back = False
    if not ARGS.visible:
        width, height = WIN.last_image.shape[:2]
        scene = WIN.last_image[:, height // 5:height * 9 // 10]         # without the legend, messages and the button
        expect(np.isfinite(scene[::3, ::3]).all(), f"{label}: a frame with colours that are no numbers")
        expect(not lit or lit_fraction(scene) > 0.0, f"{label}: empty frame")


def release(cursor=None):
    step("release", cursor=cursor)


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
        press(label, "view_density" if VIEW.show_potential else "view_potential", "arrows", frames=frames)


def reset_view():
    press("reset", "reset_view", frames=FRAMES)
    CAM.update(1.0)                     # it glides


def reopen():
    """Go on after something has closed the window."""
    WIN.running, SESSION.quit = True, False


def finish():
    APP.close()
    print(json.dumps({
        "solver": ARGS.solver, "visible": ARGS.visible, "ok": not FAILURES, "failures": FAILURES[:20],
        "seconds": round(time.perf_counter() - T0, 1), **STATS,
        # (what there is, what has been used): two runs of this may share the work
        "used": {name: (sorted(there), sorted(used)) for name, there, used in (
            ("commands", POSSIBLE, set(RAN)), ("widgets", POSSIBLE - set(NO_WIDGET), PRESSED),
            ("sliders", set(SETTINGS.params) - (set() if PM else GAS_PARAMS), SET),
            ("menu rows", ON_MENUS - (set(COMMANDS) - POSSIBLE), CLICKED))},
    }), flush=True)
    sys.exit(0 if not FAILURES else 1)


def wait_rebuild(label):
    """Frames until the kernel follows the parameters: enough for the one that is being built and the one after it
    (physics.kernel_build)."""
    def current():
        return not ENG.shows_field or ENG.field.kernel_params == ENG.potential.shape(ENG.force_params)
    for _ in range(2 * STAGES):
        if current():
            return
        step(label)
    expect(current(), f"{label}: the kernel does not follow the parameters")


# ====================================================================== the tables

GAS_PARAMS = {"sound_speed", "polytropic_gamma"}
_GGUI_NAMES = {name: key for key, name in GGUI_KEYS.items()}
# (what to press, command) for every chord, and for those that a window without a hook can report
CHORDS = [((KeyPress(chord.key, chord.ctrl, chord.shift),) if chord.key not in _GGUI_NAMES else
           (_GGUI_NAMES[chord.key], *[CTRL] * chord.ctrl, *[SHIFT] * chord.shift), id_) for chord, id_ in KEYMAP]
GGUI_CHORDS = [(keys, id_) for keys, id_ in CHORDS if not isinstance(keys[0], KeyPress)]
SWITCHES = [id_ for id_, command in COMMANDS.items()
            if command.active is not None and "." not in id_ and id_ != "view_density"]
CHOICES = [id_ for id_, command in COMMANDS.items() if command.active is not None and id_ not in SWITCHES]


def commands_by_key(chords=CHORDS):
    for keys, id_ in chords:
        before = len(RAN)
        tap(f"key of {id_}", *keys)
        expect(id_ in RAN[before:], f"{keys} did not run {id_}")
        if id_ in PAGES.values():                   # which then get the keys, their own among them
            expect(APP.controls.page and UI.takes_keys(), f"{keys} did not open anything")
            tap(f"key of {id_}, again", *keys)
            expect(not APP.controls.page, f"{keys} did not close it")
        elif id_ in SWITCHES:                       # and back again
            tap(f"key of {id_}, again", *keys)
    expect(not WIN.running, "Ctrl+Q did not close the window")
    reopen()
    if SESSION.playback.paused:                     # by the key for a single step
        tap("go on", SPACE)
    expect(not SESSION.playback.paused, "Space did not let the simulation go on")
    # The force first: with charges the automatic colours are those of the charge, and the palettes are grey
    press("the usual force, colours and tool", "potential.gravity", "color.auto", "palette.ember", "tool.paint")


def without_a_hook():
    """As where Windows' messages cannot be had: only the keys that GGUI knows, no wheel, no text."""
    reader, APP.reader = APP.reader, InputReader(WIN, CAM.width, CAM.height)
    commands_by_key(GGUI_CHORDS)
    paint("no hook: paint")
    drag("no hook: pan", {SPACE, LMB}, (0.3, 0.3), (0.7, 0.7))
    press("no hook: a menu", "reset_view")
    HOOK.keys.clear()
    HOOK.text, HOOK.wheel, APP.reader = "", Wheel(), reader


def _rows_of_the_menus():
    """The names of all rows that are on offer now."""
    for menu in (PICTURE_MENU, EDIT_MENU, MORE_MENU):
        for group in menu:
            yield from (row if isinstance(row, str) else row.id for row in group.rows(SESSION))


def commands_by_widget():
    """Every command that has a widget, first without charges, then with them."""
    ON_MENUS.update(_rows_of_the_menus())
    done = {"quit", *NO_WIDGET, *SOLVERS}           # solvers()
    for kind in ("gravity", "coulomb"):
        press(f"commands with {kind}", f"potential.{kind}")
        for id_, command in COMMANDS.items():
            _until_the_force_acts(f"before {id_}")
            if ENG.potential is not registry.POTENTIALS[kind]:      # a scene has brought another, at random with "Surprise me"
                press(f"back to {kind} before {id_}", f"potential.{kind}")
                _until_the_force_acts(f"before {id_}")
            if not command.enabled(SESSION):
                continue
            POSSIBLE.add(id_)
            before = command.active(SESSION) if command.active is not None else None
            if id_ in done or (id_ in CHOICES and before):      # what is chosen has its turn on the way back
                continue
            done.add(id_)
            press(f"press {id_}", id_, frames=SWITCHING if id_.startswith(("physics.", "render.")) else FRAMES)
            if id_ in CHOICES or id_ == "view_potential":
                expect(command.active(SESSION), f"{id_} was chosen, but is not active")
            elif id_ in SWITCHES:
                expect(command.active(SESSION) != before, f"{id_} was pressed, but nothing changed")
                if id_ == "help":                               # the button lies under it
                    _click("a press beside the help", (0.02, 0.02))
                else:
                    press(f"press {id_} again", id_)
                expect(command.active(SESSION) == before, f"{id_} did not go back")
            if id_.startswith(("color.", "palette.", "render.")):
                look(f"with {id_}")
    first = ["potential.coulomb", "charge.plus", "whirl.left", "grab.hold", "shape.disk", "paint.spray", "throw.once",
             "tool.paint", "potential.gravity", "color.auto", "palette.ember", "render.x1",
             *["view_density", "physics.x1", "gas.none"] * PM, "scene.two_disks"]
    press("back to the start", *first, frames=SWITCHING)
    if SESSION.playback.paused:
        press("go on", "play_pause")


def _type_a_number(label, key):
    """Somewhere between the ends of the slider, whose range may depend on the force."""
    value = ParamValue(SESSION, key)
    number = float(f"{value.spec.from_unit(0.4):.3g}")
    expect(slide(f"{label}: type {key}", **{key: number}), f"{label}: there is no slider for {key}")
    expect(math.isclose(value.get(), number, rel_tol=1e-6), f"{label}: {number} was typed for {key}, and it is {value.get()}")


def sliders_at_their_ends():
    """Every slider, those of the forces with each potential and each gas model, painting at both ends."""
    own = {key for potential in registry.POTENTIALS.values() for key in potential.params} | GAS_PARAMS
    pictures = ["exposure", "contrast", "dot_size"]
    # brush_and_zoom, time_and_strokes, place_pictures, tools_in_hand, and the walls below
    elsewhere = {"brush_radius", "spawn_rate", "picture_size", "tool_strength", "brush_angle", "box_size", "wall_bounce",
                 *pictures}
    shared = [key for key in SETTINGS.params if key not in own | elsewhere]
    typed = {"uniform_gravity_angle"}               # a dial has no number to type into
    for kind, potential in registry.POTENTIALS.items():
        press(f"potential {kind}", f"potential.{kind}", frames=FRAMES)
        paint(f"{kind}: spawn")
        erase(f"{kind}: erase", 1)
        if ENG.shows_field:         # with the range that follows the picture, and with one that stays
            both_views(f"{kind}: views", FRAMES)
            look(f"{kind}: views")
            press(f"{kind}: views, their ranges stay", "auto_exposure", frames=FRAMES)
            press(f"{kind}: views, their ranges follow", "auto_exposure")
            both_views(f"{kind}: views off")
        if potential.uses_charge:
            for charge in ("mixed", "minus", "plus"):       # ends with the default
                press(f"{kind}: charge {charge}", f"charge.{charge}")
                paint(f"{kind}: paint {charge}")
            press(f"{kind}: show the charge", "color.charge", frames=FRAMES)
            look(f"{kind}: show the charge")
        not_here = {*registry.COMMON_PARAMS} - {*potential.all_params}      # springs have no range and no softening
        here = [key for key in (*potential.params, *shared)
                if key not in not_here and (key != "pin_mass" or TOOLS["pin"].enabled(SESSION))]
        for key in here:
            if not ParamValue(SESSION, key).enabled():      # it is grey, and stays where it is
                before = SESSION.param(key)
                slide(f"{kind}: {key} is grey", **{key: "min"})
                expect(SESSION.param(key) == before, f"{kind}: {key} is grey and could be moved")
                continue
            for end in ("min", "max"):
                expect(slide(f"{kind}: {key} {end}", **{key: end}), f"{kind}: there is no slider for {key}")
                spec = ParamValue(SESSION, key).spec        # its range may depend on the force
                wanted = spec.low if end == "min" else spec.high
                close = 5.0 if key == "uniform_gravity_angle" else 0.0      # a dial has no last number
                expect(abs(SESSION.param(key) - wanted) <= close, f"{kind}: {key} is {SESSION.param(key)} at its {end}")
                wait_rebuild(f"{kind}: {key} {end} (rebuilt)")
                paint(f"{kind}: {key} {end} + spawn")
        for key in [key for key in here if key not in typed and ParamValue(SESSION, key).enabled()]:
            typed.add(key)
            _type_a_number(kind, key)
        defaults = dict.fromkeys(here, "default")
        slide(f"{kind}: defaults", **defaults)
        for key in defaults:
            value = ParamValue(SESSION, key)
            expect(math.isclose(value.get(), value.default), f"{kind}: {key} is {value.get()} and not its default")
        wait_rebuild(f"{kind}: defaults (rebuilt)")
        for lattice, end in (("square", "min"), ("hexagonal", "max"), ("hexagonal", "default")) if potential.near else ():
            press(f"{kind}: {lattice}", "clear", f"lattice.{lattice}")      # the spacing can be changed in an empty world
            expect(slide(f"{kind}: spacing {end}", spacing=end), f"{kind}: there is no slider for the spacing")
            spec = ParamValue(SESSION, "spacing").spec
            expect(ENG.spacing == {"min": spec.low, "max": spec.high}.get(end, ParamValue(SESSION, "spacing").default),
                   f"{kind}: the spacing is {ENG.spacing} at its {end}")
            paint(f"{kind}: spacing {end} + spawn", FRAMES)
    # The last one has charges. Without them the colours cannot stand for them
    press("colours of the charge", "color.charge")
    expect(VIEW.color_by == "charge", "the colours do not stand for the charge")
    press("no charges any more", "potential.gravity", frames=FRAMES)
    expect(VIEW.color_by == "auto", "the colours stand for charges that are not there")

    reset_view()
    press("walls", "walls")
    _until("the view goes to the walls", lambda: not CAM.gliding and not SESSION.sight.flashing, 5.0)
    (x0, y0), (x1, y1) = CAM.screen_to_world(*SESSION.free_area()[:2]), CAM.screen_to_world(*SESSION.free_area()[2:])
    left, bottom, right, top = ENG.particles.box
    expect(x0 <= left and y0 <= bottom and right <= x1 and top <= y1, "the walls are not all in view")
    for kind in "lennard_jones", "gravity":
        press(f"walls: potential {kind}", f"potential.{kind}", frames=FRAMES)
        for key in "wall_bounce", "box_size":
            for end in ("min", "max", "default"):
                expect(slide(f"walls: {key} {end}", FRAMES, **{key: end}), f"there is no slider for {key}")
                paint(f"walls: {key} {end} + spawn")
            _type_a_number(f"walls with {kind}", key)
            slide(f"walls: {key} back", **{key: "default"})
    press("no walls any more", "walls", frames=FRAMES)
    expect(not ENG.walls and ENG.box.side == 0.0, "the walls are still there")
    reset_view()

    for model, row in registry.GAS_MODELS.items() if PM else ():
        press(f"gas {model}", f"gas.{model}", frames=FRAMES)
        for key in ("sound_speed", *["polytropic_gamma"] * row.uses_gamma) if model != "none" else ():
            for end in ("min", "max", "default"):
                expect(slide(f"gas {model}: {key} {end}", **{key: end}), f"gas {model}: there is no slider for {key}")
                paint(f"gas {model}: {key} {end}")
            _type_a_number(f"gas {model}", key)
            slide(f"gas {model}: {key} back", **{key: "default"})
    if PM:
        press("no gas", "gas.none", frames=FRAMES)
    for key in pictures:
        for end in ("min", "max"):
            slide(f"{key} {end}", FRAMES, **{key: end})
        _type_a_number("picture", key)
        slide(f"{key} default", FRAMES, **{key: "default"})


def other_widgets():
    """Those that are no commands: caps. The script does not throttle, so they are only set."""
    for cap in SESSION.fps_caps:
        press(f"FPS cap {cap:g}", f"fps_cap.{cap:g}")
        expect(APP.controls.fps_cap == cap, f"FPS cap {cap:g}: the cap is {APP.controls.fps_cap}")


def _until(label, done, seconds=5.0):
    """Frames until something is done that a thread does."""
    end = time.perf_counter() + seconds
    while not done():
        step(label)
        if time.perf_counter() > end:
            return expect(False, f"{label}: nothing came of it")


def place_pictures():
    """Every picture on offer, at both ends of its size: placed and undone, and taken back in both ways."""
    pictures = SESSION.pictures
    tap("clear", 'c')
    offered = pictures.offered()
    expect(offered, "there is no picture on offer")
    for _, name in offered:
        press(f"choose {name}", f"image.{name}")
        _until(f"read {name}", lambda name=name: pictures.image is not None and pictures.image.name == name)
        for size in ("max", "min", "default"):
            slide(f"{name}: its size {size}", picture_size=size)
            before = ENG.live_count
            step(f"{name}: a click", held={LMB}, cursor=SCENE)
            release(SCENE)
            # A small one can be there already, after these two frames: then this undoes it
            expect(pictures.placement is not None or ENG.live_count > before, f"{name}: the click did not start it")
            tap(f"{name}: undone at once", CTRL, "z")
            expect(pictures.placement is None and ENG.live_count == before, f"{name}: it came all the same")
            step(f"{name}: a click", held={LMB}, cursor=SCENE)
            step(f"{name}: Esc", held={LMB, ESCAPE}, cursor=SCENE)
            release(SCENE)
            if ENG.live_count > before:         # it was too late: Esc takes back only what is not there yet
                press(f"{name}: undo it", "undo")
            expect(pictures.placement is None and ENG.live_count == before, f"{name}: Esc did not cancel it")
            paint(f"{name}: place it", 1)
            _until(f"{name}: wait for it", lambda: pictures.placement is None)
            expect(ENG.live_count > before, f"{name}: nothing was added")
            press(f"{name}: undo it", "undo")
            expect(ENG.live_count == before, f"{name}: {ENG.live_count} particles after undo, not {before}")
    _type_a_number("picture", "picture_size")
    slide("the usual size", picture_size="default")
    press("the paint tool again", "tool.paint")
    paint("something to go on with")


# ====================================================================== the scenes

def brush_and_zoom():
    """The smallest and the largest brush, and each at both ends of the zoom, all of them by drags."""
    before = len(RAN), ENG.num_active
    step("click on panel does not spawn", held={LMB}, cursor=panel())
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
            slide(f"{size} brush", brush_radius=size)
            paint(f"spawn with {size} brush at {end} zoom")
            erase(f"erase with {size} brush at {end} zoom")
        both_views(f"both views at {end} zoom", FRAMES)
        both_views("views off")
        drag(f"pan at {end} zoom", {SPACE, LMB}, (0.3, 0.3), (0.9, 0.9))
        look(f"{end} zoom", lit=end == "min")
        reset_view()
    _type_a_number("brush", "brush_radius")
    slide("brush default", brush_radius="default")


def wheel_and_views():
    """The wheel (towards the cursor, both limits, not over a panel), the buttons for the zoom, and panning far away."""
    step("wheel in", cursor=SCENE, wheel=3)
    CAM.update(1.0)
    expect(CAM.zoom > 1.0, f"wheel in: zoom {CAM.zoom} did not grow")
    for notches in (-200, 500):
        step("wheel to the limit", cursor=SCENE, wheel=notches)
        step("on the way there", 3 * FRAMES)
        paint("spawn after the wheel")
        erase("erase after the wheel")
    press("fit", "fit")
    step("the view fits", 3 * FRAMES)
    CAM.update(1.0)
    zoom = CAM.zoom
    step("wheel over the panel", 2, cursor=panel(), wheel=-5)
    expect(CAM.zoom == zoom, "wheel over the panel zoomed the view")
    expect(UI.inspector.scroll > 0.0 or not UI.inspector.scroll_limit, "wheel over the panel did not scroll it")
    for button in ("zoom_out", "zoom_in"):
        before = CAM.zoom
        press("a button for the zoom", *[button] * 3)
        CAM.update(1.0)
        expect((CAM.zoom > before) == (button == "zoom_in") and CAM.zoom != before, f"{button}: {before} to {CAM.zoom}")
        paint(f"spawn after {button}")
    for keys, start, end in (({SPACE, LMB}, (0.75, 0.85), (0.2, 0.15)), ({MMB}, (0.2, 0.15), (0.9, 0.9))):
        for _ in range(6):
            drag("pan", keys, start, end)
        paint("spawn far away")
        erase("erase far away")
    reset_view()
    for key in ("speed", "direction", "spread"):        # the sums of the colours at any zoom
        press(f"show {key}", f"color.{key}", frames=FRAMES)
        for notches in (4, -6, 2):
            step(f"show {key}, wheel", FRAMES, cursor=SCENE, wheel=notches)
        look(f"show {key}")
    press("automatic colours", "color.auto")
    reset_view()


def the_wheel_with_a_key():
    """Density and size of each tool, at the pointer; over a card neither of them, nor does it scroll."""
    for key, tool in TOOLS.items():
        press(f"wheel: {key}", f"tool.{key}")
        for held, param in ((CTRL, amount_of(SESSION, tool)), (SHIFT, tool.size)):
            before = param and SESSION.param(param)
            for notches in (-1, 3):
                step(f"wheel with {held}: {key}", 2, held={held}, cursor=SCENE, wheel=notches)
                expect(APP.canvas_layer.tag is not None, f"wheel with {held}: {key}: it says nothing")
            hidden = param == "tool_strength" and APP.controls.grab == "hold" and key == "drag"
            hidden = hidden or param == "spacing" and ENG.live_count > 0
            expect(param is None or hidden or SESSION.param(param) != before, f"wheel with {held}: {key}: {param} stayed")
            if param is not None and not hidden:
                SESSION.set_param(param, before)
    for kind in "lennard_jones", "springs":             # which are as dense as their lattice: something else changes
        press(f"wheel: potential {kind}", f"potential.{kind}", frames=FRAMES)
        for key in "paint", "throw":
            press(f"wheel: {key}", f"tool.{key}")
            param = amount_of(SESSION, TOOLS[key])
            before = SESSION.param(param)
            step(f"wheel with {kind}: {key}", 2, held={CTRL}, cursor=SCENE, wheel=-1)
            expect(SESSION.param(param) != before, f"wheel with {kind}: {key}: {param} stayed")
            SESSION.set_param(param, before)
    press("wheel: gravity again", "potential.gravity", frames=FRAMES)
    zoom, scroll, density = CAM.zoom, UI.inspector.scroll, SESSION.param("spawn_density")
    press("wheel: paint", "tool.paint")
    step("wheel with Ctrl over the panel", 2, held={CTRL}, cursor=panel(), wheel=-3)
    expect((CAM.zoom, UI.inspector.scroll, SESSION.param("spawn_density")) == (zoom, scroll, density),
           "wheel with Ctrl over the panel did something")


def time_and_strokes():
    """Pause, in which everything else goes on; and strokes, at both ends of the spray rate."""
    press("pause", "play_pause")
    now = ENG.sim_time
    paint("paused: spawn")
    erase("paused: erase")
    if PM:
        both_views("paused: views", 3)
        slide("paused: another force range", 6, gravity_range=100.0)
        expect(SESSION.param("gravity_range") == 100.0, f"100 was typed, and the range is {SESSION.param('gravity_range')}")
        slide("paused: force range back", 6, gravity_range="default")
        both_views("paused: views off")
    expect(ENG.sim_time == now, "the time went on while paused")
    press("one step", "single_step", frames=2)
    expect(ENG.sim_time > now, "a single step did nothing")
    press("go on", "play_pause")
    for key in ("minus", "plus"):
        tap(key, KeyPress(key))
    expect(not SESSION.playback.paused and APP.controls.time_scale == 1.0, "the simulation did not go on at its old speed")

    for rate in ("min", "max"):
        slide(f"spray rate {rate}", spawn_rate=rate)
        before = ENG.num_active
        paint(f"spray in one place, rate {rate}", 12)
        drag(f"spray along a line, rate {rate}", {LMB}, (0.7, 0.85), (0.3, 0.15), 12)
        step(f"spray onto the panel, rate {rate}", 4, held={LMB}, cursor=SCENE, to=panel())
        step(f"spray from the panel, rate {rate}", 4, held={LMB}, cursor=panel(), to=SCENE)
        release()
        expect(ENG.num_active > before, f"spray rate {rate}: nothing was painted")
    _type_a_number("spray", "spawn_rate")
    slide("spray rate default", spawn_rate="default")


def tools_in_hand():
    """What the left button does with each of them, and what the others go on doing."""
    paint("tool: something to erase", 1)
    press("tool: erase", "tool.erase")
    before = ENG.live_count
    drag("tool: erase with the left button", {LMB}, SCENE, (0.6, 0.6))
    step("tool: count what is left", 6)
    expect(ENG.live_count < before, "the eraser in the left hand erased nothing")
    press("tool: move view", "tool.move")
    before, corner = ENG.num_active, CAM.cam_x
    drag("tool: move the view", {LMB}, SCENE, (0.7, 0.5))
    expect(CAM.cam_x != corner and ENG.num_active <= before, "the view did not move, or something was painted")
    erase("tool: erase with the right button")
    press("tool: paint again", "tool.paint")
    before = ENG.num_active
    paint("tool: paint again", 1)
    expect(ENG.num_active > before, "the brush painted nothing")
    reset_view()
    for let_go in ("rest", "on"):
        paint("tool: something to hold", 1)
        press("tool: hold", "tool.drag", "grab.hold", f"let_go.{let_go}")
        before = ENG.live_count
        step("tool: hold", 6, held={LMB}, cursor=SCENE, to=(0.6, 0.6))
        expect(ENG.hand.holds(ENG), "tool: the hand holds nothing")
        look("tool: hold")
        release()
        expect(not ENG.hand.holds(ENG) and ENG.live_count <= before, "tool: the hand did not let go")
        press("tool: paint", "tool.paint")
    press("tool: sweep", "tool.drag", "grab.drag")
    for key in PUSHERS:
        press(f"tool: {key}", f"tool.{key}")
        for end in ("min", "max", "default"):
            slide(f"tool: {key}: its strength {end}", tool_strength=end)
            drag(f"tool: {key}, strength {end}", {LMB}, SCENE, (0.6, 0.6), 6)
            expect(ENG.tool_force == NO_FORCE, f"tool: {key} still pulls")
            press(f"tool: undo {key}", "undo")
    _type_a_number("tool", "tool_strength")
    press("tool: hold again", "tool.drag", "grab.hold", "tool.attract")
    slide("tool: the usual strength", tool_strength="default")
    _shapes_and_streams()
    for key in TOOLS:
        _over_the_cards_and_cancelled(key)
    press("tool: the first one", "tool.paint")
    tap("make room", 'c')
    paint("something to go on with")
    reset_view()


def _shapes_and_streams():
    """Each shape painted and thrown, those with an angle at every end of it, and what a nozzle pours."""
    for shape in SHAPES:
        tap("make room", 'c')
        for key in ("paint", "throw"):
            press(f"tool: {key} a {shape}", f"tool.{key}", f"shape.{shape}")
            for end in ("min", "max", "default") if SHAPES[shape].half_width else ("",):
                if end:
                    slide(f"tool: {key} a {shape}, its angle {end}", brush_angle=end)
                before = ENG.live_count
                drag(f"tool: {key} a {shape} {end}", {LMB}, SCENE, (0.55, 0.6), 3)
                expect(ENG.live_count > before, f"tool: {key} a {shape} {end}: there are no more than before")
        look(f"tool: {shape}")
    press("tool: a line for its angle", "shape.line")
    _type_a_number("tool", "brush_angle")
    slide("tool: the usual angle", brush_angle="default")
    press("tool: a disk again", "shape.disk", "throw.stream")
    tap("make room", 'c')
    drag("tool: pour", {LMB}, SCENE, (0.6, 0.6), 20)
    expect(ENG.live_count > 0, "tool: nothing came out of the nozzle")
    look("tool: pour")
    press("tool: throw once", "throw.once")


def _over_the_cards_and_cancelled(key):
    """A drag goes on beyond a card, which gets nothing of it, and Esc ends it although the button is still down."""
    press(f"tool: {key}", f"tool.{key}")
    step(f"tool {key}: onto a card", 3, held={LMB}, cursor=SCENE, to=panel())
    step(f"tool {key}: back to the scene", 3, held={LMB}, cursor=panel(), to=(0.5, 0.6))
    layer = APP.canvas_layer
    expect(APP.router.owner is layer, f"tool {key}: a card took the drag")
    step(f"tool {key}: Esc", held={LMB, ESCAPE}, cursor=(0.5, 0.6))
    expect(layer.gesture.owner is None and layer._use is None, f"tool {key}: Esc did not end it")
    if SESSION.pictures.placement is not None:      # Esc ends one thing at a time, or the picture came just then
        SESSION.pictures.drop()
    before, corner = ENG.num_active, CAM.cam_x
    step(f"tool {key}: the button is still down", 3, held={LMB}, cursor=(0.5, 0.6), to=(0.3, 0.4))
    expect(ENG.num_active <= before and CAM.cam_x == corner, f"tool {key}: it went on after Esc")
    release()


def cards():
    """What the cards do besides setting something: folding, opening, hiding, tooltips and the help."""
    before = ENG.num_active
    _click("fold the forces", place_of(UI, "force")[1])
    expect(not UI.inspector.is_open("force") and place_of(UI, "friction") is None, "the forces did not fold")
    slide("unfold them for a slider", friction="default")
    expect(UI.inspector.is_open("force"), "the forces did not unfold")
    sections = [widget.key for widget in UI.inspector.widgets if isinstance(widget, SectionHeader)]
    for is_open in (False, True):
        for section in sections:
            if UI.inspector.is_open(section) != is_open:
                _open(f"a click on {section}", section)
            expect(UI.inspector.is_open(section) == is_open, f"a click on {section} did not fold or unfold it")
    for is_open in (True, False):
        _click("all numbers", place_of(UI, "status")[1])
        step("all numbers", FRAMES)
        expect(UI.details.visible == is_open, "a click on the status did not open or close the card of all numbers")
    release(place_of(UI, "undo")[1])
    time.sleep(Motion.TOOLTIP_DELAY)
    step("a tooltip", 2)
    expect(UI.ui.floating.tooltip.open, "there is no tooltip")
    _click("the sign of the program", place_of(UI, "logo")[1])
    expect(ENG.num_active <= before, "clicks on the cards painted something")

    press("hide the settings", "toggle_settings")
    expect(not UI.inspector.visible, "the card of the settings is still there")
    paint("spawn where the settings were", cursor=(0.95, 0.5))
    press("show the settings", "toggle_settings")
    slide("a setting that is not the usual one", contrast="max")
    _click("back to the usual settings", place_of(UI, "look.reset")[1])
    expect(not SESSION.edits.differs("look"), "the sign of the section did not take its settings back")
    tap("hide panels (M)", 'm')
    expect(not APP.controls.ui_open, "M did not hide the panels")
    before = ENG.num_active
    paint("spawn where the settings were", cursor=(0.95, 0.5))
    expect(ENG.num_active > before, "nothing was painted where the settings were")
    tap("another tool", KeyPress("2"))
    expect(UI._tool_mark.visible and UI.ui.cards.bare.told, "nothing shows which tool it is")
    tap("the first tool", KeyPress("1"))
    press("show the panels with the button", "toggle_panel")
    expect(APP.controls.ui_open, "a click on the button did not show the panels")

    tap("the help", KeyPress("f1"))
    step("the help", 3 * FRAMES)
    look("the help", lit=False)
    tap("a key of a command under the help", 'c')
    expect(ENG.num_active and APP.controls.page, "a key went past the help")
    tap("the end of the help", ESCAPE)
    expect(not APP.controls.page and not SESSION.notices.showing or
           "quit" not in SESSION.notices.current.text, "Esc did more than to close the help")


def tour():
    """Every card and every menu is opened, and every tool used, whatever the size of the window and of the interface."""
    at = f"{CAM.width}x{CAM.height}, size {APP.controls.ui_scale:.2g}"
    tap(f"{at}: make room", 'c')                 # N-body has little
    for menu in ("scene", "more"):
        _open(f"{at}: menu {menu}", menu)
        expect(APP.controls.page == "gallery" if menu == "scene" else UI.ui.floating.menu.open,
               f"{at}: a click on {menu} did not open what is behind it")
        step(f"{at}: menu {menu}", FRAMES)
        _close_what_is_open()
    for is_open in (True, False):
        _open(f"{at}: all numbers", "status")
        expect(UI.details.visible == is_open, f"{at}: a click on the status did not open or close the card of all numbers")
    for section in list(UI.inspector.folded):
        _open(f"{at}: unfold {section}", section)
    expect(not UI.inspector.folded, f"{at}: these sections stay folded: {UI.inspector.folded}")
    tap(f"{at}: the help", KeyPress("f1"))
    step(f"{at}: the help", FRAMES)
    expect(APP.controls.page, f"{at}: F1 did not open the help")
    tap(f"{at}: the help", ESCAPE)
    for key in TOOLS:
        press(f"{at}: {key}", f"tool.{key}")
        if key == "picture":
            press(f"{at}: a picture", f"image.{SESSION.pictures.offered()[0][1]}")
            _until(f"{at}: read it", lambda: SESSION.pictures.loader.opening is None)
        if UI.options.has_more:
            _open(f"{at}: more settings of {key}", "options.more")
            expect(UI.options.card.visible, f"{at}: the other settings of {key} did not open")
            _open(f"{at}: fewer settings of {key}", "options.more")
        if key == "throw":
            tap(f"{at}: make room", 'c')
        before, corner = ENG.live_count, CAM.cam_x
        drag(f"{at}: use {key}", {LMB}, (0.45, 0.5), (0.5, 0.55))
        _until(f"{at}: use {key}", lambda: SESSION.pictures.placement is None)
        step(f"{at}: use {key}", 6)
        after = ENG.live_count
        done = {"erase": after < before, "move": CAM.cam_x != corner, "pin": len(ENG.pins) == 1, **{
            pusher: SESSION.history._undo[-1].label == ("hold" if pusher == "drag" else FORCE_TOOLS[pusher].label.lower())
            for pusher in PUSHERS}}.get(
                key, after > before)
        expect(done, f"{at}: {key} did nothing")
    press(f"{at}: the first tool", "tool.paint")
    for is_open in (False, True):
        tap(f"{at}: hide or show the panels", 'm')
        _until(f"{at}: hide or show the panels", lambda on=is_open: UI.ui.cards.opacity == on, seconds=1.0)
    reset_view()
    look(f"{at}: after the tour")


def files():
    """Save, change everything, open it again, and back with one undo. Then the two pictures."""
    def at_rest():
        return not SESSION.store.busy and not SESSION.pending.waits
    _until("files: what the keys have begun", at_rest, 60.0)
    press("files: a scene", "scene.two_disks")
    paint("files: paint")
    slide("files: a setting", gravity="max")
    press("files: pause", "play_pause")
    step("files: at rest", 5)
    count, view = ENG.live_count, SESSION.edits.view()
    tap("files: save", KeyPress("s", ctrl=True, shift=True))
    _until("files: save", at_rest, 60.0)
    expect(SESSION.store.path == SAVED and os.path.exists(SAVED) and not SESSION.edited, "the scene was not saved")
    press("files: another scene", "scene.ring", frames=FRAMES)
    press("files: another solver", SOLVERS[1], frames=SWITCHING)
    press("files: other colours", "palette.ice")
    before = ENG.num_active, SESSION.edits.view()
    tap("files: open", KeyPress("o", ctrl=True))
    _until("files: open", at_rest, 60.0)
    expect(ENG.num_active == count and COMMANDS[SOLVERS[0]].active(SESSION), f"{ENG.num_active} came back, not {count}")
    expect(SESSION.edits.view() == view, f"the view is {SESSION.edits.view()}, not {view}")
    expect(SESSION.param("gravity") == SESSION.settings.params["gravity"].high, "the setting did not come back")
    press("files: undo", "undo", frames=SWITCHING)
    expect((ENG.num_active, SESSION.edits.view()["scene"]) == (before[0], "ring"), "the undo of a file is not what was there")
    for id_ in ("picture.scene", "picture.window"):
        press("files: a picture", id_)
    _until("files: pictures", lambda: len(os.listdir(PHOTOS)) >= 2 and not SESSION.store._waits, 60.0)
    for name in os.listdir(PHOTOS):
        with Image.open(os.path.join(PHOTOS, name)) as image:
            expect(image.size == (SETTINGS.width, SETTINGS.height), f"the picture {name} has {image.size} pixels")
    press("files: go on", "play_pause")
    press("files: back", SOLVERS[0], "scene.two_disks", frames=SWITCHING)


def gallery():
    """A scene with another number of particles, with the keys and by chance; and the one that is offered for a force."""
    usual, fewer, more = (option.id for option in count_choices(SESSION)[:3])
    for id_ in (more, fewer):
        press("gallery: how many", id_)
        expect(APP.controls.page and id_ == f"count.{APP.controls.scene_count}", f"{id_} was not chosen")
    press("gallery: so many", "scene.spiral")
    expect(not APP.controls.page and f"count.{ENG.scene.count}" == fewer, f"a scene with {ENG.scene.count}, not {fewer}")
    press("gallery: more of them", more, "scene.again")
    expect(f"count.{ENG.scene.count}" == more and ENG.scene.key == "spiral", f"{ENG.scene.count} again, not {more}")
    press("gallery: any", usual, "scene.surprise")
    expect(ENG.scene.key != "spiral" and ENG.scene.seed, "the surprise is the same scene")
    press("gallery: the first one", "scene.two_disks")
    tap("gallery: its key", CTRL, 'n')
    for key in ("right", "right", "enter"):             # from the one that is there
        tap(f"gallery: {key}", KeyPress(key))
    expect(not APP.controls.page and ENG.scene.key == "rectangle", f"the keys chose {ENG.scene.key}")
    press("gallery: another force", "potential.coulomb", frames=FRAMES)
    message = next((panel for panel in UI.ui.floating.toasts.panels if panel.get("answer")), None)
    expect(message is not None, "no scene is offered for charges")
    if message is not None:
        x, y = message.get("answer").centre()
        _click("gallery: load what is offered", (x / CAM.width, 1.0 - y / CAM.height))
        expect(ENG.scene.key == "charges", "the button on the message did not load the scene")
    press("gallery: back", "scene.two_disks")


def solvers():
    """The other solver, back with undo, there once more and back with its button. The cards have other widgets meanwhile."""
    usual, other = SOLVERS
    press("solver: a scene", "scene.two_disks")
    for back in ("undo", usual):
        press("solver: the other one", other, frames=SWITCHING)
        expect(COMMANDS[other].active(SESSION) and ENG.num_active, f"{other} is not in use, or nobody came along")
        paint(f"solver: paint with {other}")
        erase(f"solver: erase with {other}")
        press("solver: a scene of it", "scene.ring", frames=FRAMES)
        press("solver: its picture", "render.x2", "render.x1", frames=SWITCHING)
        look(f"solver: {other}", lit=not PM)
        for _ in range(4 if back == "undo" else 0):     # the scene, two strokes, the solver
            press("solver: undo", "undo", frames=SWITCHING)
        if back != "undo":
            press("solver: and back", back, frames=SWITCHING)
        expect(COMMANDS[usual].active(SESSION) and ENG.num_active, f"{back} did not lead back to {usual}")
        paint(f"solver: paint after {back}")
    for tool, solver in (("attract", other), ("paint", usual)):     # and a hand that is faster than the change
        press("solver: a tool", f"tool.{tool}")
        press("solver: another one again", solver, frames=1)
        paint(f"solver: {tool} while it is on its way")
        release()
        step("solver: it is there", SWITCHING)
        expect(COMMANDS[solver].active(SESSION) and ENG.tool_force == NO_FORCE, f"{tool} has survived the change to {solver}")


def interface_sizes():
    """The smallest interface and the largest, each made while the simulation runs, a tour with them, and back to the usual one,
    with which the other tables do all of this."""
    for keys, size in ((["minus"] * 3, 0.75), (["plus"] * 13, 2.0), (["0"], SETTINGS.ui_scale)):
        for key in keys:
            tap(f"interface {size}: Ctrl and {key}", KeyPress(key, True))
        expect(math.isclose(APP.controls.ui_scale, size), f"Ctrl and {keys[0]} led to {APP.controls.ui_scale} and not {size}")
        for _ in range(300):                        # frames, not seconds: a busy computer takes as many
            if APP.app_ui.scale == size:
                break
            step(f"interface {size}")
        expect(APP.app_ui.scale == size, f"interface {size}: the cards do not get their new size")
        if size != SETTINGS.ui_scale:
            tour()


def edits():
    """What undo and redo bring back."""
    paint("something to undo in the end")
    press("clear", "clear")
    expect(not ENG.num_active, "clear left particles")
    press("undo", "undo", frames=2)
    expect(ENG.num_active, "undo did not bring them back")
    step("undo while painting", 2, held={LMB}, cursor=SCENE)
    step("undo while painting", 2, held={LMB, 'u'})
    release()
    for command in ("undo", "redo", "restart", "clear", "undo"):
        press(command, command, frames=FRAMES)


def a_scene_of_ones_own():
    """What is laid into an empty world starts again with T, also after it was cleared; and a moment that was kept."""
    press("own: clear", "clear")
    paint("own: paint")
    release()
    step("own: it turns", 3)
    expect(ENG.scene.own, "a scene that was painted is not the user's own")
    count = ENG.live_count
    press("own: clear again", "clear")
    press("own: start again", "restart", frames=2)
    expect(ENG.live_count == count and ENG.scene.own, f"{ENG.live_count} came back, not {count}")
    press("own: another scene", "scene.two_disks", frames=FRAMES)
    press("own: keep it", "start.keep")
    kept = ENG.sim_time
    step("own: later", FRAMES)
    press("own: back to it", "restart")
    expect(ENG.scene.own and ENG.sim_time < kept + 1.0, "T did not come back to the moment that was kept")
    press("own: no more", "scene.two_disks")
    expect(not ENG.scene.own, "a scene from the gallery is not the user's own")


def resolution(physics, render):
    """Press the buttons; the frame of the click says so, and the next one is drawn in the new resolution."""
    ids = [f"render.x{render}", *[f"physics.x{physics}"] * PM]
    press(f"press {ids}", *ids, frames=SWITCHING)
    _expect_resolution(physics, render)


def _while_painting(*ids):
    """The mouse is busy, so there is no click."""
    for id_ in ids:
        commands.run(SESSION, id_)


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
    step("another resolution while painting", 2, held={LMB}, cursor=SCENE)
    _while_painting("physics.x2", "render.x2")
    step("another resolution while painting", 4, held={LMB}, cursor=SCENE, to=(0.8, 0.7))
    release()
    _expect_resolution(2, 2)
    for kind in [kind for kind, potential in registry.POTENTIALS.items() if not potential.near]:
        press(f"{kind} with another mesh", f"potential.{kind}")
        for physics in reversed(sizes):
            resolution(physics, 1)
            paint(f"{kind} x{physics}: spawn")
            for end in ("min", "max"):
                slide(f"{kind} x{physics}: range {end}", gravity_range=end)
                wait_rebuild(f"{kind} x{physics}: range {end} (rebuilt)")
    press("gas with another mesh", "potential.gravity", "gas.isothermal")
    for physics in reversed(sizes):
        resolution(physics, 1)
        paint(f"gas x{physics}: spawn")
    press("no gas", "gas.none")
    tap("hide panels (M)", 'm')
    _while_painting("physics.x2", "render.x2")
    step("a mesh with the panels hidden", SWITCHING)
    tap("show panels (M)", 'm')
    _expect_resolution(2, 2)
    resolution(1, 1)


def worst_case():
    """Strongest gravity, longest time step, no friction, smallest softening and range."""
    everything = {"gravity": "max", "time_scale": "max", "friction": "min", "softening_length": "min", "gravity_range": "min"}
    press("worst case", "potential.gravity")
    slide("worst case", **everything)
    wait_rebuild("worst case (rebuilt)")
    paint("worst case + spawn", 3 * FRAMES)
    step("worst case run", 2 * FRAMES)
    CAM.zoom_around_mouse(0, 0, 1e-9)
    paint("worst case at min zoom", 2 * FRAMES)
    look("worst case")
    slide("defaults", **dict.fromkeys(everything, "default"))
    reset_view()


def full_and_empty():
    """Fill to capacity, clear everything, and frames of an empty universe."""
    slide("large dense disks", spawn_density="max", brush_radius="max")
    for _ in range(60):                 # one disk per click
        if ENG.num_active >= ENG.capacity():
            break
        paint("fill to capacity", 1)
    paint("at capacity")
    notice = SESSION.notices.current    # only said once there is no room left
    expect(notice is not None and notice.text.startswith("Full: "),
           f"at capacity: {ENG.num_active} particles, and the notice is {notice}")
    expect(APP.canvas_layer.ring.color == RING_COLORS["warning"], "at capacity: the ring does not say so")
    CAM.zoom_around_mouse(0, 0, 1e-9)
    erase("erase everything", 6)
    press("clear", "clear")
    expect(ENG.num_active == 0, "clear left particles")
    step("empty universe", FRAMES)
    both_views("empty universe: views", FRAMES)
    both_views("empty universe: views off")
    paint("spawn into empty universe")
    look("a new start")
    slide("defaults", spawn_density="default", brush_radius="default")
    reset_view()


def leave():
    """A second Escape ends the loop, and so does the button."""
    while UI.cancel():                  # the walk may have opened a card, which the first Escape would close
        step("leave: close a card")
    time.sleep(QUIT_SECONDS)            # or it has ended with an Escape
    tap("escape", ESCAPE)
    expect(WIN.running, "escape: the first one closed the window")
    tap("escape again", ESCAPE)
    expect(not WIN.running, "escape: window still running")
    reopen()
    SESSION.edited = False
    press("quit button", "quit")
    expect(not WIN.running, "quit button: window still running")
    reopen()
    tap("clear", 'c')                   # or there may be no room
    slide("defaults", spawn_density="default", brush_radius="default")      # or the brush may be too thin
    paint("something to lose")
    press("quit button, after an edit", "quit")
    expect(WIN.running, "quit button: it did not say that the scene is not saved")
    press("quit button, again", "quit")
    expect(not WIN.running, "quit button: the second one did not close the window")


# ====================================================================== the grid

def _places():
    """Three places of the window while it shows the whole world: in the scene, at the left edge of the mesh, and beyond it."""
    left, right = (CAM.screen_to_world(x * CAM.width, 0.0)[0] for x in (0.0, 1.0))
    edge = -left / (right - left)
    expect(0.05 < edge < 0.45, f"the edge of the mesh is at {edge:.2f} of the window")
    return {"in the scene": (0.5, 0.6), "at the edge": (edge, 0.5), "beyond the edge": (0.7 * edge, 0.5)}


def every_tool_everywhere():
    """Each choice of each tool, at three places and while paused, when a single step comes in the middle. The panels are hidden
    in the middle of the first drag and come back in the middle of the second."""
    def whole_world():
        CAM.go_to(ENG.universe_w / 2.0, ENG.universe_h / 2.0, CAM.min_zoom, seconds=0.0)
    _close_what_is_open()
    whole_world()
    places = _places()
    for tool in TOOLS.values():
        for choice in [id_ for group in tool.choices for id_ in group if id_ != "image.browse"] or [None]:
            what = f"{tool.key}, {choice}" if choice else tool.key
            press(f"{what}: the force", "potential.coulomb" if choice in CHARGES else "potential.gravity")
            tap(f"{what}: make room", 'c')
            first = [] if choice is None or choice in tool.choices[0] or tool.key == "picture" else [tool.choices[0][0]]
            press(what, f"tool.{tool.key}", *first, *[choice] * (choice is not None))       # some go only with the first of all
            whole_world()
            for where, (x, y) in places.items():
                end = (x + 0.04, y + 0.07)
                step(f"{what} {where}", 2, held={LMB}, cursor=(x, y))
                if where != "beyond the edge":
                    step(f"{what} {where}: hide or show the panels", held={LMB}, keys=[KeyPress("m")])
                step(f"{what} {where}", 3, held={LMB}, to=end)
                release(end)
            tap(f"{what}: pause", SPACE)
            now = ENG.sim_time
            step(f"{what} while paused", 2, held={LMB}, cursor=SCENE)
            expect(ENG.sim_time == now, f"{what}: the time went on while paused")
            step(f"{what} while paused: one step", 2, held={LMB}, keys=[KeyPress("n")])
            expect(ENG.sim_time > now or not ENG.num_active, f"{what}: a single step did nothing")
            release()
            tap(f"{what}: go on", SPACE)
            expect(not SESSION.playback.paused and APP.controls.ui_open, f"{what}: still paused, or without panels")
    left_out = {id_ for tool in TOOLS.values() for group in tool.choices for id_ in group} - CLICKED - {"image.browse"}
    expect(not left_out, f"these choices were not made: {sorted(left_out)}")
    press("the usual force, tool and settings", "potential.gravity", "tool.paint", "settings.reset")
    others = {key: value for key, value in SESSION.edits.usual().items() if SESSION.edits.read(key) != value}
    expect(not others, f"the settings are not the usual ones after a reset: {others}")
    reset_view()


def every_scene_at_every_count():
    """The fewest particles on offer, as many as suit each scene, and the most."""
    offered = counts_on_offer(ENG.solver)
    for count in (offered[0], 0, offered[-1]):
        press(f"scenes with {count or 'what suits them'}", f"count.{count}")
        for key, spec in SCENES.items():
            what = f"scene {key} with {count or 'what suits it'}"
            if not COMMANDS[f"scene.{key}"].enabled(SESSION):
                expect(not PM, f"{what}: it is not on offer")
                continue
            press(what, f"scene.{key}", frames=2)
            wanted = count_for(ENG, spec, count)
            expect(ENG.scene.key == key and ENG.scene.count <= wanted, f"{what}: it is {ENG.scene}, not {wanted}")
            expect(0 < ENG.num_active <= wanted, f"{what}: {ENG.num_active} particles")
            tap(f"{what}: hide the panels", 'm')
            look(what)
            tap(f"{what}: show the panels", 'm')
    press("the usual scene", "count.0", "scene.two_disks")


# ====================================================================== and back

def _state():
    """What undo and redo have to bring back."""
    ENG.settle()
    scene = ENG.scene._replace(own=ENG.scene.own > 0)        # its number is that of its start, another one after an undo
    return ENG.settings.solver, ENG.potential.key, scene, ENG.num_active, ENG.pins.items, {
        key: SESSION.edits.read(key) for key in sorted(SESSION.edits.undone)}


def way_back(part):
    """Undo as far as it goes, with the panels hidden, and redo all of it: then everything is as it was."""
    def at_rest():
        return not SESSION.pending.waits and not SESSION.store.busy
    _close_what_is_open()
    _until(f"{part}: at rest", at_rest, 60.0)
    if not SESSION.playback.paused:
        tap(f"{part}: pause", SPACE)
    step(f"{part}: the last disks get their speeds", 2)
    before, steps = _state(), {}
    tap(f"{part}: hide the panels", 'm')
    for id_, key in (("undo", "z"), ("redo", "y")):
        steps[id_] = 0
        while COMMANDS[id_].enabled(SESSION) and steps[id_] < 200:
            step(f"{part}: {id_} {steps[id_]}", keys=[KeyPress(key, ctrl=True)])
            _until(f"{part}: {id_} {steps[id_]}", at_rest)
            steps[id_] += 1
        if id_ == "undo":
            tap(f"{part}: show the panels", 'm')
    if steps["redo"] == steps["undo"]:          # with little memory the farthest edits are forgotten on the way
        after = _state()
        expect(after == before, f"{part}: after {steps} it is {after}, not {before}")
        STATS["ways_back"] += 1
    SESSION.history._undo.clear()               # or the next table would go all of this way again
    tap(f"{part}: go on", SPACE)


# ====================================================================== the walk

WALK_KEYS = [(keys, id_) for keys, id_ in GGUI_CHORDS if id_ not in ("quit", "cancel")]
WALK_TAPS = [(keys, id_) for keys, id_ in CHORDS if id_ not in ("quit", "cancel")]
SOLVERS = ("solver.pm", "solver.nbody")[::1 if PM else -1]        # the one of this run first
WALK_MOST = 5_000_000 if PM else 12_000     # more particles than this are cleared away, or the walk would take an hour


def _anywhere():
    """A place on the screen, which may be on a card."""
    return RNG.random(), RNG.random()


def _some_stroke():
    """A drag with any button and modifier; sometimes the key of a command is pressed in the middle of it."""
    held = {RNG.choice([LMB, LMB, RMB, MMB]), *RNG.choice([(), (), (), (CTRL,), (SPACE,)])}
    start, middle, end = _anywhere(), _anywhere(), _anywhere()
    step(f"drag {sorted(held)}", RNG.randint(1, 6), held=held, cursor=start, to=middle)
    if RNG.random() < 0.3:
        keys, id_ = RNG.choice(WALK_KEYS)
        step(f"drag {sorted(held)}, and the key of {id_}", held=held | set(keys))
        step(f"drag {sorted(held)}", RNG.randint(1, 4), held=held, cursor=middle, to=end)
    if RNG.random() < 0.8:                      # otherwise the next action finds the button down
        release()


def _some_slider():
    """Those of another force are not there."""
    key = RNG.choice(list(SETTINGS.params))
    spec = SETTINGS.params[key]
    value = RNG.choice(["min", "max", "default", spec.from_unit(RNG.random())])
    if key == "uniform_gravity_angle" and not isinstance(value, str):
        value = "max"
    slide(f"{key} to {value}", RNG.randint(1, 3), **{key: value})


def _some_widget():
    id_ = RNG.choice([id_ for id_, command in COMMANDS.items() if command.enabled(SESSION)
                      and id_ not in ("quit", *NO_WIDGET, *SOLVERS)])
    press(f"press {id_}", id_, frames=RNG.randint(1, 3))


def _some_key():
    keys, id_ = RNG.choice(WALK_TAPS)
    tap(f"key of {id_}", *keys)


def _some_wheel():
    step("wheel", RNG.randint(1, 3), held=RNG.choice([(), (), {CTRL}, {SHIFT}]), cursor=_anywhere(),
         wheel=RNG.choice([-30, -5, -1, 1, 5, 30]))


def _some_history():
    for _ in range(RNG.randint(1, 4)):
        id_ = RNG.choice(["undo", "undo", "redo"])
        if not SESSION.pending.waits and COMMANDS[id_].enabled(SESSION):     # what waits may take away what there is to redo
            press(id_, id_, frames=RNG.randint(1, 2))
        else:
            tap(f"key of {id_}", 'u' if id_ == "undo" else 'y', *[CTRL] * (id_ == "redo"))


def _some_resolution():
    """Another mesh and picture at once, now and then with a button down."""
    ids = [f"render.x{RNG.choice(RENDER_MULTIPLIERS)}"]
    if PM and ENG.shows_field:                      # springs have no mesh to choose
        ids.append(f"physics.x{RNG.choice(ENG.base_grid.multipliers())}")
    held = RNG.choice([(), (), {LMB}, {RMB}])
    if held:
        step(f"hold {held}", held=held, cursor=_anywhere())
        _while_painting(*ids)
        step(f"{ids} while {held} is held", SWITCHING, held=held, to=_anywhere())
    else:
        press(f"press {ids}", *ids, frames=SWITCHING)


def _some_image():
    offered = SESSION.pictures.offered()
    if offered:
        _, name = RNG.choice(offered)
        press(f"choose {name}", f"image.{name}", frames=2)
        paint(f"place {name}", 1)


def _escape():
    tap("escape", ESCAPE)
    reopen()                                    # it may have been the second one


# How often each of them, relative to the others
WALK = {_some_stroke: 30, _some_slider: 20, _some_widget: 20, _some_key: 10, _some_wheel: 8, _some_history: 6,
        _some_resolution: 4, _escape: 2, _some_image: 1}


def random_walk():
    """Anything after anything. A failure names the action by its number: the same --seed brings it back."""
    known = len(FAILURES)
    WIN.draw_every = 3                              # a sixth of the time goes into it
    for number in range(ARGS.walk):
        action, = RNG.choices(list(WALK), list(WALK.values()))
        action()
        reopen()                                    # a drag may have ended on "Quit"
        if ENG.num_active > WALK_MOST:
            tap("clear", 'c')
        if number % 100 == 99:
            look(f"walk {number}", lit=False)
        if len(FAILURES) > known:
            FAILURES.append(f"... in action {number} of the walk with seed {ARGS.seed}")
            break
    release()
    _close_what_is_open()
    if not APP.controls.ui_open:
        tap("show panels (M)", 'm')


# ====================================================================== all of it

EVERYTHING = (commands_by_key, commands_by_widget, sliders_at_their_ends, other_widgets, place_pictures, brush_and_zoom,
              wheel_and_views, the_wheel_with_a_key, time_and_strokes, tools_in_hand, files, gallery, cards, edits,
              a_scene_of_ones_own, resolutions, worst_case, full_and_empty, every_tool_everywhere, every_scene_at_every_count,
              interface_sizes, random_walk, without_a_hook, solvers, leave)
TABLES = commands_by_key, commands_by_widget, sliders_at_their_ends, other_widgets
GRID = every_tool_everywhere, every_scene_at_every_count, interface_sizes
LONG = commands_by_widget, sliders_at_their_ends, tools_in_hand, resolutions, *GRID
PARTS = {"tables": TABLES, "scenes": [part for part in EVERYTHING if part not in (*TABLES, *GRID, random_walk)], "grid": GRID,
         "walk": [random_walk], "tour": (tour, leave)}
step("the first frames", 3)
for part in [part for name in ARGS.only for part in PARTS[name]] if ARGS.only else EVERYTHING:
    started = time.perf_counter()
    WIN.draw_every = 2 if part in LONG else 1       # a fifth of their time; what they look at is drawn
    part()
    if part not in (tour, random_walk, leave):
        way_back(part.__name__)
    STATS["seconds_of"][part.__name__] = round(time.perf_counter() - started, 1)
finish()
