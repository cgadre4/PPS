"""
Everything the user can ask for that is not a number on a slider, as one table. A key (ui.keymap) and a widget of the
card (ui.screens) both just run a command, so they always do the same. A new command is a new row, plus its key and its
place on a card or in a menu. Choices between the rows of another table (tools, scenes, potentials) make their own rows.
"""
import math
import random
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from types import MappingProxyType

from particle_mesh.geometry import PHYSICS_MULTIPLIERS, RENDER_MULTIPLIERS
from particle_mesh.number_text import format_number
from particle_mesh.physics import registry
from particle_mesh.physics.emitters import SHAPES
from particle_mesh.physics.scene_table import SCENES, refusal
from particle_mesh.physics.solver import LABELS
from particle_mesh.physics.solver_switch import no_room
from particle_mesh.render import color_modes
from particle_mesh.render.camera import EASE_SECONDS
from particle_mesh.render.palettes import PALETTES
from particle_mesh.settings import UI_SCALES
from particle_mesh.ui import brush, tools
from particle_mesh.ui.scale import fitting_scale
from particle_mesh.ui.session import Session

# Zoom factor of the zoom_in and zoom_out commands
ZOOM_STEP = 1.5

MESH_ONLY = "Only with the mesh solver"
CHARGES_ONLY = "Only with charges (Coulomb)"
# What a choice among a few words sets: the attribute of ui.state.Controls, what it is about, its group in the help, and by value
# its name and its help
_WORDS = (
    ("paint", "Held brush", "Brush", {"spray": ("Spray", "A held brush adds more and more"),
                                      "stamp": ("Stamp", "A click adds one stamp, however long it is held")}),
    ("throw", "Throw", "Brush", {"once": ("Once", "One stamp flies off when you let go"),
                                 "stream": ("Stream", "A nozzle pours for as long as you hold it, to where you drag")}),
    ("whirl", "Swirl", "Tools", {"left": ("Left", "Everything turns against the clock"),
                                 "right": ("Right", "Everything turns with the clock")}),
    ("grab", "Grab", "Tools", {"hold": ("Hold", "What is in the circle stops and moves with your hand"),
                               "drag": ("Sweep", "What is under the brush moves with your hand, and keeps that speed"),
                               "calm": ("Calm", "What is under the brush comes to rest")}),
    ("let_go", "After release", "Tools", {"on": ("Goes on", "What you held goes on with the speed that it had before"),
                                          "rest": ("At rest", "What you held goes on from rest"),
                                          "fly": ("Thrown", "What you held flies on with the speed of your hand")}),
)
# When such a choice means something, and what is said otherwise. It always does for those that are not here
_WORD_NEEDS = {
    "throw.stream": (lambda session: not session.engine.potential.lattice,
                     lambda session: "Springs are thrown one blob at a time" if session.engine.potential.near else
                     "These atoms keep their distance and cannot be poured"),
    **dict.fromkeys(("let_go.on", "let_go.rest", "let_go.fly"),
                    (lambda session: session.controls.grab == "hold", "Only for a hand that holds"))}


# What each solver is for, by its key
_SOLVERS = {"pm": "For many particles, from about a hundred thousand: they pull on each other through a fine mesh. Gas needs it",
            "nbody": "For a few thousand particles: each pair by itself, as exactly as can be. Of a larger scene only "
                     "some come along"}


# Those that are not what is set, but what comes of it
_IN_USE = {"throw": lambda session: "stream" if brush.pours(session) else "once"}


def always(session: Session) -> bool:
    return True


@dataclass(frozen=True)
class Command:
    id: str
    label: str
    group: str
    help: str
    run: Callable[[Session], None]
    enabled: Callable[[Session], bool] = always
    active: Callable[[Session], bool] | None = None     # for switches and choices: whether it is on
    refusal: str | Callable[[Session], str] = "Not possible now"        # what the user is told if it is not enabled
    short: str = ""                                     # its name among others of its kind. "": the label
    says_it_all: bool = False                           # the refusal: what the command would do is of no interest then

    def why_not(self, session: Session) -> str:
        """What the user is told while it is not enabled."""
        return self.refusal if isinstance(self.refusal, str) else self.refusal(session)


def run(session: Session, command_id: str) -> None:
    """Run a command, or say why it cannot be run now."""
    command = COMMANDS[command_id]
    if command.enabled(session):
        command.run(session)
    else:
        reason = command.why_not(session)
        session.notices.say(f"{command.label}: {reason[0].lower()}{reason[1:]}", "warning")


# ---------------------------------------------------------------------- what the rows do

def _has_field(session):
    return session.engine.shows_field


def _no_field(session):
    """Why there is no potential to look at, and no gas."""
    return "Not with springs" if session.engine.potential.near else MESH_ONLY


def _flip(owner, attribute):
    """(run, active) of a switch that is a bool in session.<owner>.<attribute>."""
    def flip(session):
        target = getattr(session, owner)
        setattr(target, attribute, not getattr(target, attribute))
    return {"run": flip, "active": lambda session: getattr(getattr(session, owner), attribute)}


def _say_without_panels(session, text):
    """What the cards show anyway, if they are there."""
    if not session.controls.ui_open:
        session.notices.say(text, seconds=2.2)


def _play_pause(session):
    session.playback.toggle()
    before, now = ("Running", "Paused") if session.playback.paused else ("Paused", "Running")
    session.notices.withdraw(before)
    _say_without_panels(session, now)


def _single_step(session):
    session.playback.single_step()
    _say_without_panels(session, "One step")


def _change_palette(step):
    def change(session):
        name = session.palettes.names[session.palettes.cycle(session.view.palette, step)]
        session.edits.change("palette", name)
        session.notices.say(f"Colours: {name}")
    return change


def _fixed_colors(session):
    """What the colours of the picture stand for, if they are the same with every palette. "": they are not."""
    engine, view = session.engine, session.view
    if view.show_potential:
        return color_modes.SIGNS if engine.potential.signed else ""
    return session.sight.mode.fixed


# For the commands that choose a palette
_PALETTE = {"enabled": lambda session: not _fixed_colors(session),
            "refusal": lambda session: f"These colours are fixed: {_fixed_colors(session)}"}


# For the commands that write a picture
_PNG = {"enabled": lambda session: session.store.pictures_folder is not None, "refusal": "There is no folder for pictures"}


def _color_mode_of(session, key):
    """Whether the colours can stand for that now."""
    engine = session.engine
    return key == color_modes.AUTO or color_modes.in_use(key, engine.potential, engine.shows_field).key == key


def _next_color_mode(session):
    keys = [key for key in (color_modes.AUTO, *color_modes.MODES) if _color_mode_of(session, key)]
    now = session.view.color_by if session.view.color_by in keys else color_modes.AUTO
    session.sight.color_by(keys[(keys.index(now) + 1) % len(keys)])


def _show_density(session):
    session.view.show_potential = False


def _reset_view(session):
    session.sight.reset()
    session.notices.say("View reset")


def _walls(session):
    """That there are some is said and shown in any case: they can be far outside of the picture."""
    engine, notices = session.engine, session.notices
    notices.withdraw(_walls_text(session))
    session.edits.change("walls", not engine.walls)
    if engine.walls:
        session.sight.show_box()
        notices.say(_walls_text(session))
    else:
        _say_without_panels(session, "No walls")


def _walls_text(session):
    side = session.engine.box.goal(session.engine)
    where = " around the whole world" if side >= max(session.engine.particles.size) else f", {format_number(side)} units wide"
    return f"Reflecting walls{where}. W removes them"


def _no_history(usual):
    return lambda session: usual if session.settings.undo_memory_mb else "It is turned off in the configuration file"


def _next_size(session, step):
    """The next multiple of 10 % that makes the panels larger (step 1) or smaller (-1) than they are in this window, which may
    have no room for what is set. None: there is none."""
    now, size = session.controls.ui_scale, (session.camera.width, session.camera.height)
    shown, first = fitting_scale(*size, now), math.floor(step * now * 10 + 1e-6) + 1
    for tenths in range(first, first + math.ceil((UI_SCALES[1] - UI_SCALES[0]) * 10) + 1):
        wanted = min(max(tenths * step / 10, UI_SCALES[0]), UI_SCALES[1])
        if fitting_scale(*size, wanted) != shown:
            return wanted
    return None


def _scale_ui(step):
    """1, -1: the next size, larger or smaller. 0: as configured. The app makes the panels anew."""
    def scale(session):
        controls, usual = session.controls, session.settings.ui_scale
        wanted = _next_size(session, step) if step else usual
        if wanted is None:
            session.notices.say(f"This window has no room for more than {controls.ui_scale:.0%}" if step > 0 else
                                "This window is too small for another size", "warning")
            return
        controls.ui_scale = wanted
        session.notices.say(f"Interface size: {wanted:.0%}", seconds=3.0)
    return scale


def _file(work):
    """work(store, session): with the file of a scene. It closes the gallery, which would hide what is said about it."""
    def run(session):
        session.controls.page = ""
        work(session.store, session)
    return run


def _ask_for(kind, multiplier):
    """Changing the resolution can block, so the app does it after a frame has said so (ui.state.ResolutionRequest)."""
    return lambda session: setattr(session.controls.resolution, kind, multiplier)


def _open(page):
    """Opens a page of ui.app_ui.PAGES, or closes it."""
    return {"run": lambda session: setattr(session.controls, "page", "" if session.controls.page == page else page),
            "active": lambda session: session.controls.page == page}


def _surprise(session):
    """Another scene, and its particles in other places than the last time."""
    present, solver = session.engine.scene.key, session.engine.solver
    others = [key for key, scene in SCENES.items() if key != present and not refusal(solver, scene)]
    session.load_scene(random.choice(others), seed=random.randrange(2 ** 31))


def _again(session):
    scene = session.engine.scene
    session.load_scene(scene.key, seed=scene.seed)


def _another_count(session):
    """Whether the present scene would have another number of particles now."""
    scene = session.engine.scene
    possible = not scene.own and not refusal(session.engine.solver, SCENES[scene.key])
    return possible and session.scene_count(scene.key) != scene.count


def _use_tool(tool):
    def choose(session):
        session.controls.tool = tool.key
        tool.chosen(session)
        _say_without_panels(session, tool.label)
    return choose


def _choices():
    """A row for every row of the tables of tools, scenes, palettes, potentials, gas models, charges and cell sizes."""
    for key, tool in tools.TOOLS.items():
        yield Command(f"tool.{key}", f"Tool: {tool.label.lower()}", "Tools", tool.help, run=_use_tool(tool),
                      active=lambda s, key=key: s.controls.tool == key, enabled=tool.enabled, refusal=tool.refusal,
                      short=tool.label)
    for key, scene in SCENES.items():
        yield Command(f"scene.{key}", scene.label, "Scene", scene.help, run=lambda s, key=key: s.load_scene(key),
                      active=lambda s, key=key: s.engine.scene.key == key and not s.engine.scene.own,
                      enabled=lambda s, scene=scene: not refusal(s.engine.solver, scene), refusal=MESH_ONLY)
    for index, palette in enumerate(PALETTES):
        yield Command(f"palette.{palette.name.lower()}", f"Colours: {palette.name}", "View",
                      "The colours from a few particles to many",
                      run=lambda s, name=palette.name: s.edits.change("palette", name),
                      active=lambda s, i=index: s.view.palette == i, short=palette.name, **_PALETTE)
    for key in (color_modes.AUTO, *color_modes.MODES):
        mode = color_modes.MODES.get(key)
        yield Command(f"color.{key}", f"Show: {mode.label.lower() if mode else 'automatic'}", "View",
                      mode.help if mode else
                      "Charges where there are any, the speed with atoms, springs or exact forces, else the density",
                      run=lambda s, key=key: s.sight.color_by(key),       # which also leads back from the potential
                      active=lambda s, key=key: s.view.color_by == key and not s.view.show_potential,
                      enabled=lambda s, key=key: _color_mode_of(s, key),
                      refusal="Only with springs" if mode and mode.only_near else CHARGES_ONLY,
                      short=mode.label if mode else "Automatic")
    for key, potential in registry.POTENTIALS.items():
        yield Command(f"potential.{key}", f"Force: {potential.label}", "Force", potential.help,
                      run=lambda s, key=key: s.set_potential(key),
                      active=lambda s, key=key: s.force == key, short=potential.label)
    for key, kind in registry.LATTICES.items():
        yield Command(f"lattice.{key}", f"Lattice: {kind.label.lower()}", "Force", kind.help,
                      run=lambda s, key=key: s.edits.change("lattice", key), active=lambda s, key=key: s.engine.lattice == key,
                      enabled=lambda s: s.engine.potential.near, refusal="Only with springs", short=kind.label)
    for key, model in registry.GAS_MODELS.items():
        yield Command(f"gas.{key}", f"Gas: {model.label}", "Gas", model.help,
                      run=lambda s, key=key: s.edits.change("gas", key),
                      active=lambda s, key=key: s.engine.pressure_model == key,
                      enabled=lambda s: s.engine.has_gas, refusal=_no_field, short=model.label)
    for sign, name in zip(registry.CHARGES, ("plus", "minus", "mixed"), strict=True):
        yield Command(f"charge.{name}", f"Charge: {sign}", "Brush", "What the brush paints when particles have charges",
                      run=lambda s, sign=sign: setattr(s.controls, "brush_charge", sign),
                      active=lambda s, sign=sign: s.controls.brush_charge == sign,
                      enabled=lambda s: s.engine.potential.uses_charge, refusal=CHARGES_ONLY,
                      short={"-": "\u2212"}.get(sign, sign.capitalize()))
    for key, shape in SHAPES.items():
        yield Command(f"shape.{key}", f"Shape: {shape.label.lower()}", "Brush", shape.help,
                      run=lambda s, key=key: setattr(s.controls, "shape", key),
                      active=lambda s, key=key: brush.shape(s).key == key,
                      enabled=lambda s, key=key: not brush.has_nozzle(s) and (key == "disk" or not brush.no_shape(s, key)),
                      refusal=lambda s, key=key: brush.no_shape(s, key), short=shape.label)
    for attribute, about, group, words in _WORDS:
        now = _IN_USE.get(attribute, lambda s, a=attribute: getattr(s.controls, a))
        for word, (name, help) in words.items():
            needs, otherwise = _WORD_NEEDS.get(f"{attribute}.{word}", (always, Command.refusal))
            yield Command(f"{attribute}.{word}", f"{about}: {name.lower()}", group, help,
                          run=lambda s, a=attribute, word=word: setattr(s.controls, a, word),
                          active=lambda s, now=now, word=word: now(s) == word, short=name, enabled=needs,
                          refusal=otherwise)
    for key, help in _SOLVERS.items():
        yield Command(f"solver.{key}", f"Solver: {LABELS[key].lower()}", "Resolution", help,
                      run=lambda s, key=key: s.set_solver(key), active=lambda s, key=key: s.engine.solver.key == key,
                      enabled=lambda s, key=key: not no_room(s.engine, key), refusal=lambda s, key=key: no_room(s.engine, key),
                      short=LABELS[key])
    for multiplier in PHYSICS_MULTIPLIERS:
        yield Command(f"physics.x{multiplier}", f"Physics x{multiplier}", "Resolution",
                      "Cells of the physics mesh, compared with the finest one: larger ones are faster",
                      run=_ask_for("physics", multiplier),
                      active=lambda s, m=multiplier: s.engine.physics_multiplier == m,
                      enabled=lambda s, m=multiplier: _has_field(s) and m in s.engine.base_grid.multipliers(),
                      refusal=lambda s: "Not with this mesh" if _has_field(s) else _no_field(s), short=f"x{multiplier}")
    for multiplier in RENDER_MULTIPLIERS:
        yield Command(f"render.x{multiplier}", f"Render x{multiplier}", "Resolution",
                      "Screen pixels per cell of the picture, along each side: larger ones are faster",
                      run=_ask_for("render", multiplier),
                      active=lambda s, m=multiplier: s.renderer.render_multiplier == m, short=f"x{multiplier}")


def build() -> Mapping[str, Command]:
    """The table. For tests that change one of the tables it is made from."""
    rows = [
        Command("play_pause", "Pause", "Time", "Stop the time, or let it go on. You can paint and erase meanwhile",
                _play_pause, active=lambda s: s.playback.paused),
        Command("single_step", "One step", "Time", "Pause, and go on by a single step", _single_step),
        Command("slower", "Slower", "Time", "Smaller time steps", lambda s: s.change_speed(faster=False)),
        Command("faster", "Faster", "Time", "Larger time steps", lambda s: s.change_speed(faster=True)),
        Command("undo", "Undo", "Edit", "Back to before the last edit: painting, erasing, a picture, another force or scene, or "
                "a changed setting", Session.undo, refusal=_no_history("Nothing to undo"),
                enabled=lambda s: s.can_undo, says_it_all=True),
        Command("redo", "Redo", "Edit", "Bring back what was undone", Session.redo, enabled=lambda s: s.can_redo,
                refusal=_no_history("Nothing to redo"), says_it_all=True),
        Command("clear", "Clear", "Edit", "Remove all particles", Session.clear),
        Command("restart", "Restart", "Edit", "The scene again as it began, also one of your own. The settings stay",
                Session.restart),
        Command("start.keep", "Keep as start", "Edit", "From now on T comes back to this moment. What you lay into an empty "
                "world gets a start by itself", lambda s: s.own.keep(),
                enabled=lambda s: s.settings.undo_memory_mb > 0 and s.engine.live_count > 0,
                refusal=_no_history("There are no particles")),
        Command("scene.gallery", "Scenes", "Edit", "Another scene, with the force and the colours that belong to it",
                **_open("gallery")),
        Command("scene.surprise", "Surprise me", "Scene", "Any other scene, with its particles in new places", _surprise),
        Command("scene.again", "Load again", "Scene", "The same scene, with the number of particles that is chosen here",
                _again, enabled=_another_count, refusal=lambda s: "This scene is your own. "
                f"{s.own.refusal() or 'T starts it again'}" if s.engine.scene.own else "The present scene has as many already"),
        Command("save", "Save", "File", "The scene with its force, its settings and the view, to the file that it is from",
                _file(lambda store, s: store.save(s, store.path))),
        Command("save_as", "Save as...", "File", "The same, to another file", _file(lambda store, s: store.save(s))),
        Command("open", "Open...", "File", "A scene that has been saved. An undo brings this one back",
                _file(lambda store, s: store.open(s))),
        Command("picture.scene", "Picture of the scene", "File", "A PNG file of the whole window without the panels, in "
                "Pictures/Particle Mesh", lambda s: s.store.picture(s, panels=False), **_PNG),
        Command("picture.window", "Picture with the panels", "File", "The same with everything that the window shows",
                lambda s: s.store.picture(s, panels=True), **_PNG),
        Command("settings.reset", "Reset all settings", "Edit", "Everything on the sliders, the gas, the colours and the size of "
                "the panels back to the usual settings. The scene and its force stay", Session.reset_settings),
        Command("walls", "Reflecting walls", "Edit", "A box that throws particles back. Without it, what leaves the world is "
                "gone", _walls, active=lambda s: s.engine.walls),
        Command("view_density", "Particles", "View", "Show the particles, in the colours chosen for them", _show_density,
                enabled=_has_field, active=lambda s: not s.view.show_potential, refusal=_no_field),
        Command("view_potential", "Potential", "View", "Show the potential of the field instead of the particles",
                **_flip("view", "show_potential"), enabled=_has_field, refusal=_no_field),
        Command("arrows", "Force arrows", "View", "Show where the particles are being pulled, and how hard",
                **_flip("view", "show_field"), enabled=_has_field, refusal=_no_field),
        Command("auto_exposure", "Automatic exposure", "View",
                "Keep the densest places just below white. Off: keep the exposure as it is",
                lambda s: s.edits.change("auto_exposure", not s.view.auto_exposure), active=lambda s: s.view.auto_exposure),
        Command("color_by_next", "Next colour mode", "View", "What the colours stand for: density, speed, direction, ...",
                _next_color_mode),
        Command("palette_previous", "Previous colours", "View", "Another palette", _change_palette(-1), **_PALETTE),
        Command("palette_next", "Next colours", "View", "Another palette", _change_palette(1), **_PALETTE),
        Command("reset_view", "Reset view", "View", "The view of the start: all of the scene", _reset_view),
        Command("fit", "Fit", "View", "Show all particles, as large as they can be. With walls, all of the box; "
                "pressed again, only the particles", lambda s: s.sight.fit()),
        Command("zoom_in", "Zoom in", "View", "Closer to the middle of the picture",
                lambda s: s.sight.zoom_by(ZOOM_STEP, EASE_SECONDS)),
        Command("zoom_out", "Zoom out", "View", "Further away", lambda s: s.sight.zoom_by(1.0 / ZOOM_STEP, EASE_SECONDS)),
        Command("spawn_mode", "Uniform disks", "Brush", "Paint disks that are as dense at the edge as in the middle",
                **_flip("engine", "uniform_spawn"), refusal="Only for disks of single particles",
                enabled=lambda s: brush.shape(s).key == "disk" and not s.engine.potential.near),
        Command("start_turning", "Start turning", "Picture", "The picture turns about its middle, as fast as its own weight asks "
                "for", **_flip("controls", "start_turning"), enabled=lambda s: s.engine.potential.orbits,
                refusal="Nothing turns under this force"),
        Command("image.browse", "Choose a picture...", "Picture", "Take a picture from any folder",
                lambda s: s.pictures.choose(None)),
        Command("toggle_settings", "Show the settings", "Program", "The card at the right edge. M hides all of them",
                Session.toggle_settings, active=lambda s: s.controls.settings_open),
        Command("toggle_panel", "Show the panels", "Program", "Without them there is only the scene",
                Session.toggle_panels, active=lambda s: s.controls.ui_open),
        Command("help", "Keys and mouse", "Program", "What every key and every button does",
                **_open("help")),
        Command("ui_scale.larger", "Larger buttons and texts", "Program", "In steps of 10 %, as far as the window has room",
                _scale_ui(1), enabled=lambda s: s.controls.ui_scale < UI_SCALES[1], refusal="It is as large as it can be"),
        Command("ui_scale.smaller", "Smaller buttons and texts", "Program", "In steps of 10 %", _scale_ui(-1),
                enabled=lambda s: s.controls.ui_scale > UI_SCALES[0], refusal="It is as small as it can be"),
        Command("ui_scale.reset", "Usual size", "Program", "Buttons and texts in their usual size", _scale_ui(0)),
        Command("cancel", "Cancel or close", "Program", "End a drag, or close what is open; twice in a row: quit",
                Session.cancel),
        Command("quit", "Quit", "Program", "Close the program. If you have changed the scene, it asks once",
                lambda session: session.ask_to_quit()),
        *_choices(),
    ]
    return _table(rows)


def _table(rows: Iterable[Command]):
    table = {row.id: row for row in rows}
    if len(table) != len(rows):
        raise ValueError("two commands have the same id")
    return MappingProxyType(table)


COMMANDS: Mapping[str, Command] = build()
