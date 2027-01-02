"""The settings, at the right edge: what acts on the particles, how they look, and how finely both are computed."""
from collections.abc import Callable, Hashable, Iterable

from particle_mesh.geometry import PHYSICS_MULTIPLIERS, RENDER_MULTIPLIERS
from particle_mesh.number_text import format_number
from particle_mesh.physics import registry
from particle_mesh.physics.scene_table import COUNTS
from particle_mesh.render import color_modes
from particle_mesh.render.palettes import PALETTES
from particle_mesh.ui import readouts
from particle_mesh.ui.edits import SECTIONS
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.layout import Column, Rect
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.widgets.base import Widget
from particle_mesh.ui.kit.widgets.buttons import SectionHeader, Sign, Toggle
from particle_mesh.ui.kit.widgets.choices import IconTiles, Segmented, Swatches
from particle_mesh.ui.kit.widgets.readouts import Divider
from particle_mesh.ui.kit.widgets.sliders import Dial
from particle_mesh.ui.kit.widgets.text import Text
from particle_mesh.ui.screens.layout import INSPECTOR, PAD, Places
from particle_mesh.ui.screens.parts import Parts
from particle_mesh.ui.session import Session

HEAD, SWITCH, DIAL, SIGN = 31, 34, 52, 24        # heights
COLORS = [f"color.{key}" for key in (color_modes.AUTO, *color_modes.MODES)]
COLOR_COLUMNS = 4
FOLDED_FIRST = "boundary", "resolution", "field", "gas"      # in a window that has no room for all of them


def fold_what_does_not_fit(panel: Panel) -> None:
    """At the start nothing is out of sight, if folding some sections is enough for that."""
    for section in FOLDED_FIRST:
        if panel.extent > panel.rect.h and panel.get(section):
            panel.toggle(section)


def inspector(parts: Parts, places: Places) -> Panel:
    session = parts.session

    def structure() -> Hashable:
        """Which widgets there are depends on this."""
        engine = session.engine
        notes = tuple(key for keys in readouts.NOTES.values() for key in keys if parts.readings.text(key))
        return engine.solver.key, engine.potential_type, engine.pressure_model, engine.walls, notes, frozenset(parts.folded)

    return Panel("inspector", places.inspector, build=lambda panel: _Sections(parts, panel).all(), structure=structure,
                 fit=True, color=parts.color, folded=parts.folded)


class _Reset:
    """An Action: the settings of a section as config.json says. Its help names them."""
    icon, shortcut = "restart", ""

    def __init__(self, session: Session, section: str, title: str):
        self.id, self.label = f"{section}.reset", "Back to the usual settings"
        self._session, self._section, self._title = session, section, title

    @property
    def help(self) -> str:
        return self._session.edits.usual_texts(self._section)

    def run(self) -> None:
        self._session.reset_section(self._section, self._title)

    def enabled(self) -> bool:
        return True

    def active(self) -> bool:
        return self._session.edits.differs(self._section)


class _Sections:
    """Places the widgets of the sections from the top down."""

    def __init__(self, parts: Parts, panel: Panel):
        self.parts, self.session, self.panel = parts, parts.session, panel
        self.place = Column(Rect(PAD, 6, INSPECTOR - 2 * PAD, 0))
        self.widgets: list[Widget] = []

    def all(self) -> list[Widget]:
        self._force()
        if self.session.engine.has_gas:
            self._gas()
        self._field()
        self._boundary()
        self._look()
        self._resolution()
        return self.widgets

    # ---- the shapes

    def _header(self, key: str, title: str, summary: Callable[[], str]) -> bool:
        """summary: what is in it, for when it is folded. Returns whether it is open."""
        if self.widgets:
            self.place.skip(5)
            self.widgets.append(Divider(f"{key}.line", Rect(0, self.place.y, INSPECTOR, 1)))
            self.place.skip(5)
        is_open, place = self.panel.is_open(key), self.place.take(HEAD)
        resets = key in SECTIONS
        self.widgets.append(SectionHeader(key, place, title, "" if is_open else summary, SIGN * resets))
        if resets:
            left = place.x + self.parts.width(title, "strong") + 6
            self.widgets.append(Sign(f"{key}.reset", Rect(left, place.centre[1] - SIGN / 2, SIGN, SIGN),
                                     _Reset(self.session, key, title), icon_size=15))
        return is_open

    def _sliders(self, keys: Iterable[str]) -> None:
        for key in keys:
            self.widgets.append(self.parts.slider(key, self.place.take(T.ROW, gap=2)))

    def _notes(self, section: str) -> None:
        """What holds the settings of this section back, if anything does."""
        for key in readouts.NOTES[section]:
            if self.parts.readings.text(key):
                self.place.skip(4)
                self.widgets.append(Text(f"{section}.{key}", self.place.take(20), self.parts.reading(key), "caption", T.WARN))

    def _switch(self, command: str) -> None:
        self.widgets.append(Toggle(command, self.place.take(SWITCH), self.parts.action(command)))

    def _chosen(self, ids: Iterable[str]) -> Callable[[], str]:
        """What the active one of these commands is called."""
        options = self.parts.options(ids)
        return lambda: next((option.label for option in options if option.active()), "")

    # ---- the sections

    def _force(self) -> None:
        kinds = [f"potential.{key}" for key in registry.POTENTIALS]
        if self._header("force", "Force", self._chosen(kinds)):
            self.widgets.append(IconTiles("force.kind", self.place.take(64, gap=9), self.parts.options(kinds)))
            if self.session.engine.potential.near:
                lattices = self.parts.options(f"lattice.{key}" for key in registry.LATTICES)
                self.widgets.append(Segmented("force.lattice", self.place.take(T.CTRL_H, gap=8), lattices))
            self._sliders(self.session.engine.potential.all_params)
            self._notes("force")

    def _gas(self) -> None:
        kinds = [f"gas.{key}" for key in registry.GAS_MODELS]
        if self._header("gas", "Gas pressure", self._chosen(kinds)):
            self.widgets.append(Segmented("gas.kind", self.place.take(T.CTRL_H, gap=8), self.parts.options(kinds)))
            self._sliders(("sound_speed",))
            if registry.GAS_MODELS[self.session.engine.pressure_model].uses_gamma:
                self._sliders(("polytropic_gamma",))
            self._notes("gas")

    def _field(self) -> None:
        strength = self.parts.value("uniform_gravity_mag")
        if self._header("field", "Uniform field", lambda: strength.text(strength.get()) if strength.get() else "Off"):
            dial, rest = self.place.take(DIAL, gap=4).split_left(DIAL, 18)
            self.widgets += [Dial("uniform_gravity_angle", dial, self.parts.value("uniform_gravity_angle")),
                             self.parts.slider("uniform_gravity_mag", rest.split_top(T.ROW)[0])]

    def _boundary(self) -> None:
        engine, size = self.session.engine, self.parts.value("box_size")
        if self._header("boundary", "Boundary", lambda: f"Reflecting, {size.text(size.get())}" if engine.walls else "Open"):
            self._switch("walls")
            if engine.walls:
                self._sliders(("box_size", "wall_bounce"))
                self._notes("boundary")

    def _look(self) -> None:
        palettes = [f"palette.{palette.name.lower()}" for palette in PALETTES]
        if self._header("look", "Appearance", self._chosen(palettes)):
            rows = -(-len(COLORS) // COLOR_COLUMNS)
            self.widgets += [
                Text("look.colors", self.place.take(20, gap=2), "Colour by", "label", T.TEXT_2),
                Segmented("look.color", self.place.take(rows * 28 + 4, gap=13), self.parts.options(COLORS),
                          columns=COLOR_COLUMNS),
                Swatches("look.palette", self.place.take(28, gap=11), self.parts.options(palettes),
                         self.session.sight.samples, columns=len(PALETTES))]
            self._sliders(("exposure",))
            # Side by side: for a row of its own there is no room in a window of 1600 x 900
            left, right = self.place.take(T.ROW, gap=2).split_left((INSPECTOR - 2 * PAD - PAD) / 2, PAD)
            self.widgets += [self.parts.slider("contrast", left), self.parts.slider("dot_size", right)]
            self._switch("auto_exposure")
            if self.session.engine.shows_field:
                self._switch("arrows")

    def _resolution(self) -> None:
        engine = self.session.engine
        kinds = [("physics", "Physics mesh", "mesh", PHYSICS_MULTIPLIERS)] * engine.shows_field
        kinds.append(("render", "Picture", "picture", RENDER_MULTIPLIERS))
        solvers = [f"solver.{key}" for key in COUNTS]
        solver = self._chosen(solvers)
        cells = self._chosen(f"{kinds[0][0]}.x{m}" for m in kinds[0][3])
        if self._header("resolution", "Solver and resolution", lambda: f"{solver()}, {cells()}"):
            name, most = self.place.take(20, gap=4).split_left(90)
            self.widgets += [
                Text("solver.name", name, "Forces", "label", T.TEXT_2),
                Text("solver.most", most, self._unless_it_changes("solver", lambda: (
                    f"up to {format_number(engine.capacity())} particles")), "caption", T.TEXT_3, "r"),
                Segmented("solver.kind", self.place.take(T.CTRL_H, gap=10), self.parts.options(solvers))]
            if engine.potential.near:
                self.widgets.append(Text("solver.same", self.place.take(20, gap=6), "Springs are the same with both", "caption",
                                         T.TEXT_3))
            for kind, title, readout, multipliers in kinds:
                name, size = self.place.take(20, gap=4).split_left(90)
                self.widgets += [
                    Text(f"{kind}.name", name, title, "label", T.TEXT_2),
                    Text(f"{kind}.size", size, self._unless_it_changes(kind, self.parts.reading(readout)), "caption",
                         T.TEXT_3, "r"),
                    Segmented(f"{kind}.cells", self.place.take(T.CTRL_H, gap=10),
                              self.parts.options(f"{kind}.x{m}" for m in multipliers))]

    def _unless_it_changes(self, kind: str, text: Callable[[], str]) -> Callable[[], str]:
        """What there is, or that another one is on its way: that can take a while."""
        controls = self.session.controls
        return lambda: text() if getattr(controls.resolution, kind) is None else "Preparing..."
