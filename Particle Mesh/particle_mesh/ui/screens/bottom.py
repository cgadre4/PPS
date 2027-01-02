"""
The cards at the lower edge: how the simulation is doing, what the tool can be told, and what the colours mean. Two of them
open another card over them: all numbers, and the settings of the tool for which the bar has no room.
"""
import math
from collections.abc import Callable, Hashable, Mapping, Sequence

import numpy as np

from particle_mesh.number_text import format_number
from particle_mesh.render.legend import Legend
from particle_mesh.ui import readouts
from particle_mesh.ui.adapters import HIDDEN
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Tip
from particle_mesh.ui.kit.layout import Column, Rect, Row
from particle_mesh.ui.kit.model import SimpleAction
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.widgets.base import Widget
from particle_mesh.ui.kit.widgets.buttons import Area, Button, Toggle
from particle_mesh.ui.kit.widgets.choices import IconSegments, Segmented
from particle_mesh.ui.kit.widgets.readouts import ColorBar, Divider, Figure, Glyph, Meter, Sparkline
from particle_mesh.ui.kit.widgets.text import Text
from particle_mesh.ui.screens.layout import DOCK, GAP, PAD, STATUS, Places
from particle_mesh.ui.screens.parts import OpenMenu, Parts, icon_buttons, inline_slider, line
from particle_mesh.ui.tools import CHARGES, Tool

FEWER = 3, 2, 1                 # so many settings of the tool stay in the bar, if it has no room for all: the first that fit
TRACK, SHORT_TRACK = 96, 60     # of a slider in the bar
NAMED = "let_go.on",            # choices whose words say too little without what they are about, by the first of them
OPTIONS = 300                   # width of the card with the others
CHOSEN = 170                    # width of the button with what the tool is used with
DETAILS, DETAIL = STATUS, 25       # width of the card with all numbers, height of a row
NO_COLORS = np.full((2, 3), 58, np.uint8)


# ---------------------------------------------------------------------- the numbers

def status_card(parts: Parts, places: Places, frame_times: Callable[[], Sequence[float]]) -> Panel:
    """How many particles there are, and how fast it runs. frame_times: of the last frames, in milliseconds."""
    session, roomy = parts.session, places.roomy
    engine, reading = session.engine, parts.reading
    left, right = 168, places.status - PAD - (104 if roomy else 60)
    details = SimpleAction("status", "All numbers", "Time, mesh, picture, and what holds the simulation back",
                           command=lambda: parts.flip("details"), active_when=lambda: "details" in parts.opened)

    def filled() -> float:
        return engine.live_count / engine.capacity()

    widgets = [
        Area("status", Rect(5, 5, places.status - 10, DOCK - 10), details),
        Figure("count", Rect(PAD, 10, left, 22), reading("count"), reading("room")),
        Meter("filled", Rect(PAD, 40, left, 4), filled),
        Divider("status.line", Rect(PAD + left + 12, 14, 1, DOCK - 28)),
        Text("fps", Rect(right, 9, 60, 22), lambda: f"{session.fps:.0f} FPS" if session.fps else "", "strong"),
        Text("ms", Rect(right + 54, 10, 50, 21) if roomy else Rect(right, 31, 60, 18),
             lambda: f"{1000.0 / session.fps:.1f} ms" if session.fps else "", "caption", T.TEXT_2, "r" if roomy else "l")]
    if roomy:
        widgets.append(Sparkline("frames", Rect(right, 32, 104, 17), frame_times, 0.0, 1.0))
    return Panel("status", places.bottom_left(places.status), widgets, color=parts.color)


def details_card(parts: Parts, places: Places, status: Panel, options: Panel, rail: Panel) -> Panel:
    """Every readout. Those that have nothing to say are left out. It opens over the other two cards, beside the rail."""
    def rows() -> tuple[str, ...]:
        return tuple(readout.key for readout in readouts.READOUTS if readout.detail and parts.readings.text(readout.key))

    def build(panel: Panel) -> list[Widget]:
        column, widgets = Column(Rect(PAD, 12, DETAILS - 2 * PAD, 0)), []
        shown = [readouts.BY_KEY[key] for key in rows()]
        for readout in shown:
            if readout.group == "Now":
                name, text = column.take(DETAIL).split_left(98, 8)
                tip = Tip(readout.label, readout.help)
                widgets += [Text(f"{readout.key}.name", name, readout.label, "label", T.TEXT_2, tip=tip),
                            Text(readout.key, text, parts.reading(readout.key), "body", align="r")]
        limits = [readout for readout in shown if readout.group != "Now"]
        if limits:
            column.skip(6)
            widgets.append(Divider("limits", Rect(0, column.y, DETAILS, 1)))
            column.skip(7)
        for readout in limits:
            color = T.WARN if readout.level(parts.session) == "warning" else T.TEXT_2
            widgets.append(Text(readout.key, column.take(DETAIL), parts.reading(readout.key), "caption", color,
                                tip=Tip(readout.label, readout.help)))
        top = min(status.rect.y, options.rect.y)
        panel.place(places.over(status.rect._replace(y=top), DETAILS, column.y + 10, rail.rect))
        return widgets

    return Panel("details", status.rect, build=build, structure=lambda: (parts.session.engine.solver.key, rows(), options.rect.y),
                 color=parts.color)


# ---------------------------------------------------------------------- the tool

class ToolOptions:
    """What the bar and the card over it show of the tool in use: all settings in the bar if there is room for them, else the
    first few there and the others on the card."""

    def __init__(self, parts: Parts, places: Places, tools: Mapping[str, Tool], legend: Panel, rail: Panel):
        """legend: the card on the right of the bar. rail: the one with the tools."""
        self._parts, self._places, self._tools, self._legend, self._rail = parts, places, tools, legend, rail
        self._rest: list[str | tuple[str, ...]] = []        # what is left for the card: parameters, groups of commands
        self.bar = Panel("options", places.bottom_left(STATUS), build=self._build_bar, structure=self._structure,
                         color=parts.color)
        self.card = Panel("more options", self.bar.rect, build=self._build_card, structure=self._structure,
                          color=parts.color)

    @property
    def tool(self) -> Tool:
        return self._tools[self._parts.session.controls.tool]

    @property
    def has_more(self) -> bool:
        return bool(self._rest)

    def _settings(self) -> list[str | tuple[str, ...]]:
        """The parameters, and the groups of commands of which at least one can be run now, in their order. But what decides
        most comes first, the charge, and last what does nothing now: that is what the card is for."""
        def usable(groups):
            return [group for group in groups if any(action.enabled() for action in self._parts.options(group))]
        tool, session = self.tool, self._parts.session
        params = [key for key in tool.params if not (key in HIDDEN and HIDDEN[key](session))]
        idle = [key for key in params if not self._parts.value(key).enabled()]
        groups = sorted(usable(tool.choices), key=lambda group: group != CHARGES)
        leads = [group for group in groups if group == CHARGES or group in tool.choices[:tool.leads]]
        return [*leads, *(key for key in params if key not in idle), *(group for group in groups if group not in leads), *idle]

    def _structure(self) -> Hashable:
        parts, tool = self._parts, self.tool
        note = tool.note(parts.session)
        return (tool.key, bool(note), tuple(self._settings()), tuple(parts.value(key).label for key in tool.params),
                self._legend.rect.w)

    def _build_bar(self, panel: Panel) -> list[Widget]:
        tool, places, right = self.tool, self._places, self._legend.rect.w
        everything = self._settings()
        counts = [len(everything), *(count for count in FEWER if count < len(everything))]
        if not places.fair:
            counts = [count for count in counts if count <= 2]
        for room, most in ((lambda width: places.bottom_middle(width, right), 2), (places.second_row, len(counts))):
            for shown, rest in ((everything[:count], everything[count:]) for count in counts[:most]):
                for track in (TRACK, SHORT_TRACK):
                    widgets, width = self._bar_of(shown, rest, track)
                    if place := room(width):
                        self._rest = rest
                        panel.place(place)
                        return widgets
        raise ValueError(f"the window is too narrow for the settings of {tool.key!r}")

    def _bar_of(self, shown: Sequence[str | tuple[str, ...]], rest: Sequence, track: float) -> tuple[list[Widget], float]:
        """(the widgets of a bar, its width)"""
        parts, tool = self._parts, self.tool
        note = tool.note(parts.session)
        row = Row(Rect(PAD, 0, 0, DOCK - 16 * bool(note)), 8)
        widgets: list[Widget] = [Glyph("options.icon", row.take(22, 22), tool.icon, T.ACCENT),
                                 Text("options.name", row.take(parts.width(tool.label, "strong") + 2), tool.label,
                                      "strong")]
        if tool.menu:
            widgets.append(line(row, "options.menu.line", 28, 4))
            action = OpenMenu(parts, "options.menu", lambda: tool.title(parts.session), tool.help, tool.menu, None)
            widgets.append(Button("options.menu", row.take(CHOSEN, T.CTRL_H), action, trailing="chevron"))
        for item in shown:
            widgets.append(line(row, f"options.line{len(widgets)}", 28, 4))
            if isinstance(item, str):
                widgets.append(inline_slider(parts, row, item, track))
            else:
                if item[0] in NAMED:
                    about = _about(parts, item)
                    widgets.append(Text(f"{item[0]}.about", row.take(parts.width(about, "label") + 2), about, "label", T.TEXT_2))
                widgets += _choice(parts, item, row)
        if not shown:
            widgets.append(line(row, "options.line", 28, 4))
            widgets.append(Text("options.help", row.take(parts.width(tool.help, "label") + 2), tool.help, "label", T.TEXT_2))
        if rest:
            widgets.append(line(row, "options.more.line", 28, 0))
            more = SimpleAction("options.more", "More settings", "Everything else that this tool can be told", "more",
                                command=lambda: parts.flip("options"), active_when=lambda: "options" in parts.opened)
            row.skip(-6)
            widgets += icon_buttons(row, more)
            row.skip(-8)
        width = row.x + PAD - 8
        if note:
            place = Rect(PAD, DOCK - 22, width - 2 * PAD, 16)
            widgets.append(Text("options.note", place, lambda: tool.note(parts.session), "caption", T.TEXT_3, "c"))
        return widgets, width

    def _build_card(self, panel: Panel) -> list[Widget]:
        parts, widgets = self._parts, []
        column = Column(Rect(PAD, 12, OPTIONS - 2 * PAD, 0), 2)
        for item in self._rest:
            if isinstance(item, str):
                widgets.append(parts.slider(item, column.take(T.ROW)))
            elif len(item) == 1:
                widgets.append(_single(item[0], column.take(34), parts.action(item[0])))
            else:
                name, choice = column.take(T.CTRL_H + 4).split_left(92)
                widgets += [Text(f"{item[0]}.name", name, _about(parts, item), "label", T.TEXT_2),
                            _segments(item, choice.inset(0, 2), parts.options(item))]
        bar, height = self.bar.rect, column.y + 10
        # The card with all numbers may be open, too, where there is room for both
        beside = self._rail.rect.right + GAP + (DETAILS + GAP) * (not self._parts.one_at_a_time)
        panel.place(Rect(max(bar.right - OPTIONS, beside), bar.y - GAP - height, OPTIONS, height))
        return widgets


def _about(parts, ids):
    """What a choice is about: the part that the names of its commands share."""
    return parts.action(ids[0]).label.split(":")[0]


def _single(key, place, action):
    return Toggle(key, place, action) if action.is_choice else Button(key, place, action)


def _segments(ids, place, options):
    """With icons if all of them have one."""
    return (IconSegments if all(option.icon for option in options) else Segmented)(f"{ids[0]}.kind", place, options)


def _choice(parts: Parts, ids: Sequence[str], row: Row) -> list[Widget]:
    """A switch or a button, or commands of which one is active, for the bar."""
    options = parts.options(ids)
    if len(ids) == 1:
        width = parts.width(options[0].label, "body") + 50
        return [_single(ids[0], row.take(width, T.CTRL_H), options[0])]
    widest = max(34 if option.icon else parts.width(option.label, "strong") + 14 for option in options)
    return [_segments(ids, row.take(len(options) * widest + 4, T.CTRL_H), options)]


# ---------------------------------------------------------------------- the colours

class ShownLegend:
    """What the colours of the picture stand for, as it is shown now. Whoever has the renderer keeps it up to date."""

    def __init__(self):
        self.legend: Legend | None = None
        self.colors: np.ndarray | None = None

    @property
    def there(self) -> bool:
        return self.legend is not None and self.colors is not None


def _color_bar(shown: ShownLegend, place: Rect, roomy: bool) -> ColorBar:
    """roomy: there is room for the unit, and for more numbers than those at the ends. Grey and without numbers if there is
    nothing that could have a colour, as before the first frame and in an empty world."""
    return ColorBar("legend", place, lambda: shown.colors if shown.there else NO_COLORS,
                    lambda: shown.legend.quantity if shown.there else "Colours",
                    lambda: legend_ticks(shown.legend, roomy) if shown.there else [],
                    lambda: shown.legend.unit if roomy and shown.there else "")


def legend_card(parts: Parts, places: Places, shown: ShownLegend) -> Panel:
    """The colours, and how large the world is shown."""
    def build(panel: Panel) -> list[Widget]:
        row = Row(Rect(PAD, 0, 0, DOCK), 2)
        widgets = [_color_bar(shown, row.take(places.ramp, 44, gap=8), places.roomy), line(row, "legend.line", 32),
                   *icon_buttons(row, parts.action("zoom_out")),
                    Text("zoom", row.take(50), lambda: readouts.zoom(parts.session), "strong", align="c",
                         tip=Tip("Zoom", "100%: a pixel of the screen for every unit of the world")),
                    *icon_buttons(row, parts.action("zoom_in"), parts.action("fit"))]
        panel.place(places.bottom_right(row.x + 6))
        return widgets

    return Panel("legend", places.bottom_right(200), build=build, color=parts.color)


def bare_legend_card(parts: Parts, places: Places, shown: ShownLegend) -> Panel:
    """Only the colours, for when the panels are hidden."""
    return Panel("bare legend", places.bottom_right(places.ramp + 2 * PAD, over_all=True),
                 [_color_bar(shown, Rect(PAD, 8, places.ramp, 44), places.roomy)], color=T.SURFACE_SOLID)


def legend_ticks(legend: Legend, all_of_them: bool = True) -> list[tuple[float, str]]:
    """What is written under the colours: numbers at both ends and halfway along them, or the names of directions. Not
    all_of_them: those that a short legend has room for. The hues of the blobs are in no order."""
    if legend.scale == "bodies":
        return [(0.5, "one for each")]
    if legend.scale == "directions":
        names = [(0.0, "right"), (0.25, "up"), (0.5, "left"), (0.75, "down"), (1.0, "right")]
        return names if all_of_them else names[::2]
    low, high = legend.low, legend.high
    if not all_of_them:
        return [(0.0, format_number(low)), (1.0, format_number(high))]
    middle = math.sqrt(low * high) if legend.scale == "log" and low > 0.0 else (low + high) / 2.0
    return [(at, format_number(value)) for at, value in ((0.0, low), (0.5, middle), (1.0, high))]
