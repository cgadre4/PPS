"""
A screen made of every widget of the kit, on sample values: for the tests of the kit and of what draws it, and for the
pictures of tools/ui_gallery.py. It is the mock-up from which the screens of the application (ui/screens/) were made.
"""
import numpy as np
from PIL import Image

from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Dirty, Tip
from particle_mesh.ui.kit.layout import Column, Rect, Row
from particle_mesh.ui.kit.model import DIVIDER, SimpleAction, SimpleValue
from particle_mesh.ui.kit.painter import intersect, round_rect_mask
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.kit.widgets.base import Widget
from particle_mesh.ui.kit.widgets.buttons import Button, IconButton, SectionHeader, Toggle, ToolButton
from particle_mesh.ui.kit.widgets.choices import IconTiles, Segmented, Swatches
from particle_mesh.ui.kit.widgets.readouts import ColorBar, Divider, Glyph, Meter, Sparkline
from particle_mesh.ui.kit.widgets.sliders import Dial, InlineSlider, Slider
from particle_mesh.ui.kit.widgets.text import Text

BAR, DOCK, INSPECTOR = 48, 60, 352          # heights of the top and bottom cards, width of the inspector
WIDE = 1700                                 # logical pixels from which the colour legend has room
_KNOTS = {
    "Ember": ("0b0415", "4a0c4b", "a11a3c", "e2622a", "f9b244", "fff6d9"),
    "Nebula": ("0a0620", "33197a", "8a2ba8", "e2558f", "f9a486", "fff1e6"),
    "Dusk": ("070b22", "1d3b7c", "6a4fa8", "d8688f", "f6b36c", "fff3d6"),
    "Ice": ("060a1c", "123a78", "1b77b8", "4fb8dc", "aee6ee", "f8feff"),
    "Aurora": ("05101a", "0a3f4c", "0f7a5c", "4fb84c", "c9dc5c", "fdf8d2"),
    "Silver": ("0a0b0f", "33363e", "666a74", "9b9fa9", "cfd2d8", "fcfcfd"),
}

FORCES = {"gravity": ("Gravity", "gravity", "Everything pulls on everything, like stars."),
          "coulomb": ("Coulomb", "coulomb", "Equal charges push apart, opposite ones attract."),
          "spring": ("Springs", "spring", "The pull grows with the distance."),
          "molecular": ("Molecular", "lj", "Lennard-Jones: a soft pull, and a hard core.")}
TOOLS = {"disk": "Galaxy", "spray": "Spray", "erase": "Erase", "attract": "Attract", "repel": "Repel", "swirl": "Swirl",
         "throw": "Throw"}
SCENES = {"Spiral disk": "disk", "Galaxy collision": "swirl", "Cold collapse": "attract", "Ring": "gravity",
          "Gas cloud": "spray", "Crystal and droplet": "lj"}


def ramps(n: int = 256) -> dict[str, np.ndarray]:
    """Six sample colour maps, dark to bright, (n, 3) uint8 each."""
    out = {}
    for name, knots in _KNOTS.items():
        colors = np.array([[int(k[i:i + 2], 16) for i in (0, 2, 4)] for k in knots], float)
        at = np.linspace(0, len(knots) - 1, n)
        channels = [np.interp(at, np.arange(len(knots)), channel) for channel in colors.T]
        out[name] = (np.stack(channels, 1) + .5).astype(np.uint8)
    return out


class Reach(SimpleValue):
    """A range whose top end means "no limit"."""

    def text(self, value: float) -> str:
        return "Unlimited" if value >= self.high else super().text(value)


class Sample:
    """The state behind the mock-up, and the actions that change it."""

    def __init__(self):
        self.playing, self.arrows, self.auto, self.help = True, False, True, False
        self.picked = {"force": "gravity", "gas": "Isothermal", "map": "Ember", "tool": "disk", "view": "Density",
                       "physics": "8192", "display": "Full", "scene": "Galaxy collision", "charge": "Mixed"}
        self.forces = {
            "gravity": [SimpleValue("Strength", .64, .01, 100, "How hard particles pull on each other.", log=True)],
            "coulomb": [SimpleValue("Strength", 5, .01, 1000, "How strongly charges act on each other.", log=True)],
            "spring": [SimpleValue("Stiffness", .1, .001, 10, "How fast the pull grows with the distance.", log=True)],
            "molecular": [SimpleValue("Depth", 1000, 1, 5000, "How strongly neighbours hold together.", log=True),
                          SimpleValue("Size", 40, 5, 200, "Distance at which they start to push apart.", unit="cells")]}
        self.zoom = 100.0
        self.count = "16.0 M"
        self.ramps = ramps()
        self.speed = SimpleValue("Speed", 1, .01, 10, "How fast simulated time runs.", log=True, form="{:.2g}x")
        self.softening = SimpleValue("Softening", 1.5, .1, 10, "Smooths the pull at very short range. Raise it if "
                                     "dense cores look noisy.", unit="cells")
        self.range = Reach("Range", 8192, 1, 8192, "Distance at which the force fades out.", log=True, unit="cells")
        self.drag = SimpleValue("Drag", 0, 0, 5, "Slows particles down over time.", unit="1/s", form="{:.2f}")
        self.sound = SimpleValue("Sound speed", .5, .05, 2, "How hard dense gas pushes back.", log=True)
        self.field = SimpleValue("Field strength", 0, 0, 1000, "A pull on everything, the same everywhere.")
        self.angle = SimpleValue("Direction", 270, 0, 360, "Where the uniform field pulls to.", form="{:.0f}\u00b0")
        self.exposure = SimpleValue("Exposure", .5, -4, 4, "Brightness of the picture.", unit="EV", form="{:+.1f}",
                                    default=0)
        self.size = SimpleValue("Size", 200, 10, 1000, "Brush diameter on the screen.", log=True, unit="px",
                                form="{:.0f}")
        self.spin = SimpleValue("Spin", 1, -2, 2, "Orbit speed. 1 is a stable disk, below 0 it turns the other way.",
                                form="{:+.1f}x")
        self.frames = 17.6 + np.cumsum(np.random.default_rng(3).normal(0, .5, 48)) * .3

    def option(self, group: str, name: str, label: str = "", help: str = "", icon: str | None = None,
               shortcut: str = "") -> SimpleAction:
        """An action that picks `name` in its group."""
        def pick() -> None:
            self.picked[group] = name
        return SimpleAction(f"{group}.{name}", label or name, help, icon, shortcut, pick,
                            active_when=lambda: self.picked[group] == name)

    def options(self, group: str, *names: str) -> list[SimpleAction]:
        return [self.option(group, name) for name in names]

    def switch(self, name: str, label: str, help: str = "", icon: str | None = None,
               shortcut: str = "") -> SimpleAction:
        """An action that turns the attribute `name` on and off."""
        return SimpleAction(name, label, help, icon, shortcut, lambda: setattr(self, name, not getattr(self, name)),
                            active_when=lambda: getattr(self, name))


def _inspector(panel: Panel, state: Sample) -> list[Widget]:
    place = Column(Rect(16, 6, INSPECTOR - 32, 0))
    widgets: list[Widget] = []

    def header(key: str, title: str, note: str = "") -> bool:
        if widgets:
            place.skip(5)
            widgets.append(Divider(f"{key}.line", Rect(0, place.y, INSPECTOR, 1)))
            place.skip(5)
        widgets.append(SectionHeader(key, place.take(38), title, note))
        return panel.is_open(key)

    def slider(key: str, value: SimpleValue, **kwargs) -> None:
        widgets.append(Slider(key, place.take(T.ROW, gap=2), value, **kwargs))

    if header("force", "Force"):
        tiles = [state.option("force", key, *text[:1], help=text[2], icon=text[1]) for key, text in FORCES.items()]
        widgets.append(IconTiles("force.kind", place.take(64, gap=9), tiles))
        for value in state.forces[state.picked["force"]]:
            slider(f"force.{value.label.lower()}", value)
        slider("force.softening", state.softening)
        slider("force.range", state.range)
        slider("force.drag", state.drag)
    if header("gas", "Gas pressure"):
        widgets.append(Segmented("gas.kind", place.take(T.CTRL_H, gap=8),
                                 state.options("gas", "None", "Isothermal", "Polytropic")))
        slider("gas.sound", state.sound, enabled=lambda: state.picked["gas"] != "None")
    if header("field", "Uniform field", lambda: state.field.text(state.field.get()) if state.field.get() else "Off"):
        dial, rest = place.take(T.ROW + 8, gap=4).split_left(52, 18)
        widgets += [Dial("field.angle", dial, state.angle),
                    Slider("field.strength", rest.split_top(T.ROW)[0], state.field)]
    if header("look", "Appearance", lambda: state.picked["map"]):
        place.skip(3)
        maps = [state.option("map", name) for name in state.ramps]
        widgets.append(Swatches("look.map", place.take(28, gap=11), maps, list(state.ramps.values()), columns=6))
        slider("look.exposure", state.exposure)
        widgets.append(Toggle("look.auto", place.take(34), state.switch("auto", "Auto exposure", shortcut="E")))
        widgets.append(Toggle("look.arrows", place.take(34), state.switch("arrows", "Force arrows", shortcut="F")))
    if header("mesh", "Resolution"):
        for key, label, names in (("physics", "Physics", ("8192", "4096", "2048")),
                                  ("display", "Display", ("Full", "Half", "Quarter"))):
            left, right = place.take(T.CTRL_H, gap=8).split_left(72)
            widgets += [Text(f"mesh.{key}.label", left, label, "label", T.TEXT_2),
                        Segmented(f"mesh.{key}", right, state.options(key, *names))]
    return widgets


def _icons(row: Row, *actions: SimpleAction, size: float = 36) -> list[Widget]:
    return [IconButton(action.id, row.take(size, size), action) for action in actions]


def _line(row: Row, key: str, h: float = 24) -> Divider:
    row.skip(6)
    line = Divider(key, row.take(1, h))
    row.skip(6)
    return line


def main_screen(ui: Ui, state: Sample) -> list[Panel]:
    """All cards for the size of the window."""
    window, m = ui.window, T.LG
    right, low = window.w - m - INSPECTOR, window.h - m - DOCK

    def act(name: str, label: str, icon: str, shortcut: str = "", help: str = "", **kwargs) -> SimpleAction:
        return SimpleAction(name, label, help, icon, shortcut, lambda: ui.toast(label), **kwargs)

    def scenes() -> None:
        ui.open_menu(ui.rect_of("scene"), [
            *(state.option("scene", name, icon=icon, shortcut=f"Alt+{i}")
              for i, (name, icon) in enumerate(SCENES.items(), 1)),
            DIVIDER, act("open", "Open...", "open", "Ctrl+O"), act("save", "Save", "save", "Ctrl+S"),
            act("image", "Particles from an image...", "image"), DIVIDER, act("dice", "Surprise me", "dice")])

    title = fonts.text_width("Particle Mesh", "title") + 4
    row = Row(Rect(12, 0, 0, BAR), 2)
    scene = [Glyph("logo", row.take(26, 26, gap=10), "logo", T.ACCENT),
             Text("name", row.take(title), "Particle Mesh", "title"),
             _line(row, "scene.line"), Button("scene", row.take(158, T.CTRL_H), SimpleAction(
                 "scene", state.picked["scene"], "Scenes to start from.", command=scenes), trailing="chevron")]
    panels = [Panel("scene", Rect(m, m, row.x + 6, BAR), scene)]

    def play() -> None:
        state.playing = not state.playing
        pause.icon, pause.label = ("pause", "Pause") if state.playing else ("play", "Play")

    pause = SimpleAction("play", "Pause", icon="pause", shortcut="Space", command=play)
    row = Row(Rect(8, 0, 0, BAR), 2)
    transport = _icons(row, act("undo", "Undo", "undo", "Ctrl+Z, U"),
                       act("redo", "Redo", "redo", "Ctrl+Y, Y", enabled_when=lambda: False),
                       act("clear", "Clear", "trash", "C", "Removes all particles. Undo brings them back."))
    transport += [_line(row, "transport.line1"), *_icons(row, act("restart", "Restart", "restart", "T")),
                  IconButton("play", row.take(36, 36), pause, primary=True),
                  *_icons(row, act("step", "Single step", "step", "N"))]
    transport.append(_line(row, "transport.line2"))
    row.skip(6)                                 # a text has no margin of its own, as the icons have
    transport.append(InlineSlider("speed", row.take(246, T.CTRL_H), state.speed, 36))
    width = row.x + 14
    # centred on what is left of the inspector, where the scene is
    middle = max(panels[0].rect.right + 12, round((right - width) / 2) + 20)
    panels.append(Panel("transport", Rect(middle, m, width, BAR), transport))

    row = Row(Rect(8, 0, 0, BAR), 1)
    look = [Segmented("view", row.take(136, T.CTRL_H, gap=5), state.options("view", "Density", "Potential")),
            *_icons(row, act("camera", "Save picture", "camera", "S", "A PNG of the picture without the panels."),
                    state.switch("help", "Keyboard shortcuts", icon="help", shortcut="F1, H"),
                    SimpleAction("inspector", "Panel", "Shows or hides the settings.", "panel", "M",
                                 lambda: setattr(inspector, "visible", not inspector.visible),
                                 active_when=lambda: inspector.visible), size=34)]
    panels.append(Panel("view", Rect(right, m, INSPECTOR - 84 - T.SM, BAR), look))
    row = Row(Rect(7, 0, 0, BAR), 2)
    panels.append(Panel("window", Rect(window.w - m - 84, m, 84, BAR), _icons(
        row, act("minimise", "Minimise", "minimise"), act("quit", "Quit", "close", "Ctrl+Q"), size=34)))

    top = m + BAR + T.MD
    inspector = Panel("inspector", Rect(right, top, INSPECTOR, window.h - top - m),
                      build=lambda p: _inspector(p, state), structure=lambda: state.picked["force"], fit=True)
    panels.append(inspector)

    column = Column(Rect(8, 8, 44, 0), 4)
    tools = [ToolButton(f"tool.{key}", column.take(44), state.option("tool", key, name, icon=key, shortcut=str(i)))
             for i, (key, name) in enumerate(TOOLS.items(), 1)]
    panels.append(Panel("tools", Rect(m, round((window.h - column.y - 4) / 2), 60, column.y + 4), tools))

    row = Row(Rect(14, 0, 0, DOCK), 8)
    options = [Glyph("tool.icon", row.take(22, 22), lambda: state.picked["tool"], T.ACCENT),
               Text("tool.name", row.take(50), lambda: TOOLS[state.picked["tool"]], "strong"),
               _line(row, "options.line1", 32),
               InlineSlider("size", row.take(196, T.CTRL_H), state.size, 48), _line(row, "options.line2", 32),
               InlineSlider("spin", row.take(178, T.CTRL_H), state.spin, 40)]
    width = row.x + 8
    panels.append(Panel("options", Rect(middle + round((panels[1].rect.w - width) / 2), low, width, DOCK), options))

    ui.place_toasts(middle + panels[1].rect.w / 2, low - T.MD)

    of = fonts.text_width("16.0 M", "title") + 10
    status = [Text("count", Rect(16, 9, of, 24), lambda: state.count, "title"),
              Text("capacity", Rect(16 + of, 10, 168 - of, 24), "of 100 M", "label", T.TEXT_2),
              Meter("fill", Rect(16, 41, 160, 4), .16, tip=Tip("Particles", "At most 100 M fit into the memory.")),
              Divider("status.line", Rect(192, 14, 1, 32)), Text("fps", Rect(208, 9, 48, 22), "57 fps", "strong"),
              Text("ms", Rect(256, 10, 52, 21), "17.6 ms", "caption", T.TEXT_2, "r"),
              Sparkline("frames", Rect(208, 32, 100, 18), lambda: state.frames, 12, 24, tip=Tip("Time per frame",
                        "The last 48 frames."))]
    panels.append(Panel("status", Rect(m, low, 324, DOCK), status))

    row, legend = Row(Rect(8, 0, 0, DOCK), 2), []
    if window.w >= WIDE:
        row.skip(10)
        legend = [ColorBar("ramp", row.take(168, 44, gap=8), lambda: state.ramps[state.picked["map"]],
                           "Particles per pixel", [(0, "0"), (.5, "10"), (1, "87")]), _line(row, "legend.line", 32)]
    legend += [*_icons(row, act("zoom.out", "Zoom out", "minus", "Down")),
               Text("zoom", row.take(46), lambda: f"{state.zoom:.0f}%", "strong", align="c"),
               *_icons(row, act("zoom.in", "Zoom in", "plus", "Up"),
                        act("fit", "Fit", "fit", "G", "Shows all particles."))]
    width = row.x + 6
    panels.append(Panel("legend", Rect(right - T.MD - width, low, width, DOCK), legend))
    return panels


def shortcut_groups() -> list[tuple[str, list[SimpleAction]]]:
    """What the shortcut overlay of the simulator will list, from the plan of its key map."""
    groups = {
        "Time": {"Play or pause": "Space", "Single step": "N, .", "Slower": "-, J", "Faster": "+, K", "Restart": "T"},
        "Edit": {"Undo": "Ctrl+Z, U", "Redo": "Ctrl+Y, Y", "Clear": "C", "Save picture": "S"},
        "View": {"Zoom": "Up, Down", "Fit to particles": "G", "Reset the view": "R", "Density or potential": "P",
                 "Colour by": "V", "Force arrows": "F", "Auto exposure": "E", "Next colours": "Right"},
        "Tools": {name: str(i) for i, name in enumerate(TOOLS.values(), 1)},
        "Window": {"Settings": "M", "Shortcuts": "F1, H", "Quit": "Ctrl+Q"},
    }
    return [(title, [SimpleAction(f"{title}.{label}", label, shortcut=keys) for label, keys in rows.items()])
            for title, rows in groups.items()]


def lay_over(picture: np.ndarray, ui: Ui, dirty: list[Dirty], glass: bool = True) -> np.ndarray:
    """The picture with the UI on it. dirty: the first list of a Ui, which holds all of every layer."""
    out = picture.astype(np.float32)
    height, width = out.shape[:2]
    if glass:
        small = Image.fromarray(picture).resize((width // 16, height // 16), Image.Resampling.BOX)
        blurred = np.asarray(small.resize((width // 48, height // 48), Image.Resampling.BICUBIC)
                             .resize((width, height), Image.Resampling.BICUBIC), np.float32)
        for panel in ui.panels:
            if panel.visible and (part := intersect(panel.box, (0, 0, width, height))):
                x0, y0, x1, y1 = part
                mask = round_rect_mask(*panel.size, panel.radius * ui.scale)[:y1 - y0, :x1 - x0, None] / 255
                out[y0:y1, x0:x1] += (blurred[y0:y1, x0:x1] - out[y0:y1, x0:x1]) * mask
    dimmed = False
    for layer, x, y, pixels, _, *_ in dirty:
        if layer != "cards" and not dimmed:
            out *= 1 - ui.dim
            dimmed = True
        h, w = pixels.shape[:2]
        below = out[y:y + h, x:x + w]
        below[...] = pixels[..., :3] + below * (1 - pixels[..., 3:] / 255)
    return (out + .5).clip(0, 255).astype(np.uint8)
