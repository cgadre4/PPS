"""
Pictures of the kit, without a window or a GPU:

    python -m particle_mesh.ui.kit.gallery out.png [--size 3840x2160] [--fallback-font]

writes out.png (the mock-up of the main screen with a tooltip and a message), out_menu.png (menu and number entry),
out_shortcuts.png (the overlay) and out_widgets.png (every widget in every state).
"""
import argparse
import os
from collections.abc import Callable, Sequence

import numpy as np
from PIL import Image

from particle_mesh.ui.kit import fonts, icons
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import KeyPress, PointerState, Touch
from particle_mesh.ui.kit.gallery_art import canvas, encounter, lay_over, ramps
from particle_mesh.ui.kit.gallery_screen import Sample, main_screen, shortcut_groups
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.model import SimpleAction, SimpleValue
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.kit.widgets.base import Widget
from particle_mesh.ui.kit.widgets.buttons import Button, IconButton, SectionHeader, Toggle, ToolButton
from particle_mesh.ui.kit.widgets.choices import IconTiles, Segmented, Swatches
from particle_mesh.ui.kit.widgets.readouts import ColorBar, Glyph, Keycaps, Meter, Sparkline
from particle_mesh.ui.kit.widgets.sliders import Dial, InlineSlider, Slider
from particle_mesh.ui.kit.widgets.text import NumberField, Text

STATES = ("Normal", "Hover", "Pressed", "Active", "Focus", "Off")
GAP, NAMES = 32, 116                        # space between the columns, width of the row names
# Widgets that can be switched on; a slider with the state Active would look like the normal one
HAVE_ACTIVE = (Toggle, IconButton)


def _action(active: bool, enabled: bool, label: str = "Restart", icon: str = "restart", key: str = "") -> SimpleAction:
    return SimpleAction(label, label, icon=icon, shortcut=key, active_when=lambda: active, enabled_when=lambda: enabled)


def _options(enabled: bool, labels: Sequence[str], names: Sequence[str] = ()) -> list[SimpleAction]:
    pictures = names or [None] * len(labels)
    return [_action(i == 1, enabled, label, icon) for i, (label, icon) in enumerate(zip(labels, pictures, strict=True))]


def _rows() -> dict[str, tuple[float, Callable[[str, Rect, bool, bool], Widget]]]:
    """Name: height, and what makes the widget from (key, place, active, enabled)."""
    value = SimpleValue("Softening", 1.5, .1, 10, unit="cells")
    signed = SimpleValue("Exposure", 1.2, -4, 4, unit="EV", form="{:+.1f}", default=0)
    size = SimpleValue("Size", 200, 10, 1000, log=True, unit="px", form="{:.0f}")
    angle = SimpleValue("Direction", 235, 0, 360)
    maps = ramps()
    return {
        "Slider": (44, lambda k, r, a, e: Slider(k, r, value, enabled=lambda: e)),
        "Signed slider": (44, lambda k, r, a, e: Slider(k, r, signed, enabled=lambda: e)),
        "Inline slider": (32, lambda k, r, a, e: InlineSlider(k, r, size, 50, enabled=lambda: e)),
        "Segmented": (32, lambda k, r, a, e: Segmented(k, r, _options(e, ("None", "Isothermal", "Polytropic")))),
        "Icon tiles": (64, lambda k, r, a, e: IconTiles(k, r, _options(e, ("Gravity", "Coulomb", "Springs"),
                                                                       ("gravity", "coulomb", "spring")))),
        "Swatches": (66, lambda k, r, a, e: Swatches(k, r, _options(e, list(maps)), list(maps.values()))),
        "Toggle": (32, lambda k, r, a, e: Toggle(k, r, _action(a, e, "Auto exposure"))),
        "Button": (32, lambda k, r, a, e: Button(k, r._replace(w=150), _action(a, e))),
        "Menu button": (32, lambda k, r, a, e: Button(k, r._replace(w=180), _action(a, e, "Galaxy collision", ""),
                                                      trailing="chevron")),
        "Main button": (32, lambda k, r, a, e: Button(k, r._replace(w=150), _action(a, e, "Start", "play"),
                                                      primary=True)),
        "Icon button": (36, lambda k, r, a, e: IconButton(k, r._replace(w=36), _action(a, e, icon="camera"))),
        "Round button": (36, lambda k, r, a, e: IconButton(k, r._replace(w=36), _action(a, e, icon="pause"),
                                                           primary=True)),
        "Tool button": (44, lambda k, r, a, e: ToolButton(k, r._replace(w=44), _action(a, e, icon="disk", key="1"))),
        "Dial": (52, lambda k, r, a, e: Dial(k, r._replace(w=52), angle, enabled=lambda: e)),
        "Section": (36, lambda k, r, a, e: SectionHeader(k, r, "Uniform field", "Off")),
    }


def widget_sheet(ui: Ui) -> list[Panel]:
    """Every widget in every state, one row each, and below them what does not react."""
    card = Rect(T.LG, T.LG, ui.window.w - 2 * T.LG, ui.window.h - 2 * T.LG)
    cell = min(290, (card.w - 2 * T.XL - NAMES) / len(STATES) - GAP)
    columns = [NAMES + T.XL + i * (cell + GAP) for i in range(len(STATES))]
    widgets: list[Widget] = [Text(f"state {s}", Rect(x, 14, cell, 20), s, "strong", T.TEXT)
                             for s, x in zip(STATES, columns, strict=True)]
    y = 48.0
    for name, (height, make) in _rows().items():
        widgets.append(Text(name, Rect(T.XL, y, NAMES, height), name, "label", T.TEXT_3))
        for state, x in zip(STATES, columns, strict=True):
            widget = make(f"{name} {state}", Rect(x, y, cell, height), state == "Active", state != "Off")
            if state == "Active" and not isinstance(widget, HAVE_ACTIVE) or state == "Off" and name == "Section":
                continue
            widget.hover = state in ("Hover", "Pressed")
            widget.pressed, widget.focused = state == "Pressed", state == "Focus"
            if isinstance(widget, Segmented | Swatches):
                widget.part = 2
                widget.press(Touch(*widget.option_rect(2).centre)) if state == "Pressed" else None
            widgets.append(widget)
        y += height + 14
    x, value = columns[0], SimpleValue("Softening", 1.5, .1, 10)
    fields = [NumberField(f"field {i}", Rect(columns[4] + i * 100, y + 10, 88, 24), value) for i in range(2)]
    fields[1].text, fields[1].wrong, fields[1].caret, fields[1].anchor = "1.5.2", True, 5, 5
    widgets += [
        Text("rest", Rect(T.XL, y, NAMES, 44), "Readouts", "label", T.TEXT_3), *fields,
        ColorBar("bar", Rect(x, y, cell, 44), ramps()["Ember"], "Particles per pixel",
                 [(0, "0"), (.5, "10"), (1, "87")], "log scale"),
        Meter("meter", Rect(columns[1], y + 10, cell, 4), .16), Meter("full", Rect(columns[1], y + 28, cell, 4), .95),
        Sparkline("line", Rect(columns[2], y + 4, cell, 36), lambda: 5 + 3 * np.sin(np.arange(60) / 4), 0, 10),
        Keycaps("keys", Rect(columns[3], y, 130, 44), "Ctrl+Z, U"),
        Text("cut", Rect(columns[3] + 145, y, 105, 44), "A text that is too long", "body", T.TEXT_2)]
    names, step = list(icons.ICONS), (card.w - 2 * T.XL) / len(icons.ICONS)
    widgets += [Glyph(f"icon {name}", Rect(T.XL + i * step, y + 62, 22, 22), name, T.TEXT_2)
                for i, name in enumerate(names)]
    return [Panel("sheet", card, widgets, fit=True, foot=16)]


def pages(width: int, height: int) -> dict[str, Ui]:
    """Name of the page: the UI in the state it shows."""
    def screen(point: tuple[str, float]) -> Ui:
        ui, (key, dx) = Ui(width, height), point
        ui.panels += main_screen(ui, Sample())
        x, y = ui.find(key).centre()
        ui.pointer(PointerState(x + dx * ui.scale, y))
        return ui

    def settle(ui: Ui) -> Ui:
        for time in (0.0, 1.0, 2.0):
            ui.refresh(time)
        return ui

    main = screen(("force.softening", 0))
    main.toast("Undone: erase. Ctrl+Y brings it back", seconds=60)
    menu = screen(("scene", 0))
    slider = menu.find("force.strength")
    slider.panel.edit(slider.value, slider.key, slider.field_box())
    menu.find("scene").action.run()
    menu.keys([KeyPress("down")] * 3)
    menu.toast("No room for more particles. Erase or clear some first", "warning", 60)
    menu.toast("Could not read galaxy.png", "error", 60)
    shortcuts = screen(("gas.kind", 0))
    shortcuts.open_overlay(shortcut_groups())
    sheet = Ui(width, height)
    sheet.panels += widget_sheet(sheet)
    return {"": settle(main), "_menu": settle(menu), "_shortcuts": settle(shortcuts), "_widgets": settle(sheet)}


def main(arguments: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="python -m particle_mesh.ui.kit.gallery",
                                     description="Pictures of the UI kit.")
    parser.add_argument("out", help="name of the picture of the main screen; the others are put next to it")
    parser.add_argument("--size", default="3840x2160", help="pixels, default 3840x2160")
    parser.add_argument("--fallback-font", action="store_true", help="as on a machine without Segoe UI")
    options = parser.parse_args(arguments)
    width, height = (int(v) for v in options.size.split("x"))
    fonts.use_fallback(options.fallback_font)
    picture = canvas(width, height, encounter(), ramps()["Ember"])
    stem, extension = os.path.splitext(options.out)
    for name, ui in pages(width, height).items():
        Image.fromarray(lay_over(picture, ui, ui.take_dirty())).save(f"{stem}{name}{extension or '.png'}")


if __name__ == "__main__":
    main()
