"""The cards at the upper edge: the scene, the time, and what is shown."""
from particle_mesh.physics.scene_table import SCENES
from particle_mesh.ui import readouts
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.events import Tip
from particle_mesh.ui.kit.layout import Rect, Row
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.widgets.base import Widget
from particle_mesh.ui.kit.widgets.buttons import Button, IconButton
from particle_mesh.ui.kit.widgets.choices import Segmented
from particle_mesh.ui.kit.widgets.readouts import Glyph
from particle_mesh.ui.kit.widgets.text import Text
from particle_mesh.ui.menus import EDIT_MENU, MORE_MENU
from particle_mesh.ui.screens.layout import BAR, GAP, INSPECTOR, Places
from particle_mesh.ui.screens.parts import BUTTON, OpenMenu, Parts, icon_buttons, inline_slider, line

SPEED_TRACK, SHORT_SPEED_TRACK = 112, 96
OWN_SCENE = "Your scene"                # one that the user has made: ui.own_scene


def scene_card(parts: Parts, places: Places) -> Panel:
    """The sign of the program, and its scene: the button opens the gallery of them."""
    engine = parts.session.engine
    names = max(parts.width(name, "body") for name in (OWN_SCENE, *(scene.label for scene in SCENES.values())))
    row = Row(Rect(12, 0, 0, BAR))
    widgets = [Glyph("logo", row.take(24, 24, gap=8), "logo", T.ACCENT, Tip("Particle Mesh")),
               Button("scene", row.take(names + 72, T.CTRL_H), parts.action(
                   "scene.gallery", lambda: OWN_SCENE if engine.scene.own else SCENES[engine.scene.key].label,
                   lambda: "spray" if engine.scene.own else SCENES[engine.scene.key].icon),
                      trailing="chevron")]
    return Panel("scene", places.top_left(row.x + 8), widgets, color=parts.color)


def transport_card(parts: Parts, places: Places, scene: Panel) -> Panel:
    """Edits, and the course of time. scene: the card on its left."""
    row = Row(Rect(8, 0, 0, BAR), 2)
    edits, start = (("undo", "redo", "clear"), ("restart",)) if places.roomy else (("undo", "redo"), ())
    widgets: list[Widget] = icon_buttons(row, *map(parts.action, edits))
    widgets.append(line(row, "transport.line1"))
    widgets += [*icon_buttons(row, *map(parts.action, start)),
                IconButton("play_pause", row.take(BUTTON, BUTTON), parts.action("play_pause"), primary=True),
                *icon_buttons(row, parts.action("single_step")), line(row, "transport.line2")]
    row.skip(6)                             # a text has no margin of its own, as the icons have
    widgets.append(inline_slider(parts, row, "time_scale", SPEED_TRACK if places.fair else SHORT_SPEED_TRACK, gap=8))
    if places.fair:
        widgets.append(Text("speed", row.take(64, 20), lambda: readouts.measured_speed(parts.session), "caption", T.TEXT_3,
                            "r", Tip("Measured speed", readouts.BY_KEY["time_step"].help)))
    place = places.top_middle(row.x + 14, scene.rect.right + GAP)
    return Panel("transport", place, widgets, color=parts.color)


def view_card(parts: Parts, places: Places) -> Panel:
    """What the picture shows, and what belongs to the program."""
    menu = MORE_MENU if places.roomy else (*EDIT_MENU, *MORE_MENU)
    more = OpenMenu(parts, "more", "More", "Files, pictures, frame rate, size of the buttons, and the end", menu, "more")

    def build(panel: Panel) -> list[Widget]:
        icons = 3 * BUTTON + 2
        row = Row(Rect(8, 0, INSPECTOR - 16, BAR))
        widgets: list[Widget] = []
        if parts.session.engine.shows_field:
            widgets.append(Segmented("view", row.take(row.rect.w - icons - 12, T.CTRL_H, gap=12),
                                     parts.options(("view_density", "view_potential"))))
        row.gap = 1
        widgets += icon_buttons(row, parts.action("help"), parts.action("toggle_settings"), more)
        panel.place(places.top_right(row.x + 7))
        return widgets

    return Panel("view", places.top_right(BAR), build=build, structure=lambda: parts.session.engine.shows_field,
                 color=parts.color)
