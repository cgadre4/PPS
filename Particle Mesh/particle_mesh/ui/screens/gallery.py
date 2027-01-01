"""
The gallery of scenes: with how many particles the next one begins, and a picture of each. It lies over everything, below the
button that opens it. Loading a scene closes it (Session).
"""
from functools import partial

from particle_mesh.number_text import format_number
from particle_mesh.physics.scene_table import COUNTS, SCENES, SceneSpec, counts_on_offer, refusal
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.layout import Rect, Row
from particle_mesh.ui.kit.model import Action, SimpleAction
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.widgets.base import Widget
from particle_mesh.ui.kit.widgets.buttons import Button
from particle_mesh.ui.kit.widgets.choices import Segmented
from particle_mesh.ui.kit.widgets.text import Text
from particle_mesh.ui.kit.widgets.tiles import PictureTile
from particle_mesh.ui.screens.layout import BAR, GAP, MARGIN, PAD, Places
from particle_mesh.ui.screens.parts import Parts
from particle_mesh.ui.screens.scene_pictures import picture
from particle_mesh.ui.session import Session

COLUMNS, TILE, SPACE = 3, (328, 74), 8
SEGMENT, LINE = 78, 18          # width of one number of particles, height of the line that says what it takes
WIDTH = COLUMNS * (TILE[0] + SPACE) - SPACE + 2 * PAD


def gallery(parts: Parts, places: Places) -> Panel:
    session = parts.session
    first = PAD + T.CTRL_H + 4 + LINE + 10                              # where the tiles begin
    foot = first - (-len(SCENES) // COLUMNS) * (TILE[1] + SPACE) + 4

    def again() -> str:
        return f"Load again with {format_number(session.scene_count(session.engine.scene.key))}"

    def build(panel: Panel) -> list[Widget]:
        counts = count_choices(session)
        row = Row(Rect(PAD, PAD, WIDTH - 2 * PAD, T.CTRL_H))
        widgets: list[Widget] = [
            Text("title", row.take(parts.width("Scenes", "heading"), gap=T.XL), "Scenes", "heading"),
            Text("count.label", row.take(parts.width("Particles", "label"), gap=T.MD), "Particles", "label", T.TEXT_2)]
        left = row.x
        widgets.append(Segmented("count", row.take(SEGMENT * len(counts), T.CTRL_H), counts))
        width = max(parts.width(f"Load again with {format_number(n)}", "body") for n in COUNTS["pm"]) + 50
        widgets += [
            Button("scene.again", Rect(WIDTH - PAD - width, PAD, width, T.CTRL_H), parts.action("scene.again", again)),
            Text("memory", Rect(left, PAD + T.CTRL_H + 4, WIDTH - PAD - left, LINE), lambda: memory(session), "caption",
                 T.TEXT_3)]
        for i, (key, spec) in enumerate(SCENES.items()):
            place = Rect(PAD + i % COLUMNS * (TILE[0] + SPACE), first + i // COLUMNS * (TILE[1] + SPACE), *TILE)
            widgets.append(PictureTile(f"scene.{key}", place, parts.action(f"scene.{key}"), partial(picture, key),
                                       partial(note, session, spec)))
        row = Row(Rect(PAD, foot, WIDTH - 2 * PAD, T.CTRL_H))
        return [*widgets, *(Button(key, row.take(width, T.CTRL_H, gap=8), parts.action(key)) for key, width in
                            (("scene.surprise", 148), ("open", 96), ("save", 80))),
                Text("hint", row.rest(), "Esc closes this", "label", T.TEXT_3, "r")]

    # Another solver has other numbers on offer
    return Panel("gallery", Rect(MARGIN, MARGIN + BAR + GAP, WIDTH, foot + T.CTRL_H + PAD), build=build,
                 structure=lambda: session.engine.solver.key, color=T.POPOVER)


def count_choices(session: Session) -> list[Action]:
    """Numbers of particles for the next scene, the one that suits it first."""
    offered = counts_on_offer(session.engine.solver)

    def choice(count: int, label: str) -> Action:
        return SimpleAction(f"count.{count}", label, command=lambda: setattr(session.controls, "scene_count", count),
                            active_when=lambda: (session.controls.scene_count if session.controls.scene_count in offered else 0)
                            == count)
    return [choice(0, "Suggested"), *(choice(count, format_number(count)) for count in offered)]


def memory(session: Session) -> str:
    """What the chosen number of particles takes."""
    engine, count = session.engine, session.controls.scene_count
    if count not in counts_on_offer(engine.solver):
        return "As many as suit each scene. Another number is for the next scene that you choose"
    size = engine.particles.bytes_of(count)
    steps = session.history.most(size)
    undo = f"{format_number(size, 2)}B per undo step, {steps or 'no'} step{'s' * (steps != 1)}"
    full = ". Nothing can be painted until something is erased" if count == engine.capacity() else ""
    return f"{format_number(count)}: {undo}{full}"


def note(session: Session, spec: SceneSpec) -> str:
    """With how many particles the scene would begin now, or a word on it."""
    if refusal(session.engine.solver, spec):
        return ""
    count = session.scene_count(spec.key)
    if spec.suits:
        return f"{count:,} atoms"
    fewer = session.engine.solver.has_field and session.controls.scene_count == count < spec.counts[0]
    return f"better from {format_number(spec.counts[0])}" if fewer else format_number(count)
