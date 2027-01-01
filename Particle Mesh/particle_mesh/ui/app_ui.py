"""
The user interface of the simulator as a layer of the router: the cards of ui.screens on the UI kit, brought up to date
once per frame. It holds no settings: everything that it shows is asked for.
"""
import math
from collections import deque
from collections.abc import Mapping, Sequence
from time import perf_counter

from particle_mesh.render.compose import UiPlane
from particle_mesh.render.legend import LegendRamp
from particle_mesh.render.ui_tiles import UiTiles
from particle_mesh.ui import commands, keymap
from particle_mesh.ui.kit.events import KeyPress, PointerState
from particle_mesh.ui.kit.model import Action, SimpleAction
from particle_mesh.ui.kit.popovers import TOASTS
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.paint_schedule import PaintSchedule, hand_over
from particle_mesh.ui.scale import fitting_scale
from particle_mesh.ui.screens import bottom, gallery, inspector, minimal, rail, top
from particle_mesh.ui.screens.layout import GAP, Places
from particle_mesh.ui.screens.parts import Parts
from particle_mesh.ui.session import FIRST_STEPS, Session
from particle_mesh.ui.tools import TOOLS, Tool

AWAY = -1.0                     # no place of the screen
READ_AGAIN = 0.25               # seconds: numbers that move cannot be read any faster
FRAMES = 48                     # in the curve of the frame times
# What can lie over everything, one of them at a time, and the command that opens and closes it
PAGES: Mapping[str, str] = {"help": "help", "gallery": "scene.gallery"}


class AppUi:
    def __init__(self, session: Session, tools: Mapping[str, Tool] = TOOLS, before: "AppUi | None" = None):
        """It is as large as session.controls says now. before: the one that is on the screen, which it is to replace: draw()
        then paints it a little at a time, until it is `complete`, and begin() makes it the one that counts."""
        self.session, self.tools, self._before = session, tools, before
        size, self.scale = (session.camera.width, session.camera.height), session.controls.ui_scale
        self.ui = Ui(*size, fitting_scale(*size, self.scale), session.settings.motion)
        self._ramp, self._shown = (before._ramp, before._shown) if before else (LegendRamp(), bottom.ShownLegend())
        self._legend_due = self._curve_due = -math.inf      # when to look again
        self._frames: deque[float] = deque(before._frames if before else (), maxlen=FRAMES)     # seconds that the last ones took
        self._curve: tuple[float, ...] = ()                 # the same as they are shown, 0 to 1
        self._time: float | None = None                     # of the last frame
        self._told: dict[str, float] = {}                   # the messages that are shown, and until when
        self._schedule = PaintSchedule()
        self._in_the_gallery: tuple | None = None           # what its tiles depend on
        self._page = ""                                     # the one of PAGES that was open, or should have been
        self._make()
        if before:
            self.ui.in_stages()
        else:
            self.begin()

    def begin(self) -> None:
        """From now on it is this one that the user sees."""
        self.session.close_card, self.session.free_area = self.cancel, self.free_area
        if self._before:
            self.inspector.scroll_to(self._before.inspector.scroll)
            self._before = None

    @property
    def complete(self) -> bool:
        """Whether draw() has handed over all of it."""
        return self.ui.complete

    def _make(self):
        """All cards, for the size of the window."""
        ui, tools, shown, before = self.ui, self.tools, self._shown, self._before
        self._places = places = Places.of(ui.window)
        opened, folded = (before._parts.opened, before._parts.folded) if before else (None, None)
        self._parts = parts = Parts(self.session, ui, opened, folded, one_at_a_time=not places.fair)
        ui.floating.most = TOASTS if places.fair else 1
        self.scene_card, self.tool_rail = top.scene_card(parts, places), rail.rail(parts, places, tools)
        self.legend, status = bottom.legend_card(parts, places, shown), bottom.status_card(parts, places, lambda: self._curve)
        self.options = bottom.ToolOptions(parts, places, tools, self.legend, self.tool_rail)
        self.details = bottom.details_card(parts, places, status, self.options.bar, self.tool_rail)
        self.inspector = inspector.inspector(parts, places)
        if not before:
            inspector.fold_what_does_not_fit(self.inspector)
        view = top.view_card(parts, places)
        self._page_buttons = {"gallery": (self.scene_card, "scene"), "help": (view, "help")}
        self._always = [self.scene_card, top.transport_card(parts, places, self.scene_card), view, self.tool_rail,
                        self.inspector, self.legend, status, self.options.bar]
        self._opener, self._paused = minimal.opener(parts, places), minimal.paused(parts, places)
        self._bare_legend = bottom.bare_legend_card(parts, places, shown)
        self._tool_mark = minimal.tool_mark(parts, places, tools, beside=self._paused)
        self._empty = minimal.empty_world(parts, places)
        ui.panels[:] = [self._empty, *self._always, self.details, self.options.card]
        ui.cards.load_bare([self._opener, self._paused, self._tool_mark, self._bare_legend], [places.bare_buttons(3)])
        ui.load_page("gallery", gallery.gallery(parts, places))
        ui.load_overlay(shortcut_groups())
        self._follow()

    # ---- as a layer of the router

    def hit(self, x: float, y: float, passing: bool = False) -> bool:
        if not self._resting():
            self._follow()
        return self.ui.covers(x, y, messages=not passing)

    def pressed_elsewhere(self) -> None:
        self.ui.leave()

    def pointer(self, state: PointerState, active: bool) -> None:
        # While a slider is held only that changes at once, and it is painted here. The other cards may follow in turns
        if (state.left or state.right or state.middle) and not self.ui.holding or any(state.wheel):
            self._schedule.wake()
        began = perf_counter()
        self.ui.pointer(state if active else state._replace(x=AWAY, y=AWAY))
        self._schedule.spent(perf_counter() - began)

    def keys(self, presses: Sequence[KeyPress], text: str) -> Sequence[KeyPress]:
        if presses or text:
            self._schedule.wake()
        if self.ui.floating.overlay.open:       # where only the keys of PAGES still do what they usually do
            for command in map(keymap.command_for, presses):
                if command in PAGES.values():
                    commands.run(self.session, command)
                    return []
        return self.ui.keys(presses, text)

    def takes_keys(self) -> bool:
        return self.ui.takes_keys

    def let_go(self) -> None:
        self.ui.let_go()

    def cancel(self) -> bool:
        """Closes what has been opened last. The kit does that itself for a number field, a menu and the overlay, as long as
        the keys go through it."""
        opened, floating = self._parts.opened, self.ui.floating
        shown = [name for name, card in (("options", self.options.card), ("details", self.details))
                 if name in opened and card.visible and self.session.controls.ui_open]     # nobody misses what he cannot see
        if floating.modal:
            floating.modal.hide()
        elif typing := next((panel for panel in self.ui.panels if panel.editor), None):
            typing.close_editor()
        elif shown:
            opened.discard(shown[0])
        else:
            return False
        return True

    # ---- once per frame

    def draw(self, interface: UiTiles | UiPlane, time: float, tag: tuple[str, float, float] | None = None) -> None:
        """After the router: brings the cards up to date and hands over what has changed. time: seconds. tag: words at the
        pointer, and the pixel where their middle is to be."""
        self._schedule.begin()
        self._parts.readings.refresh(time)
        self._measure(time)
        self._follow_legend(time)
        self._follow_page()
        resting = self._resting()
        if self._schedule.next_turn() or not resting:
            self._follow()
        if tag is not None:
            self.ui.tag(*tag)
        self.ui.refresh(time, self._schedule.budget, resting)
        self._show_messages(time)
        hand_over(self.ui, interface)

    def free_area(self) -> tuple[float, float, float, float]:
        """The part of the window that no card covers, in pixels, y up: left, bottom, right, top."""
        ui, scale = self.ui, self.ui.scale
        if not self.session.controls.ui_open:
            return 0.0, 0.0, float(ui.width), float(ui.height)
        right = self.inspector.rect.x - GAP if self.session.controls.settings_open else ui.window.right
        return ((self.tool_rail.rect.right + GAP) * scale, ui.height - (self.options.bar.rect.y - GAP) * scale,
                right * scale, ui.height - (self.scene_card.rect.bottom + GAP) * scale)

    def _resting(self) -> bool:
        """See PaintSchedule."""
        if self.session.controls.ui_open != self.ui.cards.is_open:
            self._schedule.wake()
        return self._schedule.resting and not self.ui.takes_keys

    def _follow(self):
        """Shows the cards that belong to the state of the session."""
        session, opened = self.session, self._parts.opened
        self.ui.cards.open(session.controls.ui_open)
        self.inspector.visible = session.controls.settings_open
        self.options.bar.refresh()              # what is left for the card depends on it
        self.options.card.visible = "options" in opened and self.options.has_more
        alone = self._parts.one_at_a_time and self.options.card.visible
        self.details.visible = "details" in opened and not alone
        self._empty.visible = not session.engine.live_count and not alone
        self._paused.visible = session.playback.paused
        self._tool_mark.visible = session.controls.tool != next(iter(self.tools))
        self._bare_legend.visible = self._shown.there

    def _follow_legend(self, time):
        legend, scale = self.session.legend, self.session.renderer.scale
        shown = self._shown
        shown.colors = self._ramp.poll(scale)
        if legend is None or shown.legend is None or legend.quantity != shown.legend.quantity or time >= self._legend_due:
            shown.legend, self._legend_due = legend, time + READ_AGAIN

    def _follow_page(self):
        """The overlay shows what the session says, and the session knows if the user has closed it."""
        controls = self.session.controls
        for page, (card, button) in self._page_buttons.items():
            if card.get(button).hover:
                self.ui.prepare_overlay(page)
        shown = self.session.engine.solver.key, self.session.engine.scene, controls.scene_count
        if shown != self._in_the_gallery:
            self._in_the_gallery = shown
            self.ui.floating.look_again()
        if controls.page != self._page:
            if controls.page:
                self.ui.open_overlay(controls.page)
            else:
                self.ui.close_overlay()
        self._page = controls.page = self.ui.floating.page
        if self._page == "help":
            self.session.notices.withdraw(FIRST_STEPS)

    def _measure(self, time):
        """The curve of the frame times. The middle of its height is their mean."""
        if self._time is not None and time > self._time:
            self._frames.append(time - self._time)
        self._time = time
        if time >= self._curve_due and self._frames:
            self._curve_due = time + READ_AGAIN
            most = 2.0 * sum(self._frames) / len(self._frames)
            self._curve = tuple(round(seconds / most, 2) for seconds in self._frames)

    def _show_messages(self, time):
        """Where they go depends on the bar of the tool, which has its place by now, and on the card over it."""
        window, options = self.ui.window, self.options
        if self.session.controls.ui_open:
            lowest = options.card if options.card.visible else options.bar
            self.ui.place_toasts(options.bar.rect.centre[0], lowest.rect.y - GAP)
        else:
            self.ui.place_toasts(window.centre[0], window.bottom - 2 * GAP)
        notices = self.session.notices
        told = {notice.text: notice for notice in notices.showing}
        for text in self._told.keys() - told.keys():
            if not notices.is_over(self._told[text]):       # one that has run out goes by itself, or waits for the overlay
                self.ui.withdraw_toast(text)
        for text, notice in told.items():
            if notice.until > self._told.get(text, -math.inf):      # a new one, or it is to stay for longer
                self.ui.toast(text, notice.level, notice.until - time, self._answer(notice))
        self._told = {text: notice.until for text, notice in told.items()}

    def _answer(self, notice):
        """The button of a message."""
        if notice.action is None:
            return None
        label, command = notice.action
        return SimpleAction(command, label, command=lambda: commands.run(self.session, command))


def shortcut_groups() -> list[tuple[str, list[Action]]]:
    """What the overlay lists."""
    return [(title, [SimpleAction(f"{title}: {what}", what, shortcut=keys) for keys, what in rows])
            for title, rows in keymap.help_groups().items()]
