"""
The mock-up of the main screen at the usual window sizes: nothing overlaps, sticks out or is cut short, with Segoe UI
and without. No window and no GPU; test_ui_kit.py says how to run it without the shared set-up.
"""
import itertools
import os
import sys

import numpy as np
import pytest

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PM_DIR)

from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit.events import KeyPress, PointerState
from particle_mesh.ui.kit.gallery import pages
from particle_mesh.ui.kit.gallery_art import lay_over
from particle_mesh.ui.kit.gallery_screen import WIDE, Sample, main_screen
from particle_mesh.ui.kit.layout import Rect
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.kit.widgets.readouts import Divider
from particle_mesh.ui.kit.widgets.sliders import Slider

SIZES = ((1600, 900), (1920, 1080), (2560, 1440), (2880, 1800), (3840, 2160))


@pytest.fixture(params=(False, True), ids=("segoe", "fallback"))
def font(request):
    fonts.use_fallback(request.param)
    yield
    fonts.use_fallback(False)


def screen(width, height, force="gravity"):
    ui, state = Ui(width, height), Sample()
    state.picked["force"] = force
    ui.panels += main_screen(ui, state)
    ui.refresh(0)
    return ui


def inside(inner, outer):
    return inner.x >= outer.x and inner.y >= outer.y and inner.right <= outer.right and inner.bottom <= outer.bottom


def cut_texts(panels):
    return [(widget.key, text) for panel in panels for widget in panel.widgets for text in widget.cut]


@pytest.mark.parametrize("size", SIZES, ids=lambda s: f"{s[0]}x{s[1]}")
def test_main_screen_fits_the_window(font, size):
    ui = screen(*size)
    for panel in ui.panels:
        assert inside(panel.rect, ui.window), panel.name
        content = Rect(0, 0, panel.rect.w, panel.rect.h + panel.scroll_limit)
        assert not [w.key for w in panel.widgets if not inside(w.rect, content)], panel.name
        reacting = [w for w in panel.widgets if not isinstance(w, Divider)]
        assert not [(a.key, b.key) for a, b in itertools.combinations(reacting, 2) if a.rect.overlaps(b.rect)]
    assert not [(a.name, b.name) for a, b in itertools.combinations(ui.panels, 2) if a.rect.overlaps(b.rect)]
    assert not cut_texts(ui.panels)


@pytest.mark.parametrize("size", [(1920, 1080), (2560, 1440)], ids=lambda s: f"{s[0]}x{s[1]}")
def test_the_numbers_fit_at_both_ends_of_every_slider(font, size):
    ui = screen(*size)
    sliders = [w for p in ui.panels for w in p.widgets if isinstance(w, Slider)]
    assert len(sliders) > 8
    for end in (0, 1):
        for slider in sliders:
            slider.value.set(slider.value.from_unit(end))
        ui.refresh(1)
        assert not cut_texts(ui.panels)


def test_the_longest_inspector_fits_or_scrolls():
    """Molecular forces have the most rows."""
    ui = screen(1600, 900, "molecular")
    inspector = next(p for p in ui.panels if p.name == "inspector")
    assert inspector.scroll_limit > 0 and inside(inspector.rect, ui.window) and not cut_texts([inspector])
    inspector.reveal(ui.find("mesh.display"))
    assert inside(ui.rect_of("mesh.display"), inspector.rect)


@pytest.mark.parametrize("height", range(1408, 1441, 4))
def test_a_card_as_high_as_its_widgets_does_not_scroll(height):
    """Whatever the rounding of its edges."""
    inspector = next(p for p in screen(2560, height).panels if p.name == "inspector")
    assert inspector.rect.h == inspector.extent and inspector.scroll_limit == 0


def test_the_legend_needs_a_wide_window():
    for width, height in SIZES:
        ui = screen(width, height)
        assert any(w.key == "ramp" for p in ui.panels for w in p.widgets) == (ui.window.w >= WIDE)


def test_every_page_has_all_its_glyphs_and_no_cut_text(font, monkeypatch):
    drawn, real = set(), fonts.text_mask

    def text_mask(text, weight, px):
        drawn.update((char, weight) for char in text)
        return real(text, weight, px)
    monkeypatch.setattr(fonts, "text_mask", text_mask)
    for name, ui in pages(1920, 1080).items():
        popovers = [p for layer in ui.floating.layers if layer.open for p in layer.panels]
        cut = [text for key, text in cut_texts([*ui.panels, *popovers]) if key != "cut"]
        assert not cut, name
        assert all(inside(p.rect, ui.window) for p in popovers), name
        assert popovers or name == "_widgets"
    assert len(drawn) > 90
    assert not [(char, weight) for char, weight in drawn if not fonts.has_glyph(char, weight)]


def test_a_menu_opened_while_a_number_is_typed_gets_the_keys():
    ui = pages(1600, 900)["_menu"]
    field = next(p for p in ui.panels if p.editor).editor
    text, row = field.text, ui._hot
    ui.keys([KeyPress("down")])
    assert ui._hot is not row and field.text == text
    ui.keys([KeyPress("escape")])
    assert not ui.floating.menu.open and field.panel.editor is field
    ui.keys([KeyPress("escape")])
    assert field.panel is None or field.panel.editor is None


def test_messages_stand_over_the_middle_of_the_bars():
    ui = screen(1920, 1080)
    ui.toast("Saved")
    ui.refresh(1)
    message, options = ui.floating.toasts.panels[0].rect, next(p for p in ui.panels if p.name == "options").rect
    assert abs(message.centre[0] - options.centre[0]) <= 1 and message.bottom < options.y


def test_the_mock_up_works():
    """A click on the panel button hides the inspector, one on a force changes its sliders."""
    ui = screen(1920, 1080)

    def click(x, y):
        for left in (True, False):
            ui.pointer(PointerState(x, y, left=left))
        ui.refresh(0)
    click(*ui.find("force.kind").option_centre(3))
    assert ui.find("force.depth") and ui.find("force.size")
    click(*ui.find("inspector").centre())
    assert not next(p for p in ui.panels if p.name == "inspector").visible


def test_lay_over_blends_premultiplied_colour():
    ui = Ui(1600, 900)
    ui.panels += main_screen(ui, Sample())
    ui.refresh(0)
    dirty = ui.take_dirty()
    black = lay_over(np.zeros((900, 1600, 3), np.uint8), ui, dirty, glass=False)
    assert np.array_equal(black, dirty[0].pixels[..., :3])
