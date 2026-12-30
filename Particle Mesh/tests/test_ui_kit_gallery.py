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
sys.path[:0] = [PM_DIR, os.path.join(PM_DIR, "tools")]

from particle_mesh.ui.kit import fonts
from particle_mesh.ui.kit.events import KeyPress
from particle_mesh.ui.kit.icons import icon_mask
from particle_mesh.ui.kit.ui import Ui
from particle_mesh.ui.tools import TOOLS
from ui_gallery import pages
from ui_sample import Sample, lay_over, main_screen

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


@pytest.mark.parametrize("height", range(1408, 1441, 4))
def test_a_card_as_high_as_its_widgets_does_not_scroll(height):
    """Whatever the rounding of its edges."""
    inspector = next(p for p in screen(2560, height).panels if p.name == "inspector")
    assert inspector.rect.h == inspector.extent and inspector.scroll_limit == 0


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


def test_no_two_tools_look_alike():
    """At the smallest size they have, a quarter of what is drawn of any two is not the same."""
    masks = {tool.icon: icon_mask(tool.icon, 24).astype(float) for tool in TOOLS.values()}
    assert len(masks) == len(TOOLS)
    for one, other in itertools.combinations(masks, 2):
        a, b = masks[one], masks[other]
        assert abs(a - b).sum() >= 0.25 * np.maximum(a, b).sum(), (one, other)


def test_lay_over_blends_premultiplied_colour():
    ui = Ui(1600, 900)
    ui.panels += main_screen(ui, Sample())
    ui.refresh(0)
    dirty = ui.take_dirty()
    black = lay_over(np.zeros((900, 1600, 3), np.uint8), ui, dirty, glass=False)
    assert np.array_equal(black, dirty[0].pixels[..., :3])
