"""
The UI kit (particle_mesh/ui/kit) without a window or a GPU: what it may import, its drawing, its widgets and the layout
of the sample screen (ui_sample.py). Pointer and keyboard are in test_ui_kit_input.py.

Runs without the shared set-up as well:  python -m pytest tests/test_ui_kit.py --noconftest -p no:cacheprovider
"""
import ast
import glob
import itertools
import math
import os
import sys
from types import SimpleNamespace

import numpy as np
import pytest

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PM_DIR)

from particle_mesh.number_text import format_number, parse_number
from particle_mesh.ui.kit import fonts, icons, painter, popovers
from particle_mesh.ui.kit import surface as surface_module
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.layout import Column, Rect, Row
from particle_mesh.ui.kit.model import SimpleAction, SimpleValue
from particle_mesh.ui.kit.painter import Painter, premultiplied
from particle_mesh.ui.kit.panel import Panel
from particle_mesh.ui.kit.surface import Surface
from particle_mesh.ui.kit.widgets.base import Ctx
from particle_mesh.ui.kit.widgets.buttons import Button, IconButton, SectionHeader, Toggle, ToolButton
from particle_mesh.ui.kit.widgets.choices import IconTiles, Segmented, Swatches
from particle_mesh.ui.kit.widgets.readouts import ColorBar, Divider, Glyph, Keycaps, Meter, Sparkline
from particle_mesh.ui.kit.widgets.sliders import Dial, InlineSlider, Slider
from particle_mesh.ui.kit.widgets.text import Text

KIT_DIR = os.path.join(PM_DIR, "particle_mesh", "ui", "kit")


def blank(h=60, w=80):
    return np.zeros((h, w, 4), np.uint8)


@pytest.fixture
def fallback_font():
    fonts.use_fallback(True)
    yield
    fonts.use_fallback(False)


# ---- what the kit may use


def test_no_line_is_longer_than_120_characters():
    """Ruff knows the limit, but the project does not switch that check on."""
    paths = [os.path.join(root, f) for root, _, files in os.walk(KIT_DIR) for f in files if f.endswith(".py")]
    tests = os.path.dirname(os.path.abspath(__file__))
    paths += [os.path.join(tests, f) for f in os.listdir(tests) if f.startswith("test_ui_kit")]
    for path in paths:
        with open(path, encoding="utf-8") as file:
            assert not [i for i, line in enumerate(file, 1) if len(line.rstrip("\n")) > 120], path


def test_imports_only_numpy_pillow_and_itself():
    """And the module for numbers, which needs nothing but the standard library."""
    allowed = {"numpy", "PIL"} | set(sys.stdlib_module_names)
    files = glob.glob(os.path.join(KIT_DIR, "**", "*.py"), recursive=True)
    assert len(files) > 5
    for path in files:
        for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                assert name.split(".")[0] in allowed or name == "particle_mesh.number_text" \
                    or name.startswith("particle_mesh.ui.kit"), f"{path}: {name}"


# ---- drawing


@pytest.mark.parametrize("w,h,r,stroke", [(90, 70, 14.5, 0), (90, 40, 9.6, 1.3), (33, 90, 24.5, 0), (120, 8, 4, 0)])
def test_stretched_masks_equal_the_exact_ones(w, h, r, stroke):
    r = min(r, w / 2, h / 2)
    distance = painter._round_box_distance(w, h, r)
    exact = np.clip(.5 - distance, 0, 1) - (np.clip(.5 - distance - stroke, 0, 1) if stroke else 0)
    assert np.array_equal(painter.round_rect_mask(w, h, r, stroke), (exact * 255 + .5).astype(np.uint8))


def test_shadow_stays_outside_the_card():
    shadow = painter.shadow_mask(200, 90, 14, 28)
    assert shadow.shape == (90 + 56, 200 + 56)
    assert not shadow[28 + 20:28 + 70, 28 + 1:28 + 199].any() and shadow[-26:, 100].max() > 40
    assert not shadow[0].any() and not shadow[:, 0].any() and not shadow[-1].any()


def test_an_outline_equals_its_full_mask():
    a, b = blank(), blank()
    Painter(a).stroke(3, 4, 70, 50, T.HAIRLINE, 9.5, 1.4)
    Painter(b).mask(3, 4, painter.round_rect_mask(70, 50, 9.5, 1.4), T.HAIRLINE)
    assert np.array_equal(a, b) and a.any()


def test_nested_clips():
    image = blank()
    p = Painter(image, clip=(0, 0, 40, 60))
    with p.clipped((10, 10, 80, 30)):
        with p.clipped((0, 20, 80, 60)):
            p.fill(0, 0, 80, 60, T.ACCENT)
        assert p.clip == (10, 10, 40, 30)
    ys, xs = np.nonzero(image[..., 3])
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (10, 39, 20, 29)


def test_blending_rounds_as_the_plain_formula():
    """The painter blends packed pixels, two channels at a time."""
    rng = np.random.default_rng(1)
    coverage = rng.integers(0, 256, (150, 256), np.uint8)
    alpha = rng.integers(0, 256, (150, 256, 1))
    before = np.concatenate((rng.integers(0, 256, (150, 256, 3)) * alpha // 255, alpha), 2).astype(np.uint8)
    for color in (T.FILL_1, T.ACCENT, T.SHADE, T.TEXT, T.Color(255, 255, 255, 1.0)):
        image = before.copy()
        Painter(image).mask(0, 0, coverage, color)
        ink = (coverage[..., None].astype(int) * premultiplied(color) + 127) // 255
        assert np.array_equal(image, ink + (before * (255 - ink[..., 3:]) + 127) // 255)


def test_drawing_stays_premultiplied():
    """No colour channel may exceed the alpha channel, or the picture under it would be brightened wrongly."""
    image = blank()
    p = Painter(image)
    p.fill(5, 5, 60, 40, T.SURFACE, 9)
    p.gradient(8, 8, 50, 10, np.array([[0, 0, 0], [255, 255, 255]], np.uint8), 4)
    p.circle(30.3, 30.7, 8.2, T.KNOB)
    p.graph(6, 20, 60, 20, np.array([0, .5, 1, .2]), T.OK, 2, .2)
    p.polyline([(2, 2), (40, 50), (70, 20)], T.WARN, 2.5)
    p.text(10, 30, "Strength", ("semibold", 14), T.TEXT)
    assert (image[..., :3].max(-1).astype(int) <= image[..., 3].astype(int) + 1).all()


def test_every_icon_draws_inside_its_square():
    for name in icons.ICONS:
        mask = icons.icon_mask(name, 48)
        assert mask.max() == 255, name
        assert not (mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()), f"{name} is cut"


# ---- fonts and text


def test_text_is_cut_with_dots_only_when_it_must():
    font = ("regular", 23)
    full = fonts.text_mask("Polytropic", *font)[1]
    assert fonts.fit("Polytropic", *font, full) == "Polytropic"
    cut = fonts.fit("Polytropic", *font, full - 1)
    assert cut.startswith("Pol") and cut.endswith("...") and fonts.text_mask(cut, *font)[1] <= full - 1
    lines = fonts.wrap("Smooths the pull at very short range", "label", 90)
    assert len(lines) > 1 and " ".join(lines) == "Smooths the pull at very short range"
    assert max(fonts.text_width(line, "label") for line in lines) <= 90
    assert fonts.fit("Polytropic", *font, 3) == ""              # no room even for the dots


@pytest.mark.parametrize("scale", [None, 1.0, 1.75])
def test_a_word_longer_than_the_line_is_broken(scale):
    path = "C:/Users/Someone/Pictures/2026-12-27_a_galaxy_with_a_very_long_name.png"
    for before in ("", "Saved to "):
        lines = fonts.wrap(f"{before}{path} now", "body", 120, scale)
        assert max(fonts.text_width(line, "body", scale) for line in lines) <= 120
        assert "".join(lines).replace(" ", "") == f"{before}{path} now".replace(" ", "")
        assert lines[0] == before.strip() or not before
    assert fonts.wrap("WW i", "body", 5) == ["W", "W", "i"]     # one character at least


def test_glyph_check_knows_the_fallback_font(fallback_font):
    assert fonts.has_glyph("a", "regular") and fonts.has_glyph(" ", "semibold")
    assert not fonts.has_glyph("\u4e2d", "regular")


def luminance(rgb):
    c = np.asarray(rgb, float) / 255
    c = np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)
    return float(c @ [.2126, .7152, .0722])


def contrast(text, layers, canvas):
    background = [canvas] * 3
    for color in layers:
        background = [c * color.a + b * (1 - color.a) for c, b in zip(color[:3], background, strict=True)]
    dark, light = sorted((luminance(text[:3]), luminance(background)))
    return (light + .05) / (dark + .05)


READABLE = [
    *itertools.product((T.TEXT, T.TEXT_2, T.TEXT_3), ((T.SURFACE,), (T.SURFACE_SOLID,), (T.POPOVER,))),
    (T.TEXT_2, (T.SURFACE, T.FILL_1)), (T.TEXT, (T.SURFACE, T.FILL_1, T.FILL_2)),
    (T.TEXT, (T.SURFACE, T.FILL_1, T.FILL_3)), (T.TEXT_2, (T.SURFACE, T.FILL_2)), (T.TEXT_2, (T.POPOVER, T.FILL_2)),
    (T.ACCENT_TEXT, (T.SURFACE, T.ACCENT_SOFT)), (T.ON_ACCENT, (T.ACCENT,)), (T.ON_ACCENT, (T.ACCENT_PRESSED,)),
    (T.TEXT, (T.SURFACE, T.FILL_3)), (T.TEXT, (T.SURFACE, T.ACCENT_SOFT_HOVER)), (T.TEXT, (T.POPOVER, T.FILL_3)),
    (T.TEXT, (T.FIELD,)), (T.WARN, (T.POPOVER,)), (T.DANGER, (T.POPOVER,)),
]


@pytest.mark.parametrize("canvas", [0, 255])
def test_text_contrast_over_the_worst_canvas(canvas):
    for text, layers in READABLE:
        assert contrast(text, layers, canvas) >= 4.5, (text, layers, contrast(text, layers, canvas))
    for layers in ((T.SURFACE,), (T.POPOVER,), (T.SURFACE, T.FILL_1)):
        assert contrast(T.TEXT_OFF, layers, canvas) >= 3, (layers, contrast(T.TEXT_OFF, layers, canvas))
    assert contrast(T.TEXT_3, (T.SURFACE, T.FILL_1, T.FILL_1), canvas) >= 3     # the active one of a row that is off


@pytest.mark.parametrize("flag", ["hover", "pressed"])
@pytest.mark.parametrize("active", [False, True])
def test_small_text_on_a_lit_ground_is_white(active, flag, monkeypatch):
    """The key of a tool and the shortcut of a menu row: greys are too dark there over a white picture."""
    action = SimpleAction("a", "Galaxy", icon="disk", shortcut="1", active_when=lambda: active)
    drawn, real = {}, Painter.text

    def text(self, x, cy, text, font, color, align="l"):
        drawn[text] = color
        return real(self, x, cy, text, font, color, align)
    monkeypatch.setattr(Painter, "text", text)
    for widget in (ToolButton("t", Rect(4, 4, 44, 44), action),
                   popovers.MenuRow("m", Rect(4, 4, 160, 32), action, action.run, (False, False))):
        widget.hover = True
        setattr(widget, flag, True)
        widget.draw(Ctx(Painter(blank(60, 170)), 1.0, 0, 0))
        assert drawn.pop("1") == T.TEXT


# ---- layout


def test_columns_and_rows_hand_out_rectangles():
    column = Column(Rect(10, 20, 100, 200), gap=4)
    assert column.take(30) == (10, 20, 100, 30) and column.take(10, gap=0) == (10, 54, 100, 10)
    assert column.y == 64
    row = Row(Rect(0, 0, 200, 40), gap=8)
    assert row.take(50, 20) == (0, 10, 50, 20) and row.rest() == (58, 0, 142, 40)


def test_rectangle_helpers():
    r = Rect(10, 20, 100, 50)
    assert r.inset(5) == (15, 25, 90, 40) and r.inset(-2, 0) == (8, 20, 104, 50)
    assert r.split_left(30, 10) == ((10, 20, 30, 50), (50, 20, 60, 50))
    assert r.split_right(30, 10) == ((80, 20, 30, 50), (10, 20, 60, 50))
    assert r.split_top(10) == ((10, 20, 100, 10), (10, 30, 100, 40))
    assert Rect(-5, 90, 20, 20).fitted(Rect(0, 0, 100, 100)) == (0, 80, 20, 20)


# ---- widgets: a repaint of one equals painting everything

RAMP = np.stack([np.linspace(0, 255, 32)] * 3, 1).astype(np.uint8)


def value(**kwargs):
    return SimpleValue(**{"label": "Softening", "value": 1.5, "low": .1, "high": 10, "unit": "cells"} | kwargs)


def options(count, active=1, **kwargs):
    """Actions of which one is active; running another one changes that."""
    chosen = [active]
    names = ("None", "Isothermal", "Polytropic", "Bounce", "Free")
    return [SimpleAction(f"o{i}", names[i], icon="gravity", command=lambda i=i: chosen.__setitem__(0, i),
                         active_when=lambda i=i: chosen[0] == i, **kwargs) for i in range(count)]


def switch(**kwargs):
    """An action that is on or off."""
    on = [False]
    return SimpleAction(**{"id": "s", "label": "Auto exposure", "icon": "panel", "shortcut": "3",
                           "command": lambda: on.__setitem__(0, not on[0]), "active_when": lambda: on[0]} | kwargs)


OFF = {"enabled_when": lambda: False}
SAMPLES = {
    "slider": lambda r: Slider("w", r._replace(h=44), value()),
    "slider across zero": lambda r: Slider("w", r._replace(h=44), value(low=-4, high=4, value=1, default=0)),
    "slider, off": lambda r: Slider("w", r._replace(h=44), value(), enabled=lambda: False),
    "inline slider": lambda r: InlineSlider("w", r, value(label="Size"), 56),
    "dial": lambda r: Dial("w", r._replace(w=48, h=48), value(label="Direction", low=0, high=360, value=250)),
    "button": lambda r: Button("w", r, switch(), trailing="chevron"),
    "main button": lambda r: Button("w", r, switch(), primary=True),
    "button, off": lambda r: Button("w", r, switch(**OFF)),
    "icon button": lambda r: IconButton("w", r._replace(w=36, h=36), switch()),
    "round icon button": lambda r: IconButton("w", r._replace(w=36, h=36), switch(), primary=True),
    "tool button": lambda r: ToolButton("w", r._replace(w=44, h=44), switch()),
    "toggle": lambda r: Toggle("w", r, switch()),
    "section header": lambda r: SectionHeader("w", r, "Uniform field", "Off"),
    "segments": lambda r: Segmented("w", r, options(3)),
    "tiles": lambda r: IconTiles("w", r._replace(h=62), options(3)),
    "swatches": lambda r: Swatches("w", r._replace(h=Swatches.height(5)), options(5), [RAMP] * 5),
    "colour bar": lambda r: ColorBar("w", r._replace(h=44), RAMP, "Particles",
                                     [(0, "0"), (.5, "10"), (1, "87")], "log"),
    "meter": lambda r: Meter("w", r._replace(h=4), .95),
    "sparkline": lambda r: Sparkline("w", r, lambda: [3, 5, 2, 8, 6, 6, 1], 0, 10),
    "text": lambda r: Text("w", r, "Too long a text for this place by far, whatever the font", "label"),
    "keys": lambda r: Keycaps("w", r, "Ctrl+Shift+Z, U"),
    "divider": lambda r: Divider("w", r._replace(h=1)),
    "icon": lambda r: Glyph("w", r._replace(w=24, h=24), "eye"),
}


def card_with(make, scale):
    """A small card with the widget between two others, on its surface."""
    middle = make(Rect(12, 30, 156, 32))
    surface = Surface("cards", round(236 * scale), round(196 * scale), scale)
    surface.panels = [Panel("p", Rect(28, 28, 180, 140), [
        Text("above", Rect(12, 12, 156, 16), "Above it"), middle,
        Text("below", Rect(12, middle.rect.bottom + 2, 156, 18), "Below it")])]
    surface.settle()
    return surface, middle


def painted_whole(surface):
    """What the image would be if everything was painted now."""
    before = surface.pixels.copy()
    surface.panels[0].stale = True
    surface.settle()
    whole = surface.pixels.copy()
    surface.pixels[...] = before
    return whole


@pytest.mark.parametrize("scale", [1.0, 1.46, 1.75])
@pytest.mark.parametrize("name", SAMPLES)
def test_a_repaint_equals_painting_everything(name, scale):
    surface, widget = card_with(SAMPLES[name], scale)
    plain = surface.pixels.copy()
    for flags in ("hover", "hover pressed", "focused", ""):
        for flag in ("hover", "pressed", "focused"):
            setattr(widget, flag, flag in flags)
        if isinstance(widget, Swatches | Segmented):
            widget.part = 2 if "hover" in flags else -1
        surface.panels[0].redraw(widget)
        assert np.array_equal(surface.pixels, painted_whole(surface)), flags
    assert np.array_equal(surface.pixels, plain)
    action = getattr(widget, "action", None)
    if action:                                              # and switched on
        action.run()
        surface.panels[0].refresh()
        assert np.array_equal(surface.pixels, painted_whole(surface))


@pytest.mark.parametrize("name", ["segments", "tiles", "swatches"])
def test_a_choice_repaints_only_the_options_that_changed(name):
    surface, widget = card_with(SAMPLES[name], 1.75)
    panel = surface.panels[0]
    panel.dirty = []

    def repainted():
        """How many pieces; the picture must be the same as with everything painted."""
        panel.refresh()
        pieces, panel.dirty = len(panel.dirty), []
        assert np.array_equal(surface.pixels, painted_whole(surface))
        return pieces
    for hover, part, pieces in ((True, 0, 1), (True, 2, 2), (True, 2, 0), (True, -1, 1), (False, -1, 0)):
        widget.hover, widget.part = hover, part
        assert repainted() == pieces
    widget.options[2].run()
    assert repainted() == (2 if name == "swatches" else 1)      # the ground of the active one moves across the others
    widget.focused = True
    assert repainted() == 1


@pytest.mark.parametrize("name", [n for n, make in SAMPLES.items() if make(Rect(0, 0, 160, 32)).interactive
                                  and "off" not in n])
def test_every_state_looks_different(name):
    surface, widget = card_with(SAMPLES[name], 1.75)
    seen = [surface.pixels.copy()]
    for flags in ((True, False, False), (True, True, False), (False, False, True)):
        widget.hover, widget.pressed, widget.focused = flags
        if isinstance(widget, Swatches | Segmented):
            widget.part = 2
        surface.panels[0].refresh()
        seen.append(surface.pixels.copy())
    for a, b in itertools.combinations(seen, 2):
        if name not in ("section header", "toggle", "segments", "tiles", "swatches", "dial"):
            assert not np.array_equal(a, b)
    assert not np.array_equal(seen[0], seen[1]) and not np.array_equal(seen[0], seen[3])


def test_a_hover_changes_little_more_than_the_widget():
    surface, widget = card_with(SAMPLES["slider"], 1.75)
    surface.take()
    widget.hover = True
    surface.panels[0].refresh()
    dirty, = surface.take()
    h, w = dirty.pixels.shape[:2]
    assert w <= (widget.rect.w + 2 * T.REACH) * 1.75 + 2 and h <= (widget.rect.h + 2 * T.REACH) * 1.75 + 2
    assert dirty.pixels.flags.c_contiguous and dirty.pixels.dtype == np.uint8
    assert surface.take() == []


def test_a_change_from_outside_shows_up_in_refresh():
    v = value()
    surface, widget = card_with(lambda r: Slider("w", r._replace(h=44), v), 1.0)
    surface.take()
    surface.panels[0].refresh()
    assert surface.take() == []
    v.set(7)
    surface.panels[0].refresh()
    assert len(surface.take()) == 1 and np.array_equal(surface.pixels, painted_whole(surface))


@pytest.mark.parametrize("scale", [1.0, 1.46, 1.75])
@pytest.mark.parametrize("name", ["slider", "slider across zero", "slider, off", "inline slider"])
def test_a_drag_repaints_the_knob_and_the_number_only(name, scale):
    surface, widget = card_with(SAMPLES[name], scale)
    surface.take()
    widget.pressed = True
    surface.panels[0].refresh()
    whole = sum(dirty.pixels.size for dirty in surface.take())
    for unit in (.5, .51, .515, .2, .999, 1.0, 0.0, .3):
        widget.value.set(widget.value.from_unit(unit))
        surface.panels[0].refresh()
        painted = sum(dirty.pixels.size for dirty in surface.take())
        assert np.array_equal(surface.pixels, painted_whole(surface)), unit
        surface.take()
        if unit in (.51, .515) and name != "inline slider":
            assert 0 < painted < .6 * whole


def test_a_new_colour_ramp_shows_up_whatever_else_is_painted():
    """Also if the same array is filled anew, or if a neighbour is repainted first and reaches into the bar."""
    ramp, title = RAMP.copy(), ["Above it"]
    surface = Surface("cards", 240, 140, 1.0)
    surface.panels = [Panel("p", Rect(28, 28, 180, 80), [
        Text("above", Rect(12, 8, 80, 16), lambda: title[0]),
        ColorBar("bar", Rect(12, 26, 156, 44), lambda: ramp.copy(), "Particles", [(0, "0")])])]
    surface.settle()
    surface.take()
    surface.panels[0].refresh()
    assert surface.take() == []
    ramp[:], title[0] = ramp[::-1].copy(), "Above"
    surface.panels[0].refresh()
    assert np.array_equal(surface.pixels, painted_whole(surface))


@pytest.mark.parametrize("make", [
    lambda v: Slider("w", Rect(12, 30, 100, 44), v), lambda v: InlineSlider("w", Rect(12, 30, 156, 32), v, 40)])
def test_a_number_that_is_too_wide_is_cut(make):
    surface, widget = card_with(lambda r: make(value(unit="thousand cells per second")), 1.0)
    assert widget.cut and widget.cut[0].startswith("1.5 thousand")


def test_cut_text_is_known_and_becomes_the_tooltip():
    _, widget = card_with(SAMPLES["text"], 1.0)
    assert widget.tip().title.endswith("whatever the font")
    _, widget = card_with(lambda r: Text("w", r, "Short"), 1.0)
    assert widget.tip() is None


# ---- cards on a surface


def two_cards(scale=1.5):
    surface = Surface("cards", 400, 330, scale)
    surface.panels = [Panel("a", Rect(20, 20, 200, 60), [Text("t", Rect(8, 8, 80, 20), "First")]),
                      Panel("b", Rect(20, 92, 200, 100), [Text("t", Rect(8, 8, 80, 20), "Second")])]
    surface.settle()
    return surface


def test_no_shadow_lies_on_a_neighbouring_card():
    surface = two_cards()
    plain = np.array([round(v * T.SURFACE.a) for v in T.SURFACE[:3]] + [round(255 * T.SURFACE.a)])
    top_of_b = surface.pixels[round(96 * 1.5), 150:300]     # 12 px under a, whose shadow reaches 28
    assert np.abs(top_of_b.astype(int) - plain).max() <= 1
    assert surface.pixels[round(86 * 1.5), 200, 3] > 60     # between them there is one


def test_showing_and_hiding_a_card_is_exact_and_local():
    surface = two_cards()
    both = surface.pixels.copy()
    surface.take()
    a, b = surface.panels
    b.visible = False
    surface.settle()
    alone = Surface("cards", 400, 330, 1.5)
    alone.panels = [Panel("a", a.rect, [Text("t", Rect(8, 8, 80, 20), "First")])]
    alone.settle()
    assert np.array_equal(surface.pixels, alone.pixels)
    assert len(surface.take()) == 1
    b.visible = True
    surface.settle()
    assert np.array_equal(surface.pixels, both)


def test_a_change_just_before_a_card_is_hidden_is_told():
    """While the card that comes in its place is still being painted, the image shows the old one as it is now."""
    surface = Surface("cards", 260, 170, 1.0)
    old = Panel("old", Rect(20, 20, 180, 80), [Slider("s", Rect(16, 20, 148, 44), value())])
    new = Panel("new", Rect(20, 20, 180, 100), [Text("t", Rect(8, 8, 80, 20), "Instead")])
    new.visible, surface.panels = False, [old, new]
    surface.settle()
    surface.take()
    plane = surface.pixels.copy()
    old.get("s").hover = True
    old.refresh()
    old.visible, new.visible = False, True
    assert not surface.settle(-1.0)
    for budget in (0, math.inf):
        for _, x, y, pixels, _, *_ in surface.take():
            plane[y:y + pixels.shape[0], x:x + pixels.shape[1]] = pixels
        assert np.array_equal(plane, surface.pixels)
        surface.settle(budget)
    assert not old.dirty


def test_something_is_painted_in_every_frame_of_a_slow_computer():
    """Or a card that is new would never come while other programs are busy. Without any budget it has to wait."""
    surface = Surface("cards", 260, 170, 1.0)
    lines = [Text(str(i), Rect(8, 8 + 12 * i, 80, 12), "Words") for i in range(5)]
    surface.panels = [Panel("new", Rect(20, 20, 180, 100), lines)]
    assert not any(surface.settle(0.0) for _ in range(20))
    calls = next(i for i in range(20) if surface.settle(1e-12))
    assert calls >= 4 and surface.take()


def test_the_hand_over_waits_for_the_frame_after_the_last_piece(monkeypatch):
    """It takes time as well. So does giving the widgets their places, which counts from the start."""
    surface, now = Surface("cards", 260, 170, 1.0), [0.0]
    surface.panels = [Panel("new", Rect(20, 20, 180, 100), [Text("t", Rect(8, 8, 80, 20), "Words")])]
    surface.settle()
    surface.take()
    compose, lay_out, placed = surface._compose, surface.lay_out, []

    def taking(seconds, work):
        return lambda *args: (work(*args), now.__setitem__(0, now[0] + seconds))[0]
    monkeypatch.setattr(surface_module, "time", SimpleNamespace(perf_counter=lambda: now[0]))
    monkeypatch.setattr(surface, "_compose", taking(2.0, compose))
    surface.panels[0].stale = True
    assert not surface.settle(1.0) and not surface._unlaid and not surface.take() and not surface.told
    assert surface.settle(1.0) and surface.take()[0].together and surface.told
    monkeypatch.setattr(surface, "lay_out", taking(2.0, lay_out))
    monkeypatch.setattr(surface.panels[0], "paint_some", lambda deadline, least: placed.append(deadline - now[0]))
    surface.settle(1.0)
    assert placed == [-1.0]


def crossing_cards():
    surface = Surface("cards", 260, 170, 1.0)
    surface.panels = [Panel("low", Rect(20, 20, 180, 80), [Slider("s", Rect(16, 20, 148, 44), value())]),
                      Panel("high", Rect(110, 50, 120, 90), [Text("t", Rect(8, 8, 80, 20), "Over it")])]
    surface.settle()
    surface.take()
    return surface


def test_cards_may_lie_over_one_another():
    """The upper one hides the lower one, and what is repainted below stays below."""
    surface = crossing_cards()
    assert (surface.pixels[..., :3].max(-1).astype(int) <= surface.pixels[..., 3].astype(int) + 1).all()
    assert np.array_equal(surface.pixels[90, 190], surface.pixels[130, 220])        # as beside the lower card
    plane, slider = surface.pixels.copy(), surface.panels[0].get("s")
    slider.hover = True
    slider.value.set(8)
    surface.panels[0].refresh()
    for _, x, y, pixels, _, *_ in surface.take():
        plane[y:y + pixels.shape[0], x:x + pixels.shape[1]] = pixels
    assert np.array_equal(plane, surface.pixels) and np.array_equal(plane, painted_whole(surface))


def test_another_order_of_the_cards_shows():
    surface = crossing_cards()
    before = surface.pixels.copy()
    surface.panels.reverse()
    surface.settle()
    assert surface.take() and not np.array_equal(surface.pixels, before)
    assert np.array_equal(surface.pixels, painted_whole(surface))


@pytest.mark.parametrize("gone", ["hidden", "removed"])
def test_a_card_that_is_gone_paints_nothing(gone):
    surface = crossing_cards()
    low = surface.panels[0]
    if gone == "hidden":
        low.visible = False
    else:
        surface.panels.remove(low)
    surface.settle()
    before = surface.pixels.copy()
    low.get("s").hover = True
    low.redraw(low.get("s"))
    assert np.array_equal(surface.pixels, before) and not low.dirty


def test_a_card_can_be_placed_elsewhere():
    surface = crossing_cards()
    low, high = surface.panels
    low.place(Rect(5, 5, 100, 80))
    surface.settle()
    assert low.box == (5, 5, 105, 85) and np.array_equal(surface.pixels, painted_whole(surface))
    fitted = Panel("p", Rect(0, 0, 100, 50), [Text("t", Rect(0, 0, 90, 70), "")], fit=True, foot=10)
    assert fitted.rect.h == 50
    fitted.place(Rect(10, 0, 100, 200))
    assert fitted.rect == (10, 0, 100, 80)


def test_a_card_that_reaches_over_the_edge_is_cut():
    surface = Surface("cards", 200, 100, 1.0)
    surface.panels = [Panel("p", Rect(-30, 60, 300, 90), [Slider("s", Rect(16, 10, 268, 44), value())])]
    surface.settle()
    surface.panels[0].get("s").hover = True
    surface.panels[0].refresh()
    assert np.array_equal(surface.pixels, painted_whole(surface))


def test_two_widgets_with_one_key_are_refused():
    with pytest.raises(ValueError, match="'t'"):
        Panel("p", Rect(0, 0, 50, 50), [Text("t", Rect(0, 0, 9, 9), ""), Text("t", Rect(0, 0, 9, 9), "")])


# ---- numbers


def test_numbers_as_typed_and_as_shown():
    for text, number in {"1.5k": 1500, "1,5": 1.5, "-.5": -.5, "2e3": 2000, "3 M": 3e6, "200 px": 200, "+7": 7,
                         "1K": 1000, "": None, "abc": None, "1.2.3": None, "1,000.5": None, "5 cm": None, "-": None,
                         "1e999": None}.items():
        assert parse_number(text, "px") == number, text
    for text, unit, number in (("5 km", "km", 5), ("5kkm", "km", 5000), ("3 M", "km", 3e6), ("0.5 1/s", "1/s", .5)):
        assert parse_number(text, unit) == number, text         # units that begin like a suffix, or with a digit
    for number, text in {.64: "0.64", 8192: "8192", 81920: "81.9 k", 1.5e6: "1.5 M", 0: "0", -3000: "-3000",
                         999.6: "1000",
                         12: "12", 100e6: "100 M", 1.5e9: "1.5 G", .012345: "0.0123", 99.96: "100"}.items():
        assert format_number(number) == text


def test_slider_scales_reach_both_ends_exactly():
    v = SimpleValue("Range", 8192, 1, 8192, log=True)
    assert (v.from_unit(0), v.from_unit(1), v.from_unit(-1)) == (1, 8192, 1)
    assert v.to_unit(v.from_unit(.3)) == pytest.approx(.3) and v.zero is None
    v = SimpleValue("Exposure", 0, -4, 4)
    assert v.zero == .5 and v.default == 0
    v.set(99)
    assert v.get() == 4
