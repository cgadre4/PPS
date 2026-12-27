"""
The UI kit (particle_mesh/ui/kit) without a window or a GPU: what it may import, its drawing, its widgets and the layout
of the gallery's main screen. Pointer and keyboard are in test_ui_kit_input.py.

Runs without the shared set-up as well:  python -m pytest tests/test_ui_kit.py --noconftest -p no:cacheprovider
"""
import ast
import glob
import itertools
import os
import sys

import numpy as np
import pytest

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PM_DIR)

from particle_mesh.ui.kit import fonts, icons, painter
from particle_mesh.ui.kit import tokens as T
from particle_mesh.ui.kit.layout import Column, Rect, Row
from particle_mesh.ui.kit.painter import Painter

KIT_DIR = os.path.join(PM_DIR, "particle_mesh", "ui", "kit")


def blank(h=60, w=80):
    return np.zeros((h, w, 4), np.uint8)


@pytest.fixture
def fallback_font():
    fonts.use_fallback(True)
    yield
    fonts.use_fallback(False)


# ---- what the kit may use


def test_imports_only_numpy_pillow_and_itself():
    allowed = {"numpy", "PIL"} | set(sys.stdlib_module_names)
    files = glob.glob(os.path.join(KIT_DIR, "**", "*.py"), recursive=True)
    assert len(files) > 5
    for path in files:
        for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else \
                [node.module or ""] if isinstance(node, ast.ImportFrom) else []
            for name in names:
                assert name.split(".")[0] in allowed or name.startswith("particle_mesh.ui.kit"), f"{path}: {name}"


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


def test_nested_clips_and_blit():
    image = blank()
    p = Painter(image, clip=(0, 0, 40, 60))
    with p.clipped((10, 10, 80, 30)):
        with p.clipped((0, 20, 80, 60)):
            p.fill(0, 0, 80, 60, T.ACCENT)
        assert p.clip == (10, 10, 40, 30)
    ys, xs = np.nonzero(image[..., 3])
    assert (xs.min(), xs.max(), ys.min(), ys.max()) == (10, 39, 20, 29)
    copy = blank()
    Painter(copy).blit(-5, 3, image)
    assert np.array_equal(copy[3:, :-5], image[:-3, 5:])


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
    (T.TEXT, (T.FIELD,)), (T.WARN, (T.POPOVER,)), (T.DANGER, (T.POPOVER,)),
]


@pytest.mark.parametrize("canvas", [0, 255])
def test_text_contrast_over_the_worst_canvas(canvas):
    for text, layers in READABLE:
        assert contrast(text, layers, canvas) >= 4.5, (text, layers, contrast(text, layers, canvas))
    for layers in ((T.SURFACE,), (T.POPOVER,), (T.SURFACE, T.FILL_1)):
        assert contrast(T.TEXT_OFF, layers, canvas) >= 3, (layers, contrast(T.TEXT_OFF, layers, canvas))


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
    assert r.split_bottom(10) == ((10, 60, 100, 10), (10, 20, 100, 40))
    assert Rect(-5, 90, 20, 20).fitted(Rect(0, 0, 100, 100)) == (0, 80, 20, 20)
