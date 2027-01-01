"""The parameter table: scales, texts, and that every row belongs to something that exists."""
import dataclasses

import pytest

from particle_mesh.params import PARAMS, ParamSpec
from particle_mesh.ui.state import Controls
from particle_mesh.view_state import ViewState
from support import TEST_SETTINGS

EACH = pytest.mark.parametrize("spec", PARAMS.values(), ids=list(PARAMS))


@EACH
def test_the_scale_of_every_parameter(spec):
    assert spec.low <= spec.default <= spec.high and spec.scale in ("linear", "log")
    assert (spec.from_unit(0.0), spec.from_unit(1.0)) == (spec.low, spec.high)          # exactly
    assert (spec.to_unit(spec.low), spec.to_unit(spec.high)) == (0.0, 1.0)
    values = [spec.from_unit(k / 20) for k in range(21)]
    assert values == sorted(set(values))
    assert [spec.to_unit(value) for value in values] == pytest.approx([k / 20 for k in range(21)])
    assert (spec.clamp(spec.low - 1.0), spec.clamp(spec.high + 1.0), spec.clamp(spec.default)) == (
        spec.low, spec.high, spec.default)
    assert spec.label


def test_a_log_scale_has_equal_ratios():
    spec = ParamSpec("x", "engine", "x", "X", 0.01, 100.0, 1.0, scale="log")
    assert [spec.from_unit(t) for t in (0.25, 0.5, 0.75)] == pytest.approx([0.1, 1.0, 10.0])
    assert dataclasses.replace(spec, scale="linear").from_unit(0.5) == pytest.approx(50.005)


@pytest.mark.parametrize("value,text", [(0.64, "0.64"), (0.0, "0"), (-1.5, "-1.5"), (40.0, "40"), (999.4, "999"),
                                        (999.9, "1000"), (8191.0, "8191"), (9999.4, "9999"), (9999.6, "10 k"),
                                        (12345.0, "12.3 k"), (250000.0, "250 k"), (3.14159e6, "3.14 M")])
def test_texts(value, text):
    spec = ParamSpec("x", "engine", "x", "X", -1e9, 1e9, 0.0)
    assert spec.text(value) == text
    assert dataclasses.replace(spec, unit="px").text(value) == f"{text} px"


def test_the_top_end_can_have_a_word_of_its_own():
    spec = PARAMS["gravity_range"]
    assert spec.text(spec.high) == "Unlimited" and spec.text(8000.0) == "8000 units"
    assert spec.with_range(1.0, 500.0, 100.0).text(500.0) == "Unlimited"
    assert spec.parse("unlimited ") == spec.parse("Unlimited") == spec.high and PARAMS["friction"].parse("Unlimited") is None


@EACH
def test_what_a_slider_shows_can_be_typed(spec):
    for value in (spec.low, spec.default, spec.high, spec.from_unit(0.37)):
        assert spec.parse(spec.text(value)) == pytest.approx(value, rel=5e-3), spec.text(value)
    for value in (1000.0, 1234.0, 8191.0, 9999.0):      # every digit of these is shown, and none of them is a separator
        if spec.low <= value <= spec.high:
            assert spec.parse(spec.text(value)) == value
    assert spec.parse("much") is None and spec.parse("") is None
    assert spec.parse(f"{spec.high * 2:g}") == pytest.approx(spec.high * 2)         # whoever sets it clamps it
    assert (spec.zero is None) == (not spec.low < 0.0 < spec.high)
    assert spec.zero is None or spec.from_unit(spec.zero) == pytest.approx(0.0, abs=1e-12)


def test_every_parameter_starts_with_its_default(make_engine):
    """And has an attribute there: a typing error in the table would make a slider that moves nothing."""
    owners = {"engine": make_engine(0), "controls": Controls.from_settings(TEST_SETTINGS),
              "view": ViewState.from_settings(TEST_SETTINGS)}
    declared = {"engine": type(owners["engine"]).__annotations__, "controls": Controls.__annotations__,
                "view": ViewState.__annotations__}
    for spec in TEST_SETTINGS.params.values():
        assert spec.attribute in declared[spec.owner], spec.key
        assert getattr(owners[spec.owner], spec.attribute) == spec.default, spec.key
    assert len({(spec.owner, spec.attribute) for spec in PARAMS.values()}) == len(PARAMS)
