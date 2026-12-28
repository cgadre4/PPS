"""The palettes: a lighter colour always means more, whichever is chosen."""
import numpy as np
import pytest
import torch

from particle_mesh.render.palettes import (
    CYCLIC,
    DIVERGING,
    PALETTES,
    SIGNED_HUES,
    SIZE,
    Palette,
    Palettes,
    lightness,
    luminance,
)
from support import DEVICE


@pytest.mark.parametrize("palette", PALETTES, ids=[palette.name for palette in PALETTES])
def test_lightness_rises_from_end_to_end(palette):
    steps = np.diff(lightness(palette.ramp))
    assert palette.ramp.shape == (SIZE, 3) and palette.ramp.dtype == np.uint8 and not palette.signed
    assert steps.min() > 0.0 and steps.max() < 4 * steps.mean()         # and evenly: no step looks like an edge
    assert lightness(palette.ramp[0]) < 6.0 and lightness(palette.ramp[-1]) >= 95.0


def test_the_diverging_ramp_means_the_same_on_both_sides():
    light = lightness(DIVERGING.ramp)
    assert DIVERGING.signed and abs(light - light[::-1]).max() < 2.0
    assert light.argmin() in (SIZE // 2 - 1, SIZE // 2) and light.min() < 5.0
    below, above = DIVERGING.ramp[SIZE // 4].astype(int), DIVERGING.ramp[-SIZE // 4].astype(int)
    assert below[2] > below[0] + 50 and above[0] > above[2] + 50        # blue, orange


def test_the_cyclic_ramp_has_no_beginning():
    around = np.concatenate((CYCLIC.ramp, CYCLIC.ramp[:1])).astype(int)
    assert abs(np.diff(around, axis=0)).max() <= 5
    assert np.ptp(lightness(CYCLIC.ramp)) < 5.0         # no direction stands out


def test_the_hues_of_a_sign_are_equally_light():
    assert np.ptp(lightness(SIGNED_HUES.ramp)) < 6.0
    middle = SIGNED_HUES.ramp[127:129].astype(int)
    assert np.ptp(middle, axis=1).max() <= 4            # grey


def test_lightness_and_luminance_of_known_colours():
    known = np.array([[0, 0, 0], [255, 255, 255], [119, 119, 119], [255, 0, 0]], dtype=np.uint8)
    assert lightness(known) == pytest.approx([0.0, 100.0, 50.03, 53.24], abs=0.05)
    assert luminance(known) == pytest.approx([0.0, 1.0, 0.1845, 0.2126], abs=0.001)


def test_palettes_on_the_device():
    palettes = Palettes(DEVICE)
    assert palettes.names == [palette.name for palette in PALETTES] and len(palettes) == len(PALETTES)
    assert palettes.names[0] == "Ember"
    for palette, colors in zip(PALETTES, palettes.maps, strict=True):
        assert colors.dtype == torch.float32 and colors.device.type == DEVICE.type
        assert np.array_equal(colors.cpu().numpy(), palette.ramp)
    assert palettes.get(1) is palettes.maps[1]
    assert palettes.cycle(len(palettes) - 1) == 0 and palettes.cycle(0, -1) == len(palettes) - 1
    assert Palettes(DEVICE, [Palette("one", PALETTES[0].ramp)]).names == ["one"]
