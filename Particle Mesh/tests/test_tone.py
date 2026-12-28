"""From particle densities to colours: what a colour means, whatever the zoom and the size of the render cells."""
import pytest
import torch

from particle_mesh.render import tone as T
from particle_mesh.render.colormap import to_linear
from particle_mesh.render.palettes import Palettes
from support import DEVICE

PALETTES = Palettes(DEVICE)
EACH_PALETTE = pytest.mark.parametrize("palette", range(len(PALETTES)), ids=PALETTES.names)
SHARES = (1.0, 1.0 / 4.0, 1.0 / 16.0, 0.47 ** 2)        # multipliers 1, 2 and 4, and zoomed out


def luminance(light):
    """Of (..., 3) linear light."""
    return light @ torch.tensor([0.2126, 0.7152, 0.0722], device=light.device)


def unpack(image):
    """(..., 3) sRGB in 0..1 of packed colours."""
    return torch.stack([(image >> shift) & 0xFF for shift in (0, 8, 16)], dim=-1) / 255.0


def brightness(image):
    """Relative luminance of packed colours."""
    return luminance(to_linear(unpack(image)))


@pytest.mark.parametrize("share", SHARES[1:])
def test_a_large_cell_shows_the_mean_of_its_pixels(share):
    """Against dice: c particles, each of which falls into a given pixel with probability `share`."""
    colors, curve = PALETTES.get(0), T.tone(60.0)
    table = luminance(T.count_light(colors, curve, share, floor=0.0))
    plain = luminance(T.count_light(colors, curve, 1.0))
    torch.manual_seed(3)
    for count in (1, 2, 5, 20, int(T.MANY / share), int(40.0 / share)):
        in_a_pixel = torch.binomial(torch.full((400_000,), float(count), device=DEVICE), torch.tensor(share, device=DEVICE))
        mean = plain[in_a_pixel.long().clamp(max=len(plain) - 1)].mean()
        assert float(table[count]) == pytest.approx(float(mean), rel=0.02), count


@EACH_PALETTE
def test_a_lone_particle_can_be_seen(palette):
    """In a scene with dense places, where single particles are at their darkest."""
    for share, contrast in zip(SHARES, (3.0, 2.0, 2.0, 2.0), strict=True):
        table = T.count_table(PALETTES.get(palette), T.tone(300.0), share)
        assert brightness(table[:1]) == 0.0
        assert (float(brightness(table[1])) + 0.05) / 0.05 >= contrast, share


@pytest.mark.parametrize("contrast", [0.4, 1.0, 2.5])
@pytest.mark.parametrize("exposure", [-4.0, 0.0, 4.0])
@pytest.mark.parametrize("share", SHARES)
def test_more_is_never_darker(share, exposure, contrast):
    curve = T.tone(40.0, exposure, contrast)
    light = luminance(T.count_light(PALETTES.get(0), curve, share))
    assert light.isfinite().all() and light[0] == 0.0 and (light.diff() >= -2e-4).all()
    assert light[-1] > 0.9                              # the table ends where the ramp does
    densities = brightness(T.density_table(PALETTES.get(0), curve))
    assert densities[0] == 0.0 and (densities.diff() >= -1e-3).all() and densities[-1] > 0.9


def test_the_exposure_brightens_step_by_step():
    """Also where the ramp cannot end any lower."""
    counts = torch.arange(1.0, 6.0, device=DEVICE)
    light = [float(luminance(T._light(to_linear(PALETTES.get(0) / 255.0), T.tone(4.0, ev), counts)).sum())
             for ev in range(-4, 5)]
    assert all(b > 1.02 * a for a, b in zip(light, light[1:], strict=False))
    assert T.tone(8.0, 1.0) == T.Tone(4.0) and T.tone(0.0).top == T.MIN_TOP


def test_counts_and_densities_have_the_same_colours():
    colors, curve = PALETTES.get(0), T.tone(200.0, contrast=1.3)
    counts = torch.arange(0, 250, device=DEVICE, dtype=torch.int32)
    by_count = T.color_counts(counts.clone(), T.count_table(colors, curve, 1.0)).image()
    by_density = T.color_densities(counts.float(), T.density_table(colors, curve), curve.top).image()
    assert (unpack(by_count) - unpack(by_density)).abs().max() < 2.5 / 255.0
    assert by_count[0] == by_density[0] == -(1 << 24)           # opaque black


def test_below_one_the_light_fades_in_proportion():
    """So that a dot whose light is spread over several pixels is as bright as a whole."""
    curve = T.tone(100.0)
    u = torch.tensor([1.0, 0.5, 0.25, 0.0], device=DEVICE)
    light = luminance(T._light(to_linear(PALETTES.get(0) / 255.0), curve, u)).tolist()
    assert light == pytest.approx([light[0], light[0] / 2, light[0] / 4, 0.0])


def test_tables_have_a_longest():
    share = 1.0 / 16.0
    longest = T.count_light(PALETTES.get(0), T.within_table(T.tone(1e6), share), share)
    assert 0.9 * T.MAX_ENTRIES < len(longest) <= T.MAX_ENTRIES and luminance(longest[-1]) > 0.9     # the ramp fits in it
    assert len(T.count_table(PALETTES.get(0), T.tone(300.0), 1.0)) == 302


def test_a_coarse_picture_of_many_has_no_flat_floor():
    """Zoomed out or with large cells nearly every cell of a large scene holds a particle or two. If all of these were half
    as bright as a single one in a fine picture, thin and empty areas would be the same flat red."""
    colors, curve, share = PALETTES.get(0), T.tone(40.0), 1.0 / 16.0
    few, many = (luminance(T.count_light(colors, curve, share, T.floor(share, typical))) for typical in (0.001, 2.0))
    assert T.floor(share, 0.001) == T.FLOOR and T.floor(1.0, 0.5) == T.FLOOR and T.floor(share, 0.0) == T.FLOOR
    assert few[1] == few[3] and few[1] > 3 * many[1]                    # flat; and not
    assert many[4] > 3.5 * many[1] and torch.allclose(few[16:], many[16:], atol=1e-3)     # what is dense stays as it is
    # Rounded: a scene that loses a few particles needs no other table
    assert T.floor(share, 2.0) == T.floor(share, 2.01) == pytest.approx(T.FLOOR * share / 2.0, rel=0.03)


def test_the_ramp_is_darker_in_the_middle_of_dense_scenes():
    """By what the picture is like, not by the exposure slider. The slider for the contrast adds to it."""
    assert [T.tone(top).contrast for top in (4.0, 30.0, 300.0, 1e5)] == pytest.approx([1.0, 1.0, 1.6, 1.6])
    assert T.tone(300.0, 2.0).contrast == T.tone(300.0, -2.0).contrast == pytest.approx(1.6)
    assert T.tone(95.0, 0.0, 2.0).contrast == pytest.approx(2.6, abs=0.01)
