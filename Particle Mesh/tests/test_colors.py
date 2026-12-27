"""How counts and speeds become colours: the lookup table of the PM picture, and the reference for the N-body circles."""
import pytest
import torch

from particle_mesh.render import mesh_renderer as MR
from particle_mesh.render.colormap import colorize
from support import TEST_SETTINGS


def reference_nbody_colors(engine, color_map):
    """The N-body circle colouring as main.py computed it before the refactor (speed gradient, or charge colours)."""
    n = engine.num_active
    if engine.potential_type == 'coulomb':
        charges = engine.masses[:n]
        color = torch.zeros((n, 3), dtype=torch.float32, device=engine.device)
        color[charges > 0] = torch.tensor([255.0, 50.0, 50.0], device=engine.device)
        color[charges < 0] = torch.tensor([50.0, 150.0, 255.0], device=engine.device)
        return color
    speed = torch.norm(engine.vel[:n], dim=1)
    norm_speed = torch.clamp(speed / 50.0, 0.0, 1.0)
    last = len(color_map) - 1
    idx_f = norm_speed * last
    idx_lower = torch.clamp(idx_f.long(), 0, last - 1)
    idx_upper = idx_lower + 1
    weight = (idx_f - idx_lower.float()).unsqueeze(1)
    return color_map[idx_lower] * (1.0 - weight) + color_map[idx_upper] * weight


def test_count_lut_matches_colorize(make_engine):
    eng = make_engine()
    renderer = MR.MeshRenderer(eng.kernels, TEST_SETTINGS)
    cmap = torch.tensor([[i * 30, 255 - i * 25, (i * 77) % 256] for i in range(9)], dtype=torch.float32,
                        device=eng.device)
    for curve in ((0.0, 3.0, 1.0, 1.0), (0.0, 3.0, 1.2 / 16.0, 1.2)):       # scale, faintest: multipliers 1 and 4
        lut = renderer._counts_lut(cmap, *curve)
        counts = torch.arange(lut.shape[0] + 5, device=eng.device)
        via_lut = lut[counts.clamp(max=lut.shape[0] - 1)]
        via_float = colorize(counts.to(torch.float32), cmap, *curve)
        assert torch.equal(via_lut, via_float)


@pytest.mark.parametrize("potential", ["gravity", "coulomb"])
def test_reference_nbody_colors_are_well_formed(make_engine, potential):
    eng = make_engine(500, 'nbody')
    eng.potential_type = potential
    if potential == 'coulomb':
        eng.masses[:500] = torch.randint(0, 2, (500,), dtype=torch.int8, device=eng.device) * 2 - 1
    eng.vel[:500] = torch.randn(500, 2, device=eng.device) * 40
    cmap = torch.tensor([[i * 28, i * 20, 255 - i * 28] for i in range(9)], dtype=torch.float32, device=eng.device)
    colors = reference_nbody_colors(eng, cmap)
    assert colors.shape == (500, 3) and float(colors.min()) >= 0 and float(colors.max()) <= 255
