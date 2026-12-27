"""ViewState, colour tables and Palettes."""
import torch

from particle_mesh.render import colormap as CM
from particle_mesh.render.themes import THEMES
from particle_mesh.view_state import ViewState
from support import TEST_SETTINGS


def test_defaults_come_from_settings():
    view = ViewState.from_settings(TEST_SETTINGS)
    assert not view.show_potential and not view.show_field and view.palette == 0
    assert view.pot_max_log == TEST_SETTINGS.param("potential_max_log").default


def test_color_table_is_not_reused_for_another_theme(make_engine):
    """A freed theme's address goes to the next tensor, which must not inherit its colours."""
    device = make_engine(0).device
    for shade in (10.0, 200.0, 90.0):
        theme = torch.full((9, 3), shade, device=device)
        assert int(CM.color_lut(theme)[0]) & 0xFF == int(shade)
        del theme


def test_palettes(make_engine):
    eng = make_engine(0)
    p = CM.Palettes(THEMES, eng.device)
    assert p.names == list(THEMES) and len(p) == len(THEMES)
    for name, m in zip(p.names, p.maps, strict=True):
        assert m.shape == (9, 3) and m.dtype == torch.float32 and m.device.type == eng.device.type
        assert torch.equal(m.cpu(), torch.tensor(THEMES[name], dtype=torch.float32))
    assert p.get(1) is p.maps[1]
    assert p.cycle(len(p) - 1) == 0 and p.cycle(0, -1) == len(p) - 1
