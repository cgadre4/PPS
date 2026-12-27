"""ViewState and the colour tables."""
import torch

from particle_mesh.render import colormap as CM
from particle_mesh.view_state import ViewState
from support import TEST_SETTINGS


def test_defaults_come_from_settings():
    view = ViewState.from_settings(TEST_SETTINGS)
    assert not view.show_potential and not view.show_field and view.palette == 0
    assert view.pot_max_log == TEST_SETTINGS.param("potential_max_log").default


def test_color_table_is_not_reused_for_another_palette(make_engine):
    """A freed palette's address goes to the next tensor, which must not inherit its colours."""
    device = make_engine(0).device
    for shade in (10.0, 200.0, 90.0):
        shades = torch.full((9, 3), shade, device=device)
        assert int(CM.color_lut(shades)[0]) & 0xFF == int(shade)
        del shades
