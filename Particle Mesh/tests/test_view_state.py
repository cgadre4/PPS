"""ViewState."""
from particle_mesh.view_state import ViewState
from support import TEST_SETTINGS


def test_defaults_come_from_settings():
    view = ViewState.from_settings(TEST_SETTINGS)
    assert not view.show_potential and not view.show_field and view.palette == 0
    assert view.contrast == TEST_SETTINGS.param("contrast").default and view.auto_exposure and view.color_by == "auto"
