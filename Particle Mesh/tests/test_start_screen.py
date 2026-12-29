"""What is shown while the app starts, and what it does to the driver."""
from types import SimpleNamespace

import pytest

from particle_mesh.render import ggui_present
from particle_mesh.ui.start_screen import show_start
from support import DEVICE
from test_presenter import PublicCanvas


class Window:
    def __init__(self, canvas):
        self.canvas, self.shown = canvas, []

    def get_canvas(self):
        return self.canvas

    def show(self):
        self.shown.append(len(self.canvas.images))


@pytest.mark.parametrize("private", [True, False])
def test_the_drivers_stall_is_over_before_the_first_frame(monkeypatch, private):
    """It holds up one call after 210 to 250 images. That was frame 80, 11 to 14 ms late. The card that is drawn after the tiny
    ones covers them. With the public API each of them would cost milliseconds, so there are none."""
    window = Window(PublicCanvas())
    if private:
        monkeypatch.setattr(ggui_present, "_py_canvas", lambda canvas, method: SimpleNamespace())
        monkeypatch.setattr(ggui_present, "draw_host_image", lambda canvas, image: canvas.images.append(image.copy()))
    show_start(window, 640, 360, 1.0, shader=False, device=DEVICE)
    *tiny, card = window.canvas.images
    assert card.shape[:2] == (640, 360) and window.shown == [len(tiny) + 1]
    assert len(tiny) == (ggui_present.SUBMISSIONS if private else 0) and ggui_present.SUBMISSIONS >= 250
    assert all(image.shape == (16, 16) and (image == 0xFF000000).all() for image in tiny)
