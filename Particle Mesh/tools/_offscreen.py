"""
A window that never opens, for benchmarks and end-to-end tests: GGUI renders into it as usual, and a script plays the
user. Starting Taichi is up to the caller.
"""
from taichi.ui import Window

SCENE = (0.6, 0.5)      # a cursor position over the scene, right of the panel


class OffscreenWindow:
    """
    Pass it as app.build_app(window_factory=...). It takes the arguments of ti.ui.Window and forwards everything but the
    input and show(). The script sets `held` (keys and buttons that are down), `cursor` and `events`; to set them between
    the frames of App.run, override shown().
    """

    def __init__(self, name, res, vsync=False, pos=(0, 0), visible=False, read_back=True):
        """visible: open a real window and present the frames after all. read_back: draw every frame into last_image.
        Without it the frames are built and uploaded, but never drawn, so GGUI's work piles up: only for short runs. A
        script may change it between frames."""
        self._window = Window(name, res, vsync=vsync, show_window=visible, pos=pos)
        self._visible = visible
        self.read_back = read_back
        self.running = True
        self.held = set()
        self.cursor = SCENE
        self.events = []
        self.frames = 0             # shown so far
        self.last_image = None      # [x, y, rgba] in 0..1, y = 0 at the bottom

    def __getattr__(self, name):
        return getattr(self._window, name)

    def is_pressed(self, *keys):
        return any(key in self.held for key in keys)

    def get_cursor_pos(self):
        return self.cursor

    def get_events(self, *args):
        events, self.events = self.events, []
        return events

    def show(self):
        """The real show() crashes without a visible window, so draw the frame into the image buffer instead."""
        if self._visible:
            self._window.show()
        elif self.read_back:
            self.last_image = self._window.get_image_buffer_as_numpy()
        self.frames += 1
        self.shown()

    def shown(self):
        """Called after every frame."""
