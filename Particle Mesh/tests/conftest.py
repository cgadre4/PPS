"""
Shared test setup. Run from the Particle Mesh folder:  uv run pytest
PPS_PROFILE=xpu uv run pytest -m machine  runs the tests of the machine's profile with the laptop's.

Taichi is initialised exactly as the app does it (runtime.bootstrap: CUDA, else Vulkan, ...). Everything runs
headless; tests that need a full app loop (test_smoke.py) start it in a subprocess because GGUI supports one window
per process. Such processes run beside the other tests (support.Beside).
"""
import functools
import gc
import os
import sys
from types import SimpleNamespace

import pytest

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PM_DIR)
os.chdir(PM_DIR)

from particle_mesh.runtime import bootstrap

bootstrap.configure_torch_env()

import support

bootstrap.init_taichi(support.machine_settings().taichi_backend)


def pytest_collection_modifyitems(items):
    items.sort(key=lambda item: hasattr(item.module, "BESIDE"))


def pytest_collection_finish(session):
    if not session.config.option.collectonly:
        for module in {item.module for item in session.items}:
            for process in getattr(module, "BESIDE", ()):
                process.start()
        gc.collect()
        gc.freeze()             # what is imported stays: no collection has to look at it again, which took 0.1 s each


@pytest.fixture
def make_engine():
    """support.make_engine: a factory for deterministic engines."""
    return support.make_engine


@pytest.fixture
def make_machine_engine():
    """The same with this machine's settings. For tests marked `machine`."""
    return functools.partial(support.make_engine, settings=support.machine_settings())


@pytest.fixture(scope="session")
def headless_canvas():
    """One offscreen GGUI window sized to the render-cell viewport (never call window.show() on it), with our shader."""
    from particle_mesh.render.ggui_window import Window
    window = Window("tests", (support.VIEW.width, support.VIEW.height), show_window=False)
    return window, window.get_canvas()


@pytest.fixture
def centre():
    """World coordinates of a physics-cell centre near the middle of the universe."""
    return support.WORLD_W / 2.0 + support.CS / 2.0, support.WORLD_H / 2.0 + support.CS / 2.0


@pytest.fixture
def rig():
    """A window that a test holds the keys and buttons of, and the session and the camera behind it. frame() is one frame of
    input."""
    from fakes import FakeClock, FakeEngine, FakeWindow, H, W
    from particle_mesh.render.camera import SimulationCamera
    from particle_mesh.ui.input import InputController
    window = FakeWindow()
    camera = SimulationCamera(W, H, 8192, 8192)
    wheel = SimpleNamespace(notches=0.0)

    def take():
        n, wheel.notches = wheel.notches, 0.0
        return n

    clock = FakeClock()
    engine = FakeEngine()
    session = support.make_session(engine, camera=camera, clock=clock)
    controller = InputController(window, wheel=take, clock=clock)

    def frame(held=(), cursor=None, notches=0.0):
        window.held = set(held)
        if cursor is not None:
            window.cursor = cursor
        wheel.notches += notches
        return controller.process(session)

    def settle():
        """The camera arrives."""
        while camera.gliding:
            frame()

    return SimpleNamespace(window=window, camera=camera, controls=session.controls, engine=engine, view=session.view,
                           frame=frame, settle=settle, clock=clock, wheel=wheel, session=session)
