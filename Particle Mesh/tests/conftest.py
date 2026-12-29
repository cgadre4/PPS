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

REAL_DIALOGS = support.forbid_dialogs()      # no test opens a window on the desktop


# The modules that need no GPU: quick.py runs them on the CPU. One that does not pass there, or is slow, has no place here
QUICK = {"adapters", "camera", "commands", "controls", "emitters", "geometry", "glass", "imports", "layering", "menus", "params",
         "protocols", "registry", "router", "screens", "settings", "setup_env", "start_screen", "taichi_launch", "tone",
         "tool_table", "ui_kit", "ui_kit_gallery", "ui_kit_input", "ui_tiles", "win32"}


def _quick_tests_run_aside(config):
    """Whether they run on the CPU in a process of their own, beside the others (test_quick.py): in a run of everything on a
    machine with a GPU. Whoever asks for a marker, a word or a file gets just that, here."""
    return (support.DEVICE.type != "cpu" and config.option.markexpr == "not actions" and not config.option.keyword
            and config.args_source is not pytest.Config.ArgsSource.ARGS)


@pytest.hookimpl(tryfirst=True)                 # the markers have to be there when -m looks for them
def pytest_collection_modifyitems(config, items):
    aside, kept, left_out = _quick_tests_run_aside(config), [], []
    for item in items:
        name = item.module.__name__.removeprefix("test_")
        if name in QUICK:
            item.add_marker(pytest.mark.quick)
        (left_out if (aside if item.get_closest_marker("quick") else name == "quick" and not aside) else kept).append(item)
    if left_out:
        config.hook.pytest_deselected(items=left_out)
    items[:] = sorted(kept, key=lambda item: hasattr(item.module, "BESIDE"))


def pytest_collection_finish(session):
    if not session.config.option.collectonly:
        for module in {item.module for item in session.items}:
            for process in getattr(module, "BESIDE", ()):
                process.start()
        gc.collect()
        gc.freeze()             # what is imported stays: no collection has to look at it again, which took 0.1 s each


def pytest_terminal_summary(terminalreporter):
    """What the quick tests said, if they ran aside."""
    module = sys.modules.get("test_quick")
    if module is not None and module.QUICK.started:
        terminalreporter.write_line(f"The quick tests, on the CPU: {module.last_line()}")


@pytest.fixture
def make_engine():
    """support.make_engine: a factory for deterministic engines."""
    return support.make_engine


@pytest.fixture
def make_machine_engine():
    """The same with this machine's settings. For tests marked `machine`."""
    return functools.partial(support.make_engine, settings=support.machine_settings())


@pytest.fixture(scope="module")
def headless_canvas():
    """One offscreen GGUI window sized to the render-cell viewport (never call window.show() on it), with our shader. There
    can only be one window at a time, so it goes with the module."""
    from particle_mesh.render.ggui_window import Window
    window = Window("tests", (support.VIEW.width, support.VIEW.height), show_window=False)
    yield window, window.get_canvas()
    window.destroy()


@pytest.fixture
def centre():
    """World coordinates of a physics-cell centre near the middle of the universe."""
    return support.WORLD_W / 2.0 + support.CS / 2.0, support.WORLD_H / 2.0 + support.CS / 2.0


@pytest.fixture
def rig():
    """A window that a test holds the keys and buttons of, and the session and the camera behind it. frame() is one frame of
    input."""
    from fakes import FakeClock, FakeEngine, H, Hands, ToolNotes, W
    from particle_mesh.render.camera import SimulationCamera
    camera = SimulationCamera(W, H, 8192, 8192)
    wheel = SimpleNamespace(notches=0.0)

    def take():
        n, wheel.notches = wheel.notches, 0.0
        return n

    clock = FakeClock()
    engine = FakeEngine()
    session = support.make_session(engine, camera=camera, clock=clock)
    hands = Hands(session, notes=ToolNotes(), wheel=take, clock=clock)

    def frame(held=(), cursor=None, notches=0.0):
        wheel.notches += notches
        return hands.frame(held, cursor)

    def settle():
        """The camera arrives."""
        while camera.gliding:
            frame()

    return SimpleNamespace(hands=hands, window=hands.window, camera=camera, controls=session.controls, engine=engine,
                           view=session.view, frame=frame, settle=settle, clock=clock, wheel=wheel, session=session)
