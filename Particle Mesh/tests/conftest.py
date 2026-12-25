"""
Shared test setup. Run from the Particle Mesh folder:  uv run pytest

Taichi is initialised exactly as the app does it (runtime.bootstrap: CUDA, else Vulkan, ...). Everything runs
headless; tests that need a full app loop (test_smoke.py) start it in a subprocess because GGUI supports one window
per process.
"""
import os
import sys

import pytest

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PM_DIR)
os.chdir(PM_DIR)

from particle_mesh.runtime import bootstrap  # noqa: E402

bootstrap.configure_torch_env()

import support  # noqa: E402

bootstrap.init_taichi(support.TEST_SETTINGS.taichi_backend)


@pytest.fixture
def make_engine():
    """support.make_engine: a factory for deterministic engines."""
    return support.make_engine


@pytest.fixture(scope="session")
def headless_canvas():
    """One offscreen GGUI window sized to the render-cell viewport (never call window.show() on it)."""
    import taichi as ti
    window = ti.ui.Window("tests", (support.VIEW.width, support.VIEW.height), show_window=False)
    return window, window.get_canvas()


@pytest.fixture
def centre():
    """World coordinates of a physics-cell centre near the middle of the universe."""
    return support.WORLD_W / 2.0 + support.CS / 2.0, support.WORLD_H / 2.0 + support.CS / 2.0
