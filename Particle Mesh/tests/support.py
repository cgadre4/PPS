"""
What the tests are run with: the settings, the sizes that follow from them, and how an engine is made. No test takes a
size from anywhere else. Needs particle_mesh on sys.path (conftest.py, or the headless scripts themselves).
"""
import dataclasses

import torch

from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.runtime.device import get_torch_device
from particle_mesh.settings import CONFIG, SETTINGS as TEST_SETTINGS  # noqa: F401  (CONFIG: what the panel still takes)

DEVICE = get_torch_device()
GRID = TEST_SETTINGS.grid
CS = GRID.cell_size
WORLD_W, WORLD_H = int(GRID.world_w), int(GRID.world_h)
VIEW = TEST_SETTINGS.view


def make_engine(n=0, solver='pm', settings=TEST_SETTINGS, **overrides):
    """A deterministic engine with n particles: no uniform gravity, no sorting unless a test turns it on. overrides:
    fields of the settings to replace."""
    torch.manual_seed(0)
    eng = SimulationEngine(dataclasses.replace(settings, initial_particles=n, solver=solver, **overrides))
    eng.uniform_gravity_mag = 0.0
    eng.sort_interval = 0
    return eng


def lit_fraction(image):
    """Share of the pixels of a frame ([x, y, rgba] in 0..1) that are not black."""
    return float((image[..., :3].max(axis=-1) > 0.05).mean())
