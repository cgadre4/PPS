"""
Springs as on an Intel GPU, where Taichi runs on Vulkan and every step copies the particles through the host, but with torch on
the CPU (used by test_blobs.py in a subprocess: a process has one Taichi backend). Paints, holds and throws, twice, because
whatever a kernel leaves behind in Vulkan's memory is only wrong the second time.

Prints a line of JSON: the backend, and of each run the speed at rest, how far the blob came with the hand, and who is there.
"""
import dataclasses
import json
import os
import sys

sys.path[:0] = [os.path.dirname(os.path.dirname(os.path.abspath(__file__)))]

import torch

torch.cuda.is_available = torch.xpu.is_available = lambda: False

from particle_mesh.runtime import bootstrap

arch = bootstrap.init_taichi("vulkan")

from particle_mesh.physics.engine import SimulationEngine
from particle_mesh.physics.strokes import Stroke
from support import TEST_SETTINGS, WORLD_H, WORLD_W

DT, CX, CY = 1.0 / 120.0, WORLD_W / 2.0, WORLD_H / 2.0
engine = SimulationEngine(dataclasses.replace(TEST_SETTINGS, kernel_backend="torch", initial_particles=0), torch.device("cpu"))
engine.clear()
engine.set_potential("springs")


def press(x, frames, **options):
    stroke = Stroke(engine, 150.0, 100, **options)
    stroke.begin(x, CY)
    for _ in range(frames):
        stroke.spray(x, CY, DT)
        engine.step(DT)
    stroke.end()


runs = []
for lattice in ("hexagonal", "square"):
    engine.clear()
    engine.lattice = lattice
    press(CX, 5)
    for _ in range(20):
        engine.step(DT)
    n = engine.num_active
    rest, middle = float(engine.vel[:n].abs().max()), engine.pos[:n].mean(0)
    engine.hand.take(engine, CX, CY, 70.0)
    for i in range(1, 61):
        engine.hand.carry(engine, CX + 2.0 * i, CY)
        engine.step(DT)
    engine.hand.let_go(engine)
    way = (engine.pos[:n].mean(0) - middle).tolist()
    press(CX - 400.0, 0, drift=(900.0, 0.0))
    for _ in range(60):
        engine.step(DT)
    runs.append({"rest": rest, "way": way, "painted": n, "there": int((engine.pos[:engine.num_active, 0] >= 0.0).sum()),
                 "fastest": float(engine.vel[:engine.num_active].abs().max())})
print(json.dumps({"arch": str(arch), "runs": runs}))
