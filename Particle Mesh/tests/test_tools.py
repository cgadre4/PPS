"""The benchmark and profiling tools (tools/) still run: they use solver internals and gate performance changes."""
import math
import os
import re
import subprocess
import sys

import pytest

from conftest import PM_DIR
from particle_mesh.settings import PROFILE_ENV
from support import DEVICE


def _run(script, *args):
    r = subprocess.run([sys.executable, os.path.join("tools", script), *args], cwd=PM_DIR, capture_output=True,
                       text=True, timeout=300, env={**os.environ, PROFILE_ENV: "base"})
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-2000:]
    return r.stdout


@pytest.mark.parametrize("args", [
    ("--solve-only", "--potential", "coulomb", "--pressure", "polytropic"),
    ("--field", "--present", "--pressure", "isothermal"),
    ("--solver", "nbody", "--upload-heap", "off"),
    ("--physics-multiplier", "2", "--render-multiplier", "4"),
], ids=["solve only", "frames", "nbody", "multipliers"])
def test_bench_frame(args):
    out = _run("bench_frame.py", "2e3", "--frames", "3", "--warmup", "2", *args)
    assert "2,000  kernels=" in out
    assert ("upload heap: not held" in out) or "--upload-heap" not in args
    if "--physics-multiplier" in args:
        assert "grid=1024x1024 cell=8 " in out and "view=720x450 " in out
    medians = [float(ms) for ms in re.findall(r"([\d.]+) ms \(p90", out)]
    assert len(medians) == (1 if "--solve-only" in args else 3) and all(ms > 0 for ms in medians)


def test_profile_field():
    out = _run("profile_field.py", "2e3", "--calls", "2")
    if DEVICE.type == "cpu":
        assert "nothing to profile" in out
    else:
        assert re.search(r"Device kernels of 2 solves: (?!0\.00)[\d.]+ ms per solve", out)


def test_percentile_is_the_nearest_rank():
    sys.path.insert(0, os.path.join(PM_DIR, "tools"))
    try:
        from _common import percentile
    finally:
        sys.path.pop(0)
    values = list(range(100, 0, -1))
    assert [percentile(values, q) for q in (0.5, 0.9, 0.99, 1.0)] == [50, 90, 99, 100]
    assert percentile([7.0], 0.5) == 7.0 and math.isclose(percentile([1.0, 2.0, 3.0], 0.5), 2.0)
