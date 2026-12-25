"""Full app loop smoke tests: app.main() runs offscreen for a few frames in each mode (one subprocess each,
because GGUI supports a single window per process)."""
import json
import os
import subprocess
import sys

import pytest

from support import machine_settings

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "headless_main.py")


def _run(mode, *flags):
    proc = subprocess.run([sys.executable, HARNESS, mode, *flags], capture_output=True, text=True, timeout=600)
    assert proc.returncode == 0, proc.stdout[-2000:] + proc.stderr[-4000:]
    result = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    assert result, proc.stdout[-2000:]
    return json.loads(result[-1])


@pytest.mark.machine
def test_pm_loop():
    r = _run("pm", "--machine")
    assert r["solver"] == "pm" and r["num_active"] > 0 and r["lit_fraction"] > 0.01


@pytest.mark.machine
def test_nbody_loop_spawn_is_capped():
    r = _run("nbody", "--machine")
    assert r["solver"] == "nbody"
    assert r["num_active"] <= machine_settings().nbody_max_particles


def test_potential_view_with_vector_field():
    r = _run("potential")
    assert r["show_field"] and r["show_potential"]
    assert r["lit_fraction"] > 0.01
