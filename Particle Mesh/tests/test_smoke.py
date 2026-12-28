"""Full app loop smoke tests: app.main() runs offscreen through a few phases, once with each solver (one subprocess each,
because GGUI supports a single window per process). One test per phase, so that a failure names it."""
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

import pytest

from support import machine_settings

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "headless_main.py")

pytestmark = pytest.mark.machine


@pytest.fixture(scope="session")
def run():
    """run(solver): the exit code of that run, its phases by name, and what it printed. Both run at the same time."""
    def start(solver):
        proc = subprocess.run([sys.executable, HARNESS, solver], capture_output=True, text=True, timeout=600)
        phases = [json.loads(line) for line in proc.stdout.splitlines() if line.startswith("{")]
        return proc.returncode, {phase["phase"]: phase for phase in phases}, proc.stdout[-2000:] + proc.stderr[-4000:]
    with ThreadPoolExecutor() as pool:
        runs = {solver: pool.submit(start, solver) for solver in ("pm", "nbody")}
        yield lambda solver: runs[solver].result()


def _phase(run, solver, name):
    _, phases, output = run(solver)
    assert name in phases, output
    assert phases[name]["solver"] == solver
    return phases[name]


def test_pm_loop(run):
    r = _phase(run, "pm", "loop")
    assert r["num_active"] > 0 and r["lit_fraction"] > 0.01
    assert not r["show_field"] and not r["show_potential"]


def test_potential_view_with_vector_field(run):
    r = _phase(run, "pm", "views")
    assert r["show_field"] and r["show_potential"]
    assert r["lit_fraction"] > 0.01


def test_another_resolution(run):
    before, r = _phase(run, "pm", "views"), _phase(run, "pm", "resolution")
    assert before["multipliers"] == [1, 1] and r["multipliers"] == [2, 2]
    assert r["num_active"] > 0 and r["lit_fraction"] > 0.01


def test_nbody_loop_spawn_is_capped(run):
    r = _phase(run, "nbody", "loop")
    assert 0 < r["num_active"] <= machine_settings().nbody_max_particles


@pytest.mark.parametrize("solver", ["pm", "nbody"])
def test_the_app_ends_without_an_error(run, solver):
    code, _, output = run(solver)
    assert code == 0, output
