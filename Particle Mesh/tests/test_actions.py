"""Every user action and the extremes of every slider, through the real App.frame, in both solvers: no crash, no
broken invariant, every widget used; a walk of 600 actions at random with each of them (headless_actions.py --walk 1500 goes
further); every tool with each of its choices at three places and every scene with three numbers of particles; and a tour of all
cards, menus and tools with a small and a large interface and in a small window. Each scenario runs tests/headless_actions.py in a
subprocess (GGUI allows one window per process). The script also runs in a visible window:
python tests/headless_actions.py pm --visible"""
import json
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from support import DEVICE, Beside

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "headless_actions.py")
TABLES, NBODY_TABLES = ("pm", "--only", "tables"), ("nbody", "--only", "tables")
WALK, NBODY_WALK = ("pm", "--only", "walk", "--walk", "150"), ("nbody", "--only", "walk", "--walk", "600")
LAPTOP_WALK = ("pm", "--only", "walk", "--walk", "450", "--seed", "2")
SMALL = ("pm", "--only", "tour", "--size", "1280x720")
GRID, NBODY_GRID = ("pm", "--only", "grid"), ("nbody", "--only", "grid")
# Three at a time, and only one of them with the mesh of the machine: that of the laptop takes little memory. They mostly wait
# for Python
LANES = (TABLES, WALK), (NBODY_TABLES, NBODY_WALK), (GRID, LAPTOP_WALK, NBODY_GRID, SMALL)
OTHER_SETTINGS = dict.fromkeys((GRID, LAPTOP_WALK, SMALL), {"PPS_PROFILE": "xpu"})
SCENARIOS = {args: Beside(HARNESS, *args, "--quick", "--particles", "200000", timeout=1800, lane=lane,
                          env=os.environ | OTHER_SETTINGS.get(args, {}))
             for lane, row in zip([ThreadPoolExecutor(1) for _ in LANES], LANES, strict=True) for args in row}
# The laptop's GPU has no memory for two
BESIDE = SCENARIOS.values() if DEVICE.type == "cuda" else ()
MOST_SECONDS = 170.0            # for all of them on the desktop, where a command that takes 180 s is stopped

pytestmark = pytest.mark.actions


def result(args):
    """What the run has printed at its end. It must have found nothing wrong."""
    proc = SCENARIOS[args].result()
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    assert lines, proc.stdout[-2000:] + proc.stderr[-4000:]
    r = json.loads(lines[-1])
    print(r["seconds"], "s:", r["seconds_of"])
    assert r["ok"], "\n".join(r["failures"])
    assert proc.returncode == 0, proc.stderr[-4000:]
    return r


@pytest.mark.parametrize("args", [TABLES, NBODY_TABLES], ids=["pm", "nbody"])
def test_every_action_and_extreme(args):
    r = result(args)
    assert r["commands_never_run"] == []
    assert r["widgets_never_pressed"] == []
    assert r["menu_rows_never_pressed"] == []
    assert r["sliders_never_set"] == []
    assert r["min_zoom"] > 0 and r["max_zoom"] >= 1000.0


@pytest.mark.parametrize("args", [WALK, LAPTOP_WALK, NBODY_WALK], ids=["pm", "laptop", "nbody"])
def test_anything_after_anything(args):
    assert result(args)["compared"] > 0


def test_every_card_and_tool_in_a_small_window():
    assert result(SMALL)["compared"] > 0


@pytest.mark.parametrize("args", [GRID, NBODY_GRID], ids=["pm", "nbody"])
def test_every_tool_everywhere_and_every_scene(args):
    assert result(args)["ways_back"] > 0


@pytest.mark.skipif(not BESIDE, reason="only the desktop is fast enough")
def test_they_end_in_time():
    """Or the slowest tables, by name."""
    tables = [(seconds, " ".join(args), name) for args in SCENARIOS for name, seconds in result(args)["seconds_of"].items()]
    took = max(run.ended for run in SCENARIOS.values()) - min(run.began for run in SCENARIOS.values())
    print(f"{took:.1f} s for all of them")
    assert took <= MOST_SECONDS, f"{took:.0f} s. The slowest: {sorted(tables, reverse=True)[:6]}"
