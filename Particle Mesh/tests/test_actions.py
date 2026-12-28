"""Every user action and the extremes of every slider, through the real App.frame, in both solvers: no crash, no
broken invariant, every widget used; and a tour of all cards, menus and tools in a small window. Each scenario runs
tests/headless_actions.py in a subprocess (GGUI allows one window per process). The script also runs in a visible window:
python tests/headless_actions.py pm --visible"""
import json
import os

import pytest

from support import DEVICE, Beside

HARNESS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "headless_actions.py")
TABLES, WALK, SMALL = ("pm", "--walk", "0"), ("pm", "--only", "walk"), ("pm", "--only", "tour", "--size", "1280x720")
NBODY = "nbody",
SCENARIOS = {args: Beside(HARNESS, *args, "--quick", "--particles", "200000", timeout=1800)
             for args in (TABLES, WALK, NBODY, SMALL)}
# They mostly wait for Python, so on CUDA they run at the same time. The laptop's GPU has no memory for that
BESIDE = SCENARIOS.values() if DEVICE.type == "cuda" else ()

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


@pytest.mark.parametrize("args", [TABLES, NBODY], ids=["pm", "nbody"])
def test_every_action_and_extreme(args):
    r = result(args)
    assert r["commands_never_run"] == []
    assert r["widgets_never_pressed"] == []
    assert r["menu_rows_never_pressed"] == []
    assert r["sliders_never_set"] == []
    assert r["min_zoom"] > 0 and r["max_zoom"] >= 1000.0


def test_anything_after_anything():
    """Of N-body this is a part of the run above. With the mesh both take long, so they are two."""
    assert result(WALK)["compared"] > 0


def test_every_card_and_tool_in_a_small_window():
    assert result(SMALL)["compared"] > 0
