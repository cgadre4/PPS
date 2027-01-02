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
TABLES, SCENES, NBODY_TABLES = ("pm", "--only", "tables"), ("pm", "--only", "scenes"), ("nbody", "--only", "tables", "scenes")
WALK, NBODY_WALK = ("pm", "--only", "walk", "--walk", "150"), ("nbody", "--only", "walk", "--walk", "600")
LAPTOP_WALK = ("pm", "--only", "walk", "--walk", "450", "--seed", "2")
SMALL = ("pm", "--only", "tour", "--size", "1280x720")
GRID, NBODY_GRID = ("pm", "--only", "grid"), ("nbody", "--only", "grid")
# One after the other those with the mesh of the machine, which takes gigabytes. Beside them three at a time, the longest first,
# with that of the laptop or none. With four at a time each takes so much longer that all of them do, too
LANES = (1, (SCENES, WALK, SMALL)), (3, (NBODY_TABLES, TABLES, GRID, LAPTOP_WALK, NBODY_WALK, NBODY_GRID))
OTHER_SETTINGS = dict.fromkeys((TABLES, GRID, LAPTOP_WALK, SMALL), {"PPS_PROFILE": "xpu"})
SCENARIOS = {args: Beside(HARNESS, *args, "--quick", "--particles", "200000", timeout=1800, lane=lane,
                          env=os.environ | OTHER_SETTINGS.get(args, {}))
             for lane, runs in [(ThreadPoolExecutor(at_once), runs) for at_once, runs in LANES] for args in runs}
# The laptop's GPU has no memory for two
BESIDE = SCENARIOS.values() if DEVICE.type == "cuda" else ()
# How many frames each of them took when it was last counted, and how many more it may take. That is the work they do, whatever
# else the computer has to do: whoever adds actions counts again (the test prints them) and sees what they cost
FRAMES = {SCENES: 3700, WALK: 748, SMALL: 267, NBODY_TABLES: 5062, TABLES: 3133, GRID: 3083, LAPTOP_WALK: 2200, NBODY_WALK: 2878,
          NBODY_GRID: 2925}
MORE = 1.1
MOST_SECONDS = 300.0            # for all of them on the desktop, beside other work, too: then something hangs

pytestmark = pytest.mark.actions


def result(args):
    """What the run has printed at its end. It must have found nothing wrong."""
    proc = SCENARIOS[args].result()
    lines = [line for line in proc.stdout.splitlines() if line.startswith("{")]
    assert lines, proc.stdout[-2000:] + proc.stderr[-4000:]
    r = json.loads(lines[-1])
    print(r["seconds"], "s,", r["frames"], "frames:", r["seconds_of"], "slow taps:", r["slow_taps"])
    assert r["ok"], "\n".join(r["failures"])
    assert proc.returncode == 0, proc.stderr[-4000:]
    return r


@pytest.mark.parametrize("runs", [(TABLES, SCENES), (NBODY_TABLES,)], ids=["pm", "nbody"])
def test_every_action_and_extreme(runs):
    """Everything that any of the runs could use, one of them has used."""
    runs = [result(args) for args in runs]
    for kind in runs[0]["used"]:
        there, used = (set().union(*(r["used"][kind][i] for r in runs)) for i in (0, 1))
        assert there and there <= used, f"{kind} that nobody has used: {sorted(there - used)}"
    assert min(r["min_zoom"] for r in runs) > 0 and max(r["max_zoom"] for r in runs) >= 1000.0


@pytest.mark.parametrize("args", [WALK, LAPTOP_WALK, NBODY_WALK], ids=["pm", "laptop", "nbody"])
def test_anything_after_anything(args):
    assert result(args)["compared"] > 0


def test_every_card_and_tool_in_a_small_window():
    assert result(SMALL)["compared"] > 0


@pytest.mark.parametrize("args", [GRID, NBODY_GRID], ids=["pm", "nbody"])
def test_every_tool_everywhere_and_every_scene(args):
    assert result(args)["ways_back"] > 0


def too_long(frames):
    """Which of these scenarios, {its arguments: frames}, took more than they may, in words."""
    return [f"{' '.join(args)}: {count} frames, {FRAMES[args]} when they were counted" for args, count in frames.items()
            if count > MORE * FRAMES[args]]


def test_a_fifth_more_frames_are_too_many():
    assert set(FRAMES) == set(SCENARIOS) and not too_long(FRAMES)
    for args, count in FRAMES.items():
        assert len(too_long(FRAMES | {args: round(1.2 * count)})) == 1


@pytest.mark.skipif(not BESIDE, reason="the random walks of another machine take other ways")
def test_they_end_in_time():
    """Counted in frames. The seconds, and the slowest tables by name, are there to read: they depend on what else is running."""
    tables = [(seconds, " ".join(args), name) for args in SCENARIOS for name, seconds in result(args)["seconds_of"].items()]
    took = max(run.ended for run in SCENARIOS.values()) - min(run.began for run in SCENARIOS.values())
    frames = {args: result(args)["frames"] for args in SCENARIOS}
    print(f"{took:.1f} s for all of them. The slowest: {sorted(tables, reverse=True)[:6]}", *map(str, frames.items()), sep="\n")
    assert not too_long(frames)
    assert took <= MOST_SECONDS, f"{took:.0f} s. The slowest: {sorted(tables, reverse=True)[:6]}"
