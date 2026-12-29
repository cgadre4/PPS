"""The tests that need no GPU (conftest.QUICK) run on the CPU in a process of their own while the others use the GPU, once per
run of the whole suite. By themselves: quick.py."""
import os

from conftest import PM_DIR
from support import Beside

QUICK = Beside(os.path.join("tests", "quick.py"), "-p", "no:cacheprovider", cwd=PM_DIR)
BESIDE = [QUICK]


def last_line():
    """How many there were, and how long they took."""
    return (QUICK.result().stdout.strip().splitlines() or ["they said nothing"])[-1]


def test_all_that_needs_no_gpu():
    run = QUICK.result()
    assert run.returncode == 0, f"exit code {run.returncode}\n{run.stdout[-6000:]}{run.stderr[-3000:]}"
