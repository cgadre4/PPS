"""Three parts of the suite run in processes of their own while the others go on, once per run of everything: the tests that need
no GPU, on the CPU (conftest.QUICK, by themselves: quick.py), and those of many steps (conftest.STEPS_APART)."""
import os

import pytest

import conftest
from support import Beside

QUICK = Beside(os.path.join("tests", "quick.py"), "-p", "no:cacheprovider", cwd=conftest.PM_DIR)
STEPS = [Beside("-m", "pytest", "-q", "-p", "no:cacheprovider",
                *(os.path.join("tests", f"test_{name}.py") for name in sorted(part)), cwd=conftest.PM_DIR)
         for part in conftest.STEPS_APART]
AT_ONCE = [QUICK]           # it leaves the GPU alone
BESIDE = [QUICK, *STEPS]


def last_line(process):
    """How many there were, and how long they took."""
    return (process.result().stdout.strip().splitlines() or ["they said nothing"])[-1]


@pytest.mark.parametrize("process", BESIDE, ids=["need no GPU", "take many steps", "take many steps, too"])
def test_all_that(process):
    run = process.result()
    assert run.returncode == 0, f"exit code {run.returncode}\n{run.stdout[-6000:]}{run.stderr[-3000:]}"
