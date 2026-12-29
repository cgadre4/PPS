"""
Runs the tools of tools/ one after the other in one process, because starting torch and Taichi takes most of the time (used
by test_tools.py in a subprocess).

    python tests/headless_tools.py '[["bench_frame", "2e3", "--frames", "3"], ["profile_field", "2e3"]]'

Prints a line "=== <n>" before the output of the n-th run.
"""
import importlib
import json
import os
import sys

PM_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path[:0] = [PM_DIR, os.path.join(PM_DIR, "tools")]

from support import forbid_dialogs

forbid_dialogs()

for n, (tool, *args) in enumerate(json.loads(sys.argv[1])):
    print(f"=== {n}", flush=True)
    importlib.import_module(tool).main(args)
    sys.stdout.flush()
