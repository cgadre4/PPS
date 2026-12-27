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

sys.path.insert(0, os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "tools"))

for n, (tool, *args) in enumerate(json.loads(sys.argv[1])):
    print(f"=== {n}", flush=True)
    importlib.import_module(tool).main(args)
    sys.stdout.flush()
