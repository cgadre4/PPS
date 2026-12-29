"""
The quick loop: the tests that need no GPU, on the CPU, in less than 20 s. For between two edits; the whole suite runs them, too
(test_quick.py).

    uv run python tests/quick.py [more arguments for pytest]
"""
import os
import sys

import pytest

TESTS = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    sys.path.insert(0, TESTS)
    os.chdir(os.path.dirname(TESTS))
    sys.exit(pytest.main(["-q", "-p", "cpu_only", "-m", "quick", *sys.argv[1:]]))
