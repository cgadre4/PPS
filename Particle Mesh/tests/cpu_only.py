"""
A pytest plugin (-p cpu_only) that keeps a run away from the GPU: torch sees none, and Taichi starts on the CPU. For the quick
tests (quick.py). It has to be loaded before conftest.py, which -p does.

CUDA_VISIBLE_DEVICES=-1 would be simpler, but torch 2.14 crashes with it on Windows without a word.
"""
import ctypes
import functools
import os
import sys

os.environ["PPS_PROFILE"] = "base"              # the machine's own may ask for a mesh that takes seconds on a CPU
THREADS = 6                                     # the other tests run at the same time
if sys.platform == "win32":
    ctypes.windll.kernel32.SetPriorityClass(ctypes.c_void_p(-1), 0x4000)       # below normal, for the same reason

import torch

torch.cuda.is_available = torch.xpu.is_available = lambda: False
torch.set_num_threads(THREADS)

import taichi as ti

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from particle_mesh.runtime import bootstrap, device


@functools.cache
def _start():
    ti.init(arch=ti.cpu, log_level=ti.ERROR, cpu_max_num_threads=THREADS)


def _init_taichi(preferred=None):
    """Once, like the real one: a second ti.init crashes."""
    _start()
    return ti.lang.impl.current_cfg().arch


bootstrap.init_taichi = _init_taichi
# Pinned memory comes from the GPU's driver, which would start for it
device.host_buffer = lambda shape, dtype: torch.empty(shape, dtype=dtype)
