"""
Torch device selection and torch <-> Taichi interop helpers (no Taichi kernels here).
"""
import functools
import shutil
from collections.abc import Sequence

import taichi as ti
import torch

_CONSTS = {}


@functools.cache
def get_torch_device() -> torch.device:
    """CUDA if available, else Intel XPU, else CPU."""
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch, "xpu") and torch.xpu.is_available():
        return torch.device("xpu")
    return torch.device("cpu")


SETUP_FIX = "run  uv run --no-project setup_env.py  in the repo root to install the torch build for this GPU"


def torch_build_hint(device: torch.device, has_nvidia: bool | None = None) -> str | None:
    """Why torch fell back to `device` CPU and how to fix it, or None when it runs on a GPU. torch has one build per
    GPU vendor (pyproject `cuda`/`xpu`/`cpu` extras), so the installed build can belong to another machine."""
    if device.type != "cpu":
        return None
    if has_nvidia is None:
        has_nvidia = shutil.which("nvidia-smi") is not None
    version = torch.__version__
    if has_nvidia:
        if torch.version.cuda:
            return f"torch {version} is a CUDA build but sees no GPU: update the NVIDIA driver"
        return f"this machine has an NVIDIA GPU but torch {version} is not a CUDA build: {SETUP_FIX}"
    if getattr(torch.version, "xpu", None):
        return f"torch {version} is an Intel XPU build but sees no Intel GPU: {SETUP_FIX}, or update the Intel driver"
    return f"torch {version} has no GPU support: if this machine has an NVIDIA or Intel Arc GPU, {SETUP_FIX}"


def taichi_shares_memory(device: torch.device) -> bool:
    """True when Taichi kernels can read/write tensors on `device` without host round-trips. Requires ti.init()."""
    arch = ti.lang.impl.current_cfg().arch
    if device.type == 'cuda':
        return arch == ti.cuda
    if device.type == 'cpu':
        return arch in (ti.x64, ti.arm64)
    return False


def to_taichi(tensor: torch.Tensor) -> torch.Tensor:
    """Tensor to hand to field.from_torch(): as-is when Taichi shares its memory, else one explicit host copy
    (passing a device tensor would make Taichi copy it to the host AND back again after the kernel)."""
    return tensor if taichi_shares_memory(tensor.device) else tensor.cpu()


def record_event(device: torch.device) -> torch.Event | None:
    """An event on the device's current stream that completes when all work queued so far has (None on the CPU, where
    everything has already happened)."""
    if device.type == 'cpu':
        return None
    event = getattr(torch, device.type).Event()
    event.record()
    return event


@functools.cache
def copy_stream(device: torch.device) -> torch.Stream | None:
    """The stream for copies that may run beside the kernels of the current stream: one per device, on CUDA. None
    elsewhere: on Intel XPU it has not been tried."""
    return torch.cuda.Stream(device) if device.type == 'cuda' else None


def empty_cache(device: torch.device) -> None:
    """Give the device memory that torch keeps for reuse back to the driver, so that it can be cut up differently."""
    if device.type != 'cpu':
        getattr(torch, device.type).empty_cache()


def random_state(device: torch.device) -> torch.Tensor:
    """The state of torch's generator for a device, to make the same random numbers again (torch.Generator.set_state)."""
    return torch.get_rng_state() if device.type == 'cpu' else getattr(torch, device.type).get_rng_state(device)


def host_buffer(shape: int | Sequence[int], dtype: torch.dtype) -> torch.Tensor:
    """Uninitialised host tensor, pinned if the torch accelerator supports it (faster readback, and the only kind it
    fills without blocking)."""
    try:
        return torch.empty(shape, dtype=dtype, pin_memory=True)
    except RuntimeError:
        return torch.empty(shape, dtype=dtype)


class AsyncCounter:
    """
    Follows a one-element int32 device tensor from the host without ever waiting for the GPU: `value` is what it held at
    some recent poll(). Every poll that finds the previous readback finished starts the next one. Where host memory
    cannot be pinned, every poll reads the tensor and waits for it instead.
    """

    def __init__(self, source: torch.Tensor):
        self.value = 0
        self._source = source
        self._event = None          # completes with the readback in flight
        self._host = None           # pinned copy, allocated by the first poll; False if there is none to be had

    def _allocate(self):
        if self._source.device.type == 'cpu':
            return False
        host = host_buffer(1, self._source.dtype)
        return host if host.is_pinned() else False

    def poll(self) -> int:
        if self._host is None:
            self._host = self._allocate()
        if self._host is False:
            self.value = int(self._source.item())
        elif self._event is None or self._event.query():
            if self._event is not None:
                self.value = int(self._host.item())
            self._host.copy_(self._source, non_blocking=True)
            self._event = record_event(self._source.device)
        return self.value

    def reset(self, value: int = 0) -> None:
        """The source was set to something else on the device, to `value` as far as the host knows: forget the readback in
        flight."""
        self.value = value
        self._event = None


class Readback:
    """One or a few values on the device, for whoever can wait a few frames for them instead of for the GPU."""

    def __init__(self, source: torch.Tensor):
        """source: a small tensor. It is copied now, so it may be overwritten."""
        self._host = host_buffer(source.shape, source.dtype)
        self._host.copy_(source, non_blocking=self._host.is_pinned())
        self._event = record_event(source.device)

    def poll(self) -> int | float | list | None:
        """The value (a list of them, unless the source was 0-dim), or None as long as it has not arrived."""
        return self._host.tolist() if self._event is None or self._event.query() else None

    def wait(self) -> int | float | list:
        """The value. Waits for the GPU."""
        if self._event is not None:
            self._event.synchronize()
        return self._host.tolist()


def const_tensor(values: tuple, device: torch.device, dtype: torch.dtype) -> torch.Tensor:
    """Small constant tensor, created once per (values, device, dtype). Creating it per call costs a host->device
    copy and an implicit queue sync on every step (AUDIT §8 F07)."""
    key = (values, str(device), dtype)
    t = _CONSTS.get(key)
    if t is None:
        t = _CONSTS[key] = torch.tensor(values, device=device, dtype=dtype)
    return t
