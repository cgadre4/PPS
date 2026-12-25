"""runtime.upload_heap: when the small CPU-visible GPU heap is held, and that every failure leaves nothing behind."""
import contextlib
import sys
from types import SimpleNamespace

import pytest
import torch

from particle_mesh.app import App
from particle_mesh.runtime import upload_heap as UH
from particle_mesh.runtime.device import get_torch_device

CUDA = torch.device("cuda")
MIB = UH.MIB
OUT_OF_DEVICE_MEMORY = -2


class FakeVulkan:
    """One card with a small heap. `created` lists what exists. failing: functions that return an error."""

    def __init__(self, failing=(), allocations=1000, heap=214 * MIB, vendor=UH.NVIDIA, missing=None):
        self.failing, self.allocations = failing, allocations
        self.heap, self.vendor = heap, vendor
        self.created, self.sizes, self.destroyed = [], [], []
        for name in UH._FUNCTIONS:
            if name != missing:
                # The module sets restype and argtypes, which a bound method would not accept
                setattr(self, name, lambda *args, _name=name: self._call(_name, *args))

    def _call(self, name, *args):
        if name in self.failing:
            return OUT_OF_DEVICE_MEMORY
        return getattr(self, "_" + name)(*args)

    def _vkCreateInstance(self, info, allocator, instance):
        instance._obj.value = 1
        self.created.append("instance")
        return 0

    def _vkEnumeratePhysicalDevices(self, instance, count, cards):
        count._obj.value = 1
        if cards is not None:
            cards[0] = 7
        return 0

    def _vkGetPhysicalDeviceProperties(self, card, properties):
        properties._obj.vendorID = self.vendor

    def _vkGetPhysicalDeviceMemoryProperties(self, card, memory):
        memory = memory._obj
        memory.memoryTypeCount, memory.memoryHeapCount = 3, 3
        for i, (flags, size) in enumerate(((0x1, 32 << 30), (0x2 | 0x4, 64 << 30), (0x1 | 0x2 | 0x4, self.heap))):
            memory.memoryTypes[i].propertyFlags, memory.memoryTypes[i].heapIndex = flags, i
            memory.memoryHeaps[i].size = size

    def _vkCreateDevice(self, card, info, allocator, device):
        assert card == 7
        device._obj.value = 2
        self.created.append("device")
        return 0

    def _vkAllocateMemory(self, device, request, allocator, memory):
        if len(self.sizes) >= self.allocations:
            return OUT_OF_DEVICE_MEMORY
        assert request._obj.memoryTypeIndex == 2
        self.sizes.append(request._obj.allocationSize)
        memory._obj.value = 100 + len(self.sizes)
        self.created.append(memory._obj.value)
        return 0

    def _destroy(self, what):
        self.created.remove(what)
        self.destroyed.append(what)

    def _vkFreeMemory(self, device, memory, allocator):
        self._destroy(memory)

    def _vkDestroyDevice(self, device, allocator):
        self._destroy("device")

    def _vkDestroyInstance(self, instance, allocator):
        self._destroy("instance")


@pytest.fixture
def hold_with(monkeypatch):
    """Runs hold_upload_heap("auto") as if on CUDA and Windows, with a fake loader. Closes what it returned."""
    holds = []

    def run(vulkan):
        monkeypatch.setattr(sys, "platform", "win32")
        monkeypatch.setattr(UH, "_load_vulkan", lambda: vulkan)
        holds.append(UH.hold_upload_heap("auto", CUDA))
        return holds[-1]
    yield run
    for hold in holds:
        if hold is not None:
            hold.close()


def test_not_wanted_or_not_there(monkeypatch):
    def no_loader():
        raise OSError("vulkan-1.dll not found")
    monkeypatch.setattr(UH, "_load_vulkan", no_loader)
    monkeypatch.setattr(sys, "platform", "win32")
    assert UH.hold_upload_heap(False, CUDA) is None
    assert UH.hold_upload_heap("auto", torch.device("cpu")) is None
    assert UH.hold_upload_heap("auto", torch.device("xpu")) is None
    assert UH.hold_upload_heap("auto", CUDA) is None
    monkeypatch.setattr(sys, "platform", "linux")
    assert UH.hold_upload_heap("auto", CUDA) is None


@pytest.mark.parametrize("choice", [True, None, "on", 0])
def test_a_bad_choice_is_an_error(choice):
    with pytest.raises(ValueError, match="HOLD_UPLOAD_HEAP"):
        UH.hold_upload_heap(choice, CUDA)


@pytest.mark.parametrize("heap", [214 * MIB, 217 * MIB + 12345])
def test_leaves_the_measured_amount_free(hold_with, heap):
    hold = hold_with(FakeVulkan(heap=heap))
    assert hold.heap_bytes == heap
    assert UH.LEAVE_FREE <= heap - hold.held_bytes < UH.LEAVE_FREE + UH.SMALLEST_PIECE


def test_a_failed_allocation_ends_the_fill_and_keeps_the_rest(hold_with):
    vulkan = FakeVulkan(allocations=2)
    hold = hold_with(vulkan)
    assert hold.held_bytes == 2 * UH.PIECE and vulkan.sizes == [UH.PIECE] * 2
    hold.close()
    assert vulkan.created == [] and vulkan.destroyed[-2:] == ["device", "instance"]
    assert hold.held_bytes == 0
    hold.close()                                            # a second close does nothing
    assert len(vulkan.destroyed) == 4


@pytest.mark.parametrize("vulkan,destroyed", [
    (dict(allocations=0), ["device", "instance"]),
    (dict(failing=["vkCreateDevice"]), ["instance"]),
    (dict(failing=["vkEnumeratePhysicalDevices"]), ["instance"]),
    (dict(failing=["vkCreateInstance"]), []),
    (dict(heap=32 << 30), ["instance"]),                    # Resizable BAR on: all of the memory is visible
    (dict(vendor=0x8086), ["instance"]),
    (dict(missing="vkAllocateMemory"), []),
], ids=["no memory", "no device", "no cards", "no instance", "resizable bar", "not NVIDIA", "old loader"])
def test_failures_are_quiet_and_leave_nothing(hold_with, vulkan, destroyed):
    vulkan = FakeVulkan(**vulkan)
    assert hold_with(vulkan) is None
    assert vulkan.created == [] and vulkan.destroyed == destroyed


@pytest.mark.parametrize("crash", [False, True])
def test_the_app_releases_it_however_it_ends(hold_with, crash):
    vulkan = FakeVulkan()
    app = App.__new__(App)
    app.upload_heap = hold_with(vulkan)
    app.controls = SimpleNamespace(fps_cap=0.0)
    app.window = SimpleNamespace(running=True)

    def frame():
        app.window.running = False
        if crash:
            raise RuntimeError("frame")
    app.frame = frame
    with pytest.raises(RuntimeError) if crash else contextlib.nullcontext():
        app.run()
    assert vulkan.created == [] and app.upload_heap is None


@pytest.mark.skipif(get_torch_device().type != "cuda", reason="needs CUDA")
def test_the_real_heap():
    hold = UH.hold_upload_heap("auto", CUDA)
    if hold is not None:
        try:
            assert 0 < hold.held_bytes < hold.heap_bytes
        finally:
            hold.close()
        assert hold.held_bytes == 0
