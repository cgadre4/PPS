"""
Keeps GGUI's uploads out of the graphics card's small CPU-visible memory.

Without Resizable BAR, an NVIDIA card shows the CPU a window of only 214 MiB of its memory: a Vulkan heap that is both
device-local and host-visible. GGUI (Taichi 1.7.4) allocates a new staging buffer for every image, its allocator prefers
that heap, and creating and freeing buffers there costs milliseconds: 19.5 instead of 9.4 ms per frame at 4K
(AUDIT §13). When the heap is full, the allocator falls back to normal host memory, which is fast. So the app fills the
heap itself, with memory it never uses.

Side effect: while it is held, every other program finds the heap full as well and uses host memory instead.
display.HOLD_UPLOAD_HEAP: false turns it off.

Only the Vulkan loader is needed, through ctypes. Whatever goes wrong before memory is held means "do without", silently.
"""
import atexit
import ctypes
import sys
from ctypes import POINTER, byref, c_char_p, c_float, c_int32, c_uint8, c_uint32, c_uint64, c_void_p

import torch

MIB = 1 << 20
# How much of what could be had is left. With 4 to 6 MiB, images of every size from 640x360 to 4K are fast. With 7, one
# of 1280x720 fits in again and is slow; with 3 or less, small ones are (AUDIT §13).
LEAVE_FREE = 5 * MIB
PIECE, SMALL_PIECE = 8 * MIB, MIB   # sizes of the allocations: small ones at the end, to be given back one by one
SMALL_HEAP = 1024 * MIB             # a CPU-visible heap of this size or more means Resizable BAR: nothing to do
NVIDIA = 0x10DE                     # PCI vendor id

# vulkan_core.h: VkStructureType, VkMemoryPropertyFlagBits, version 1.1
_APPLICATION_INFO, _INSTANCE_CREATE_INFO, _QUEUE_CREATE_INFO, _DEVICE_CREATE_INFO, _MEMORY_ALLOCATE_INFO = 0, 1, 2, 3, 5
_DEVICE_LOCAL_AND_HOST_VISIBLE = 0x1 | 0x2
_API_VERSION = (1 << 22) | (1 << 12)


class _ApplicationInfo(ctypes.Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("pApplicationName", c_char_p),
                ("applicationVersion", c_uint32), ("pEngineName", c_char_p), ("engineVersion", c_uint32),
                ("apiVersion", c_uint32)]


class _InstanceCreateInfo(ctypes.Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32),
                ("pApplicationInfo", POINTER(_ApplicationInfo)), ("enabledLayerCount", c_uint32),
                ("ppEnabledLayerNames", c_void_p), ("enabledExtensionCount", c_uint32),
                ("ppEnabledExtensionNames", c_void_p)]


class _QueueCreateInfo(ctypes.Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("queueFamilyIndex", c_uint32),
                ("queueCount", c_uint32), ("pQueuePriorities", POINTER(c_float))]


class _DeviceCreateInfo(ctypes.Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("flags", c_uint32), ("queueCreateInfoCount", c_uint32),
                ("pQueueCreateInfos", POINTER(_QueueCreateInfo)), ("enabledLayerCount", c_uint32),
                ("ppEnabledLayerNames", c_void_p), ("enabledExtensionCount", c_uint32),
                ("ppEnabledExtensionNames", c_void_p), ("pEnabledFeatures", c_void_p)]


class _DeviceProperties(ctypes.Structure):
    """VkPhysicalDeviceProperties up to the vendor; the rest (824 bytes in all) is only given room."""
    _fields_ = [("apiVersion", c_uint32), ("driverVersion", c_uint32), ("vendorID", c_uint32),
                ("rest", c_uint8 * 1012), ("_align", c_uint64)]


class _MemoryType(ctypes.Structure):
    _fields_ = [("propertyFlags", c_uint32), ("heapIndex", c_uint32)]


class _MemoryHeap(ctypes.Structure):
    _fields_ = [("size", c_uint64), ("flags", c_uint32)]


class _MemoryProperties(ctypes.Structure):
    _fields_ = [("memoryTypeCount", c_uint32), ("memoryTypes", _MemoryType * 32), ("memoryHeapCount", c_uint32),
                ("memoryHeaps", _MemoryHeap * 16)]


class _MemoryAllocateInfo(ctypes.Structure):
    _fields_ = [("sType", c_uint32), ("pNext", c_void_p), ("allocationSize", c_uint64), ("memoryTypeIndex", c_uint32)]


# name: (result type, argument types). VkInstance, VkPhysicalDevice and VkDevice are pointers, VkDeviceMemory is 64 bits
_FUNCTIONS = {
    "vkCreateInstance": (c_int32, (POINTER(_InstanceCreateInfo), c_void_p, POINTER(c_void_p))),
    "vkDestroyInstance": (None, (c_void_p, c_void_p)),
    "vkEnumeratePhysicalDevices": (c_int32, (c_void_p, POINTER(c_uint32), POINTER(c_void_p))),
    "vkGetPhysicalDeviceProperties": (None, (c_void_p, POINTER(_DeviceProperties))),
    "vkGetPhysicalDeviceMemoryProperties": (None, (c_void_p, POINTER(_MemoryProperties))),
    "vkCreateDevice": (c_int32, (c_void_p, POINTER(_DeviceCreateInfo), c_void_p, POINTER(c_void_p))),
    "vkDestroyDevice": (None, (c_void_p, c_void_p)),
    "vkAllocateMemory": (c_int32, (c_void_p, POINTER(_MemoryAllocateInfo), c_void_p, POINTER(c_uint64))),
    "vkFreeMemory": (None, (c_void_p, c_uint64, c_void_p)),
}


class _Unavailable(Exception):
    """This machine has no such heap, or Vulkan does not work."""


def _load_vulkan():
    """The Vulkan loader. OSError if there is none."""
    return ctypes.WinDLL("vulkan-1.dll")


def _check(result):
    if result != 0:
        raise _Unavailable(f"VkResult {result}")


class UploadHeapHold:
    """Occupies the small GPU-local, CPU-visible Vulkan heap so that GGUI stages its uploads in host memory."""

    def __init__(self, vulkan: ctypes.CDLL):
        """vulkan: the loader, with the functions of _FUNCTIONS. Holds nothing (held_bytes 0) if that is impossible."""
        self.held_bytes = 0
        self.heap_bytes = 0
        self._vk = vulkan
        self._instance = c_void_p()
        self._device = c_void_p()
        self._pieces = []           # (memory, size)
        try:
            self._fill(self._open_device())
        except _Unavailable:
            pass
        if not self._pieces:
            self.close()

    def _open_device(self):
        """Creates the instance and a device on the card with the heap. Returns the heap's memory type."""
        app = _ApplicationInfo(sType=_APPLICATION_INFO, apiVersion=_API_VERSION)
        _check(self._vk.vkCreateInstance(
            byref(_InstanceCreateInfo(sType=_INSTANCE_CREATE_INFO, pApplicationInfo=ctypes.pointer(app))), None,
            byref(self._instance)))
        card, memory_type, self.heap_bytes = self._find_heap()
        priority = c_float(1.0)
        queue = _QueueCreateInfo(sType=_QUEUE_CREATE_INFO, queueCount=1, pQueuePriorities=ctypes.pointer(priority))
        _check(self._vk.vkCreateDevice(
            card, byref(_DeviceCreateInfo(sType=_DEVICE_CREATE_INFO, queueCreateInfoCount=1,
                                          pQueueCreateInfos=ctypes.pointer(queue))), None, byref(self._device)))
        return memory_type

    def _find_heap(self):
        """(physical device, memory type, size) of the small device-local and host-visible heap of an NVIDIA card."""
        count = c_uint32()
        _check(self._vk.vkEnumeratePhysicalDevices(self._instance, byref(count), None))
        cards = (c_void_p * count.value)()
        _check(self._vk.vkEnumeratePhysicalDevices(self._instance, byref(count), cards))
        for card in cards[:count.value]:
            properties, memory = _DeviceProperties(), _MemoryProperties()
            self._vk.vkGetPhysicalDeviceProperties(card, byref(properties))
            if properties.vendorID != NVIDIA:
                continue
            self._vk.vkGetPhysicalDeviceMemoryProperties(card, byref(memory))
            for index, kind in enumerate(memory.memoryTypes[:memory.memoryTypeCount]):
                size = memory.memoryHeaps[kind.heapIndex].size
                both = kind.propertyFlags & _DEVICE_LOCAL_AND_HOST_VISIBLE == _DEVICE_LOCAL_AND_HOST_VISIBLE
                if both and size < SMALL_HEAP:
                    return card, index, size
        raise _Unavailable("no small device-local and host-visible heap")

    def _fill(self, memory_type):
        """Take everything there is, then give LEAVE_FREE back. Only that way is it known how much can still be had: other
        programs and the driver use the heap too."""
        while self._take(PIECE, memory_type):
            pass
        self._give_back()                       # becomes small pieces: at least as many as LEAVE_FREE needs
        while self._take(SMALL_PIECE, memory_type):
            pass
        target = self.held_bytes - LEAVE_FREE
        while self._pieces and self.held_bytes > target:
            self._give_back()

    def _take(self, size, memory_type):
        """Allocate one more piece. False if it does not fit, which is not an error: that is how filling the heap ends."""
        memory = c_uint64()
        request = _MemoryAllocateInfo(sType=_MEMORY_ALLOCATE_INFO, allocationSize=size, memoryTypeIndex=memory_type)
        if self.held_bytes + size > self.heap_bytes or self._vk.vkAllocateMemory(
                self._device, byref(request), None, byref(memory)) != 0:
            return False
        self._pieces.append((memory.value, size))
        self.held_bytes += size
        return True

    def _give_back(self):
        """Free the piece allocated last, if there is one."""
        if self._pieces:
            memory, size = self._pieces.pop()
            self._vk.vkFreeMemory(self._device, memory, None)
            self.held_bytes -= size

    def close(self) -> None:
        """Give the memory back. May be called more than once."""
        while self._pieces:
            self._give_back()
        if self._device:
            self._vk.vkDestroyDevice(self._device, None)
            self._device = c_void_p()
        if self._instance:
            self._vk.vkDestroyInstance(self._instance, None)
            self._instance = c_void_p()
        atexit.unregister(self.close)


def hold_upload_heap(choice: str | bool, device: torch.device) -> UploadHeapHold | None:
    """
    Fill the heap before GGUI's window is created. choice (display.HOLD_UPLOAD_HEAP): "auto", or False for never.
    device: the torch device. Returns the hold, to be closed at the end, or None where there is nothing to gain or
    nothing could be held: no CUDA, not Windows, Resizable BAR on, no working Vulkan loader.
    """
    if choice is False:
        return None
    if choice != "auto":
        raise ValueError(f'display.HOLD_UPLOAD_HEAP must be "auto" or false, not {choice!r}')
    if device.type != "cuda" or sys.platform != "win32":
        return None
    try:
        vulkan = _load_vulkan()
        for name, (result, arguments) in _FUNCTIONS.items():
            function = getattr(vulkan, name)
            function.restype, function.argtypes = result, arguments
    except (OSError, AttributeError):
        return None
    hold = UploadHeapHold(vulkan)
    if not hold.held_bytes:
        return None
    atexit.register(hold.close)
    return hold
