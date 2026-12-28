"""How large the main monitor is."""
import ctypes
import sys

_ENUM_CURRENT_SETTINGS = 0xFFFFFFFF
_DM_PELSWIDTH, _DM_PELSHEIGHT = 0x80000, 0x100000


def _device_mode():
    """DEVMODEW of wingdi.h, with the display's part of its union."""
    from ctypes import wintypes as w

    class DeviceMode(ctypes.Structure):
        _fields_ = [("dmDeviceName", w.WCHAR * 32), ("dmSpecVersion", w.WORD), ("dmDriverVersion", w.WORD), ("dmSize", w.WORD),
                    ("dmDriverExtra", w.WORD), ("dmFields", w.DWORD), ("dmPosition", w.POINTL),
                    ("dmDisplayOrientation", w.DWORD), ("dmDisplayFixedOutput", w.DWORD), ("dmColor", w.SHORT),
                    ("dmDuplex", w.SHORT), ("dmYResolution", w.SHORT), ("dmTTOption", w.SHORT), ("dmCollate", w.SHORT),
                    ("dmFormName", w.WCHAR * 32), ("dmLogPixels", w.WORD), ("dmBitsPerPel", w.DWORD), ("dmPelsWidth", w.DWORD),
                    ("dmPelsHeight", w.DWORD), ("dmDisplayFlags", w.DWORD), ("dmDisplayFrequency", w.DWORD),
                    ("dmICMMethod", w.DWORD), ("dmICMIntent", w.DWORD), ("dmMediaType", w.DWORD), ("dmDitherType", w.DWORD),
                    ("dmReserved1", w.DWORD), ("dmReserved2", w.DWORD), ("dmPanningWidth", w.DWORD),
                    ("dmPanningHeight", w.DWORD)]
    return DeviceMode


def main_monitor() -> tuple[int, int] | None:
    """Its width and height in pixels. None: not known (not Windows, or no monitor). GetSystemMetrics would give them divided
    by the scaling of the desktop, because the process is not DPI aware."""
    if sys.platform != "win32":
        return None
    structure = _device_mode()
    mode, user32 = structure(dmSize=ctypes.sizeof(structure)), ctypes.WinDLL("user32")
    user32.EnumDisplaySettingsW.argtypes = [ctypes.c_wchar_p, ctypes.c_uint32, ctypes.POINTER(structure)]
    wanted = _DM_PELSWIDTH | _DM_PELSHEIGHT
    if not user32.EnumDisplaySettingsW(None, _ENUM_CURRENT_SETTINGS, ctypes.byref(mode)) or mode.dmFields & wanted != wanted:
        return None
    return mode.dmPelsWidth, mode.dmPelsHeight
