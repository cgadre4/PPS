"""
Input that GGUI does not report, straight from the Windows message loop: the mouse wheel, every key press with its
modifiers and repeats, typed text, that the window has lost the focus and that it is to be closed. Taichi 1.7 GGUI
(ti.ui.Window) only knows letters, arrows, Esc, Tab, Return, Backspace, Space and the modifiers, as keys that are down or not.

The window procedure of the GGUI (GLFW) window is subclassed (comctl32 SetWindowSubclass), and every message but the one
that closes the window is still passed on to GLFW. The hook runs on the thread that pumps the window's messages (the main
thread, inside GGUI's event polling), so it only takes notes; ui.input and the app read them once per frame. Elsewhere, or if
the window cannot be found, attach() returns None, and ui.input makes do with what GGUI reports. The file dialogs are here, too.
"""
import atexit
import ctypes
import os
import sys
import uuid
from collections.abc import Sequence

from particle_mesh.ui.dialogs import Dialogs
from particle_mesh.ui.kit.events import KeyPress, Wheel

WM_SETFOCUS = 0x0007
WM_KILLFOCUS = 0x0008
WM_CLOSE = 0x0010
WM_KEYDOWN = 0x0100
WM_CHAR = 0x0102
WM_MOUSEWHEEL = 0x020A
WM_NCDESTROY = 0x0082
WHEEL_DELTA = 120               # one notch
WAS_DOWN = 1 << 30              # WM_KEYDOWN's lParam: the key was down before, so this is a repeat
VK_SHIFT, VK_CONTROL, VK_ALT = 0x10, 0x11, 0x12
_SUBCLASS_ID = 0x5050           # any id unique to this hook on the window
_MAX_PENDING = 256              # keys and characters kept while nobody reads them

# Virtual key code -> name, for the keys whose code does not depend on the keyboard layout. Whatever is written on others
# arrives as text
KEY_NAMES = {
    0x08: "backspace", 0x09: "tab", 0x0D: "enter", 0x1B: "escape", 0x20: "space", 0x23: "end", 0x24: "home",
    0x25: "left", 0x26: "up", 0x27: "right", 0x28: "down", 0x2E: "delete",
    **{code: chr(code).lower() for code in (*range(0x30, 0x3A), *range(0x41, 0x5B))},       # 0-9, a-z
    **{0x70 + i: f"f{i + 1}" for i in range(24)},
    0x6B: "plus", 0x6D: "minus",                        # on the number pad
    0xBB: "plus", 0xBD: "minus", 0xBE: "period",        # VK_OEM_PLUS, _MINUS and _PERIOD: these three on any layout
}


class WindowHook:
    """Notes the wheel, the keys and the text that one window receives. Each take_*() returns what came since the last
    one."""

    def __init__(self, hwnd: int):
        from ctypes import wintypes
        self.hwnd = hwnd
        self._wheel = Wheel()
        self._keys = []
        self._text = ""
        self._focused, self._lost_focus, self._closes = True, False, False
        self._attached = False
        comctl = ctypes.WinDLL("comctl32")
        lresult = ctypes.c_ssize_t
        proc_type = ctypes.WINFUNCTYPE(lresult, wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM,
                                       ctypes.c_size_t, ctypes.c_size_t)
        self._set = comctl.SetWindowSubclass
        self._set.argtypes = [wintypes.HWND, proc_type, ctypes.c_size_t, ctypes.c_size_t]
        self._set.restype = wintypes.BOOL
        self._remove = comctl.RemoveWindowSubclass
        self._remove.argtypes = [wintypes.HWND, proc_type, ctypes.c_size_t]
        self._remove.restype = wintypes.BOOL
        self._default = comctl.DefSubclassProc
        self._default.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
        self._default.restype = lresult
        self._key_state = ctypes.WinDLL("user32").GetKeyState       # as of the message that is being handled
        self._key_state.argtypes = [ctypes.c_int]
        self._key_state.restype = ctypes.c_short
        # Keep the ctypes callback alive as long as the window may call it
        self._proc = proc_type(self._window_proc)

    def _window_proc(self, hwnd, msg, wparam, lparam, subclass_id, ref_data):
        if msg == WM_MOUSEWHEEL:
            # The high word of wParam is the signed wheel delta, in multiples of WHEEL_DELTA per notch
            self._note_wheel(ctypes.c_short((wparam >> 16) & 0xFFFF).value / WHEEL_DELTA)
        elif msg == WM_KEYDOWN:
            self._note_key(wparam, lparam)
        elif msg == WM_CHAR:
            character = chr(wparam & 0xFFFF)
            if character.isprintable() and len(self._text) < _MAX_PENDING:
                self._text += character
        elif msg in (WM_SETFOCUS, WM_KILLFOCUS):
            self._focused = msg == WM_SETFOCUS
            self._lost_focus |= not self._focused
        elif msg == WM_CLOSE:
            # There is no time limit: this runs where the frames do, so it could not help a program that hangs, and after a
            # long frame it would close without a question. Windows offers to end a window that does not answer
            self._closes = True
            return 0
        elif msg == WM_NCDESTROY:
            self.detach()
        return self._default(hwnd, msg, wparam, lparam)

    def _down(self, code):
        return self._key_state(code) < 0

    def _note_wheel(self, notches):
        """By the keys that are down, not by what the message says of them: for two fingers that spread on a touchpad Windows
        reports a wheel with Ctrl, and that is to zoom."""
        key = ("ctrl" if self._down(VK_CONTROL) and not self._down(VK_ALT) else        # with Alt it is AltGr: see below
               "shift" if self._down(VK_SHIFT) else "plain")
        self._wheel = self._wheel._replace(**{key: getattr(self._wheel, key) + notches})

    def _note_key(self, code, flags):
        name = KEY_NAMES.get(code)
        # With Alt this is AltGr, which Windows reports as Ctrl + Alt: the user types a character, "@" for example
        if name is not None and not self._down(VK_ALT) and len(self._keys) < _MAX_PENDING:
            self._keys.append(KeyPress(name, self._down(VK_CONTROL), self._down(VK_SHIFT), bool(flags & WAS_DOWN)))

    def ctrl_held(self) -> bool:
        """Whether either Ctrl key is down, as of the last message. Not for AltGr, and not in another window: this one hears
        nothing of a key that comes up there."""
        return self._focused and self._down(VK_CONTROL) and not self._down(VK_ALT)

    def attach(self) -> bool:
        self._attached = bool(self._set(self.hwnd, self._proc, _SUBCLASS_ID, 0))
        if self._attached:
            # Remove the subclass before interpreter teardown, in case the window outlives Python's callback
            atexit.register(self.detach)
        return self._attached

    def detach(self) -> None:
        if self._attached:
            self._attached = False
            self._remove(self.hwnd, self._proc, _SUBCLASS_ID)

    def take_wheel(self) -> Wheel:
        wheel, self._wheel = self._wheel, Wheel()
        return wheel

    def take_keys(self) -> list[KeyPress]:
        """The keys that went down, in order. What is still down, and what was released, is for GGUI to say."""
        keys, self._keys = self._keys, []
        return keys

    def take_focus_loss(self) -> bool:
        """Whether the user has gone to another window. GLFW lets go of all keys and buttons then."""
        lost, self._lost_focus = self._lost_focus, False
        return lost

    def take_close(self) -> bool:
        """Whether the user wants the window closed. Nothing else does it while this hook is attached."""
        closes, self._closes = self._closes, False
        return closes

    def take_text(self) -> str:
        """The characters that were typed, as the keyboard layout has them."""
        text, self._text = self._text, ""
        return text


def find_window(title: str) -> int | None:
    """HWND of this process's top-level window with the given title, or None."""
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32")
    enum_proc_type = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)
    user32.EnumWindows.argtypes = [enum_proc_type, wintypes.LPARAM]
    user32.GetWindowThreadProcessId.argtypes = [wintypes.HWND, ctypes.POINTER(wintypes.DWORD)]
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    pid = os.getpid()
    found = []

    def visit(hwnd, _):
        owner = wintypes.DWORD()
        user32.GetWindowThreadProcessId(hwnd, ctypes.byref(owner))
        if owner.value == pid:
            buf = ctypes.create_unicode_buffer(512)
            user32.GetWindowTextW(hwnd, buf, 512)
            if buf.value == title:
                found.append(hwnd)
                return False
        return True

    user32.EnumWindows(enum_proc_type(visit), 0)
    return found[0] if found else None


OFN_OVERWRITEPROMPT, OFN_HIDEREADONLY, OFN_NOCHANGEDIR, OFN_PATHMUSTEXIST, OFN_FILEMUSTEXIST = 0x2, 0x4, 0x8, 0x800, 0x1000
_COINIT_APARTMENTTHREADED = 0x2
_PICTURES = uuid.UUID("33E28130-4E1E-4676-835A-98395C3BC3BB").bytes_le          # FOLDERID_Pictures of KnownFolders.h
_MAX_PATH = 32_768              # characters


def _open_file_name():
    """OPENFILENAMEW of commdlg.h."""
    from ctypes import wintypes as w

    class OpenFileName(ctypes.Structure):
        _fields_ = [("lStructSize", w.DWORD), ("hwndOwner", w.HWND), ("hInstance", w.HINSTANCE), ("lpstrFilter", w.LPCWSTR),
                    ("lpstrCustomFilter", w.LPWSTR), ("nMaxCustFilter", w.DWORD), ("nFilterIndex", w.DWORD),
                    ("lpstrFile", w.LPWSTR), ("nMaxFile", w.DWORD), ("lpstrFileTitle", w.LPWSTR), ("nMaxFileTitle", w.DWORD),
                    ("lpstrInitialDir", w.LPCWSTR), ("lpstrTitle", w.LPCWSTR), ("Flags", w.DWORD), ("nFileOffset", w.WORD),
                    ("nFileExtension", w.WORD), ("lpstrDefExt", w.LPCWSTR), ("lCustData", w.LPARAM),
                    ("lpfnHook", ctypes.c_void_p), ("lpTemplateName", w.LPCWSTR), ("pvReserved", ctypes.c_void_p),
                    ("dwReserved", w.DWORD), ("FlagsEx", w.DWORD)]
    return OpenFileName


def ask_for_file(owner: int | None, title: str, kind: str, patterns: Sequence[str]) -> str | None:
    """
    The path of a file that the user picks in the dialog of Windows. None: the user has closed it. OSError if there is none.
    owner: the window that takes no input meanwhile. kind, patterns: "Pictures", ("*.png", "*.jpg"). Runs until the dialog
    is closed, so call it in a thread of its own: our window goes on with its frames, which also answers the messages that
    the dialog sends to its owner.
    """
    return _ask("GetOpenFileNameW", owner, title, kind, patterns, "", OFN_FILEMUSTEXIST)


def ask_to_save(owner: int | None, title: str, kind: str, patterns: Sequence[str], name: str) -> str | None:
    """The same for a file to be written. name: what stands there at first. Before one that is there is given back, Windows asks
    whether it may be replaced. A name without an ending gets that of the first pattern."""
    return _ask("GetSaveFileNameW", owner, title, kind, patterns, name, OFN_OVERWRITEPROMPT | OFN_PATHMUSTEXIST)


def _ask(function, owner, title, kind, patterns, name, flags):
    if sys.platform != "win32":
        raise OSError("only on Windows")
    dialogs, com = ctypes.WinDLL("comdlg32"), ctypes.WinDLL("ole32")
    structure, path = _open_file_name(), ctypes.create_unicode_buffer(name, _MAX_PATH)
    filters = ctypes.create_unicode_buffer("\0".join((kind, ";".join(patterns), "All files", "*.*")) + "\0")
    request = structure(lStructSize=ctypes.sizeof(structure), hwndOwner=owner, nFilterIndex=1, nMaxFile=_MAX_PATH,
                        lpstrFilter=ctypes.cast(filters, ctypes.c_wchar_p), lpstrFile=ctypes.cast(path, ctypes.c_wchar_p),
                        lpstrTitle=title, Flags=OFN_HIDEREADONLY | OFN_NOCHANGEDIR | flags,
                        lpstrDefExt=patterns[0].rpartition(".")[2])
    ask = getattr(dialogs, function)
    ask.argtypes = [ctypes.POINTER(structure)]
    folder = os.getcwd()                        # OFN_NOCHANGEDIR does nothing for this dialog, says its documentation
    started = com.CoInitializeEx(None, _COINIT_APARTMENTTHREADED) >= 0      # for the shell's extensions, which use COM
    try:
        if ask(ctypes.byref(request)):
            return path.value
        if error := dialogs.CommDlgExtendedError():
            raise OSError(f"Windows says 0x{error:04X}")
        return None
    finally:
        if started:
            com.CoUninitialize()
        os.chdir(folder)


# The real ones, for app.main() alone. The functions are looked up when they are called, so that the tests can forbid them
DIALOGS = Dialogs(open=lambda *request: ask_for_file(*request), save=lambda *request: ask_to_save(*request))


def pictures_folder() -> str:
    """Where the user keeps pictures. Only app.main() asks."""
    if sys.platform == "win32":
        path, text = ctypes.c_wchar_p(), ctypes.c_wchar_p
        shell, com = ctypes.WinDLL("shell32"), ctypes.WinDLL("ole32")
        shell.SHGetKnownFolderPath.argtypes = [ctypes.c_char_p, ctypes.c_uint32, ctypes.c_void_p, ctypes.POINTER(text)]
        com.CoTaskMemFree.argtypes = [text]
        found = shell.SHGetKnownFolderPath(_PICTURES, 0, None, ctypes.byref(path)) == 0 and path.value
        com.CoTaskMemFree(path)
        if found:
            return found
    return os.path.join(os.path.expanduser("~"), "Pictures")


def attach(title: str) -> WindowHook | None:
    """A WindowHook on this process's window with that title, or None (not Windows, no such window, or the subclass
    failed)."""
    if sys.platform != "win32":
        return None
    try:
        hwnd = find_window(title)
        if hwnd is None:
            return None
        hook = WindowHook(hwnd)
        return hook if hook.attach() else None
    except (OSError, AttributeError):
        return None
