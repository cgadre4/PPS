"""The window hook (ui/win32.py): Win32 window subclassing, exercised on a plain STATIC window made with ctypes. Also
what stands in for its keys where there is no hook."""
import ctypes
import os
import sys

import pytest
import taichi as ti

from conftest import REAL_DIALOGS
from particle_mesh.ui import win32 as WH
from particle_mesh.ui.input import GGUI_KEYS, KeyEdges
from particle_mesh.ui.kit.events import KeyPress, Wheel

windows_only = pytest.mark.skipif(sys.platform != "win32", reason="the hook is Windows-only")

TITLE = "pps window hook test"


@pytest.fixture
def hwnd():
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32")
    user32.CreateWindowExW.argtypes = [wintypes.DWORD, wintypes.LPCWSTR, wintypes.LPCWSTR, wintypes.DWORD,
                                       ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, wintypes.HWND,
                                       wintypes.HMENU, wintypes.HINSTANCE, wintypes.LPVOID]
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.DestroyWindow.argtypes = [wintypes.HWND]
    h = user32.CreateWindowExW(0, "STATIC", TITLE, 0, 0, 0, 64, 64, None, None, None, None)
    assert h
    yield h
    user32.DestroyWindow(h)


def _send(hwnd, msg, wparam=0, lparam=0):
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32")
    user32.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPARAM]
    user32.SendMessageW.restype = ctypes.c_ssize_t
    return user32.SendMessageW(hwnd, msg, wparam, lparam)


def _wheel(hwnd, delta):
    _send(hwnd, WH.WM_MOUSEWHEEL, (delta & 0xFFFF) << 16)


@windows_only
def test_find_window_by_title_in_this_process(hwnd):
    assert WH.find_window(TITLE) == hwnd
    assert WH.find_window(TITLE + " (missing)") is None
    assert WH.attach(TITLE + " (missing)") is None


@windows_only
def test_hook_counts_notches_both_ways(hwnd):
    hook = WH.attach(TITLE)
    assert hook is not None
    _wheel(hwnd, 120)
    _wheel(hwnd, 240)
    assert hook.take_wheel() == (3.0, 0.0, 0.0)
    assert hook.take_wheel() == Wheel()                       # take_wheel() clears
    _wheel(hwnd, -120)
    _wheel(hwnd, 60)                                # high-resolution wheels send fractions of a notch
    assert hook.take_wheel() == (-0.5, 0.0, 0.0)
    hook.detach()
    _wheel(hwnd, 120)
    assert hook.take_wheel() == Wheel()


@windows_only
@pytest.mark.parametrize("down,sorted_to", [
    ((), "plain"), ((WH.VK_CONTROL,), "ctrl"), ((WH.VK_SHIFT,), "shift"), ((WH.VK_CONTROL, WH.VK_SHIFT), "ctrl"),
    ((WH.VK_CONTROL, WH.VK_ALT), "plain"), ((WH.VK_CONTROL, WH.VK_ALT, WH.VK_SHIFT), "shift")])
def test_hook_sorts_the_wheel_by_the_keys(hwnd, down, sorted_to):
    """Of both sides of the keyboard: GetKeyState(VK_CONTROL) knows either. What the message itself says is of no interest."""
    hook = WH.attach(TITLE)
    hook._key_state = lambda code: -32768 if code in down else 1
    _wheel(hwnd, 120)
    _send(hwnd, WH.WM_MOUSEWHEEL, 60 << 16 | 0x8)               # with MK_CONTROL, as two fingers on a touchpad send it
    hook.detach()
    assert hook.take_wheel() == Wheel(**{sorted_to: 1.5})


@windows_only
def test_hook_passes_every_message_on(hwnd):
    """The subclass must chain to the original window procedure (GLFW's, in the app)."""
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32")
    user32.GetWindowTextW.argtypes = [wintypes.HWND, wintypes.LPWSTR, ctypes.c_int]
    hook = WH.attach(TITLE)
    text = ctypes.create_unicode_buffer("renamed through the hook")
    WM_SETTEXT = 0x000C
    _send(hwnd, WM_SETTEXT, 0, ctypes.addressof(text))
    buf = ctypes.create_unicode_buffer(64)
    user32.GetWindowTextW(hwnd, buf, 64)
    assert buf.value == "renamed through the hook"
    hook.detach()


@windows_only
def test_closing_the_window_is_for_the_program_to_do():
    """However long the last frame was. Once the hook is gone the window closes as any other."""
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32")
    user32.IsWindow.restype = wintypes.BOOL
    user32.CreateWindowExW.restype = wintypes.HWND
    user32.IsWindow.argtypes = [wintypes.HWND]
    h = user32.CreateWindowExW(0, "STATIC", TITLE + " 3", 0, 0, 0, 8, 8, None, None, None, None)
    hook = WH.attach(TITLE + " 3")
    assert not hook.take_close()
    for _ in range(2):
        assert _send(h, WH.WM_CLOSE) == 0
        assert hook.take_close() and not hook.take_close() and user32.IsWindow(h)
    hook.detach()
    _send(h, WH.WM_CLOSE)
    assert not hook.take_close() and not user32.IsWindow(h)


@windows_only
def test_hook_detaches_when_the_window_is_destroyed():
    from ctypes import wintypes
    user32 = ctypes.WinDLL("user32")
    user32.CreateWindowExW.restype = wintypes.HWND
    h = user32.CreateWindowExW(0, "STATIC", TITLE + " 2", 0, 0, 0, 8, 8, None, None, None, None)
    hook = WH.attach(TITLE + " 2")
    assert hook._attached
    user32.DestroyWindow(wintypes.HWND(h))
    assert not hook._attached                       # WM_NCDESTROY removed the subclass


def _press(hwnd, code, repeat=False):
    _send(hwnd, WH.WM_KEYDOWN, code, 1 | (WH.WAS_DOWN if repeat else 0))


@pytest.fixture
def modifiers():
    """modifiers(*codes): this thread's keyboard has these keys down, and no others."""
    user32 = ctypes.WinDLL("user32")
    before = (ctypes.c_ubyte * 256)()
    user32.GetKeyboardState(before)

    def hold(*codes):
        state = (ctypes.c_ubyte * 256)()
        for code in codes:
            state[code] = 0x80
        user32.SetKeyboardState(state)
    hold()
    yield hold
    user32.SetKeyboardState(before)


@windows_only
def test_hook_reports_keys_by_name(hwnd, modifiers):
    """Letters, digits, F-keys and signs, in order, each time the message says so."""
    hook = WH.attach(TITLE)
    for code in (0x41, 0x31, 0x70, 0xBE, 0x6B, 0x2E, 0xBA):         # A, 1, F1, '.', numpad +, Delete, one that varies
        _press(hwnd, code)
    _press(hwnd, 0x4E)
    _press(hwnd, 0x4E, repeat=True)
    assert hook.take_keys() == [*map(KeyPress, ("a", "1", "f1", "period", "plus", "delete", "n")),
                                KeyPress("n", repeat=True)]
    assert hook.take_keys() == []
    hook.detach()


@windows_only
def test_hook_reports_modifiers(hwnd, modifiers):
    hook = WH.attach(TITLE)
    modifiers(WH.VK_CONTROL)
    _press(hwnd, 0x5A)
    modifiers(WH.VK_CONTROL, WH.VK_SHIFT)
    _press(hwnd, 0x5A)
    modifiers(WH.VK_CONTROL, WH.VK_ALT)             # AltGr + Q, which types "@" in Germany
    _press(hwnd, 0x51)
    assert hook.take_keys() == [KeyPress("z", ctrl=True), KeyPress("z", ctrl=True, shift=True)]
    assert not hook.ctrl_held()
    modifiers(WH.VK_CONTROL)                        # Windows sets it for either of the two keys
    assert hook.ctrl_held()
    modifiers()
    assert not hook.ctrl_held()
    hook.detach()


@windows_only
def test_hook_collects_text(hwnd):
    hook = WH.attach(TITLE)
    for character in "1.5?\r\x1b\u00e9":             # Enter and Esc are keys, not text
        _send(hwnd, WH.WM_CHAR, ord(character))
    assert hook.take_text() == "1.5?\u00e9" and hook.take_text() == ""
    for _ in range(300):                            # nobody may read it for a long time
        _send(hwnd, WH.WM_CHAR, ord("x"))
        _press(hwnd, 0x41, repeat=True)
    assert len(hook.take_text()) == len(hook.take_keys()) == WH._MAX_PENDING
    hook.detach()


@windows_only
def test_hook_notes_that_the_focus_is_gone(hwnd, modifiers):
    """The key that is held comes up in the other window, and this one never hears of it."""
    hook = WH.attach(TITLE)
    modifiers(WH.VK_CONTROL)
    assert hook.ctrl_held() and not hook.take_focus_loss()
    _send(hwnd, WH.WM_KILLFOCUS)
    assert not hook.ctrl_held() and hook.take_focus_loss() and not hook.take_focus_loss()
    _send(hwnd, WH.WM_SETFOCUS)
    assert hook.ctrl_held() and not hook.take_focus_loss()
    hook.detach()


def test_without_a_hook_the_edges_of_the_keys_do():
    """The same names and modifiers, for everything that GGUI can report."""
    held = set()
    window = type("Window", (), {"is_pressed": staticmethod(held.__contains__)})
    keys = KeyEdges(window, (*GGUI_KEYS, ti.ui.CTRL, ti.ui.SHIFT, ti.ui.LMB))

    def presses(*down):
        held.clear()
        held.update(down)
        keys.update()
        return keys.presses()
    assert presses(ti.ui.LMB, ti.ui.CTRL) == []
    assert presses(ti.ui.CTRL, "z") == [KeyPress("z", ctrl=True)]
    assert presses(ti.ui.CTRL, ti.ui.SHIFT, "z", "y") == [KeyPress("y", ctrl=True, shift=True)]
    assert presses() == []
    assert {press.key for press in presses(*GGUI_KEYS)} == set(GGUI_KEYS.values()) <= set(WH.KEY_NAMES.values())


@windows_only
def test_a_file_dialog_that_does_not_open_is_an_error(monkeypatch):
    """Windows takes the structure only at the size that commdlg.h gives it. (With the right one a dialog would open.)"""
    folder, right = os.getcwd(), WH._open_file_name()
    assert ctypes.sizeof(right) == (152 if ctypes.sizeof(ctypes.c_void_p) == 8 else 88)
    wrong = type("Wrong", (right,), {"_fields_": [("more", ctypes.c_uint64)]})
    monkeypatch.setattr(WH, "_open_file_name", lambda: wrong)
    with pytest.raises(OSError, match="0x0001"):
        REAL_DIALOGS["ask_for_file"](None, "Choose", "Pictures", ("*.png",))
    assert os.getcwd() == folder
