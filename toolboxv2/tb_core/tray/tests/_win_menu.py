"""Reads and clicks the tray menu on Windows (also inside Wine), like a person: right click, then the entry."""
import ctypes
import time
from ctypes import wintypes

U = ctypes.WinDLL("user32", use_last_error=True)
U.SendMessageW.restype = ctypes.c_ssize_t
U.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
U.PostMessageW.argtypes = [wintypes.HWND, wintypes.UINT, ctypes.c_size_t, ctypes.c_ssize_t]
U.GetMenuItemCount.argtypes = [ctypes.c_void_p]
U.GetMenuStringW.argtypes = [ctypes.c_void_p, wintypes.UINT, wintypes.LPWSTR, ctypes.c_int, wintypes.UINT]
MN_GETHMENU, WM_RBUTTONUP, TRAY_MESSAGE, BY_POSITION = 0x01E1, 0x0205, 0x0400 + 11, 0x400      # pystray: WM_USER + 11
ENTER, ESC, RIGHT, DOWN = 0x0D, 0x1B, 0x27, 0x28


def icon_processes():
    """Every process that shows an icon made by pystray."""
    return sorted({p for _, name, p in _windows() if "SystemTrayIcon" in name})


def _windows():
    out = []
    kind = ctypes.WINFUNCTYPE(wintypes.BOOL, wintypes.HWND, wintypes.LPARAM)

    def one(hwnd, _):
        name, pid = ctypes.create_unicode_buffer(256), wintypes.DWORD()
        U.GetClassNameW(hwnd, name, 256)
        U.GetWindowThreadProcessId(hwnd, ctypes.byref(pid))
        out.append((hwnd, name.value, pid.value))
        return True
    U.EnumWindows(kind(one), 0)
    return out


def _wait(pred, timeout, what):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if v := pred():
            return v
        time.sleep(0.1)
    raise AssertionError(f"{what}: not within {timeout} s")


def threads(pid):
    """(thread of the icon window, first thread of the process = the main thread)"""
    import psutil
    K = ctypes.WinDLL("kernel32")
    K.OpenThread.restype = ctypes.c_void_p
    K.GetThreadTimes.argtypes = [ctypes.c_void_p] + [ctypes.POINTER(ctypes.c_uint64)] * 4
    K.CloseHandle.argtypes = [ctypes.c_void_p]
    born = {}
    for t in psutil.Process(pid).threads():
        handle, times = K.OpenThread(0x0040, False, t.id), [ctypes.c_uint64() for _ in range(4)]
        if handle and K.GetThreadTimes(handle, *map(ctypes.byref, times)):
            born[t.id] = times[0].value
        if handle:
            K.CloseHandle(handle)
    return U.GetWindowThreadProcessId(icon_windows(pid)[0], None), min(born, key=born.get)


def icon_windows(pid):
    """The windows pystray makes for its icon in this process."""
    return [h for h, name, p in _windows() if p == pid and "SystemTrayIcon" in name]


def _popups():
    return [h for h, name, _ in _windows() if name == "#32768" and U.IsWindowVisible(h)]


def _to_front(hwnd):
    """A real click on the icon allows it to come to the front; our message does not. Else the keys go to another window."""
    U.SystemParametersInfoW(0x2001, 0, None, 0)                         # SPI_SETFOREGROUNDLOCKTIMEOUT: none
    me, other = ctypes.WinDLL("kernel32").GetCurrentThreadId(), U.GetWindowThreadProcessId(U.GetForegroundWindow(), None)
    U.AttachThreadInput(me, other, True)
    U.SetForegroundWindow(hwnd)
    U.AttachThreadInput(me, other, False)


def open_menu(pid):
    U.SetCursorPos(400, 400)
    before = set(_popups())
    _to_front(icon_windows(pid)[0])
    for hwnd in icon_windows(pid):
        U.PostMessageW(hwnd, TRAY_MESSAGE, 0, WM_RBUTTONUP)
        try:
            return _wait(lambda: [h for h in _popups() if h not in before], 3, "menu opens")[0]
        except AssertionError:
            continue
    raise AssertionError("no icon window answers the right click")


def labels(popup):
    menu, out = U.SendMessageW(popup, MN_GETHMENU, 0, 0), []
    for i in range(U.GetMenuItemCount(menu)):
        text = ctypes.create_unicode_buffer(512)
        U.GetMenuStringW(menu, i, text, 512, BY_POSITION)
        out.append(text.value)
    return out


def _key(code):
    U.keybd_event(code, 0, 0, 0)
    U.keybd_event(code, 0, 2, 0)
    time.sleep(0.15)


def click(pid, entries, *way):
    """click(pid, <entries of `tb tray menu --json`>, "Prozesse", "ruhe", "Stoppen"): right click, arrow keys, Enter.

    Not by the labels of the open menu: in Wine another process cannot read them.
    """
    open_menu(pid)
    front = wintypes.DWORD()
    U.GetWindowThreadProcessId(U.GetForegroundWindow(), ctypes.byref(front))
    print("keys go to", front.value, "the icon is", pid, flush=True)
    first = True
    for n, part in enumerate(way, 1):
        rows = [e for e in entries if e["label"]]                       # the arrow keys pass over separators
        fits = [k for k, e in enumerate(rows) if part in e["label"]]
        assert fits, f"no entry {part!r}: {[e['label'] for e in rows]}"
        i = min(fits, key=lambda k: not rows[k]["label"].startswith(part))
        for _ in range(i + first):                                      # a new menu has no marked line, a submenu has
            _key(DOWN)
        first, entries = False, rows[i].get("children") or []
        _key(ENTER if n == len(way) else RIGHT)


def read(pid):
    """Labels of the first level, [] in Wine; the menu is closed again."""
    popup = open_menu(pid)
    rows = labels(popup)
    _key(ESC)
    _wait(lambda: popup not in _popups(), 5, "menu closes")
    return rows


def messages():
    """What Windows itself keeps of the messages it showed (its notification centre)."""
    import os
    import shutil
    import sqlite3
    import tempfile
    from pathlib import Path
    folder = Path(os.environ["LOCALAPPDATA"], "Microsoft", "Windows", "Notifications")
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as copy:
        for file in folder.glob("wpndatabase.db*"):
            try:
                shutil.copy(file, copy)
            except OSError as e:
                print(file.name, e, flush=True)
        db = sqlite3.connect(Path(copy, "wpndatabase.db"))
        try:
            return [bytes(x).decode("utf-8", "replace") if isinstance(x, bytes) else str(x)
                    for x, in db.execute("select Payload from Notification where Type = 'toast'")]
        finally:
            db.close()


def shown(text):
    return any(text in m for m in messages())
