"""An application with the whole terminal, and ways back that do not depend on it (specs.md §2, "Zurück aus dem Terminal").

It gets a terminal of its own, everything passes through here. So three Ctrl+C end it even when it hangs, and F6 leaves
it: it goes on while the menu is shown, F6 leads back. One at a time; it lives as long as this CLI.
"""
import os
import re
import signal
import subprocess
import sys
import threading
import time

from toolboxv2.utils.system.terminal import TerminalPopen

from ..lang import T
from ..cliAdapter import ToolError

TIMES, WITHIN, KEEP = 3, 2.0, 1 << 18
TIMES_THERE = 6                                     # the CLI of a device ends its own applications with 3
WINDOWS = sys.platform == "win32"
# Keys as bytes, also the way terminals send them once a program has switched on the kitty or xterm key protocol.
_CTRL_C = re.compile(rb"\x03|\x1b\[99;5(?::1)?u|\x1b\[27;5;99~")
_LEAVE = re.compile(rb"\x1b\[17(?:;1(?::1)?)?~|\x1b6|\x1b\[54;3(?::1)?u|\x1b\[27;3;54~")          # F6, Alt+6
_BROWSER = re.compile(rb"\x1b\[18(?:;1(?::1)?)?~|\x1b7|\x1b\[55;3(?::1)?u|\x1b\[27;3;55~")        # F7, Alt+7
# Switches of a terminal: taken back when the menu comes, set again on the way back.
_MODE = re.compile(rb"\x1b\[(?:\?([\d;]+)([hl])|>(\d+)u|(<)\d*u|>4;?(\d*)m)")
_SCREEN = ("47", "1047", "1049")
_USUAL = {"25": b"h", "7": b"h"}                    # cursor and line wrap are on, everything else is off
# Questions to the terminal: asked again on the way back, the answer would look like typed.
_QUESTION = re.compile(rb"\x1b\[\??[56]n|\x1b\[[>=]?0?c|\x1b\[\?u|\x1b\[\?\d+\$p|\x1b\]\d+;\?(?:\x07|\x1b\\)")
_CODES = re.compile(rb"\x1b\[[^@-~]*[@-~]|\x1b\][^\x07\x1b]*(?:\x07|\x1b\\)")
ALONE = "import sys; sys.path = [p for p in sys.path if p]; "      # python -c would import from the folder one is in
CTTY = "" if WINDOWS else "import fcntl, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0); "


class Code(int):
    """Exit code. early: nobody has to press Enter for the menu (it was pressed already, or the application goes on)."""
    early = False


class _Presses:
    def __init__(self, times=TIMES):
        self.at, self.times = [], times

    def add(self, count=1):
        now = time.monotonic()
        self.at = [t for t in self.at if now - t < WITHIN] + [now] * count

    @property
    def enough(self):
        return len(self.at) >= self.times


# ---------------------------------------------------------------- the one application

_current = None


def current():
    """The application that has been left: running, or ended and not looked at yet. None without one."""
    return _current


def running():
    return _current if _current and _current.code is None else None


def run(argv, env, name, browser=None, leave=True, done=None):
    """argv starts with a Python that runs CTTY first. -> exit code; ToolError when the person ended it.

    browser() -> text: what F7 does, for a device. leave=False: there is no menu to go back to, F6 belongs to the
    application. done(code, output): told the end; the menu then comes back without waiting for Enter.
    """
    global _current
    if running():
        raise ToolError(T("{0} läuft noch und muss zuerst geschlossen werden", _current.name))
    if WINDOWS and not _has_winpty():
        return _shared(argv, env, name)
    keys = [T("F6 zurück ins Menü, es läuft weiter")] * leave + [T("F7 Browser")] * bool(browser)
    print("── " + " · ".join([name, *keys, T("{0}× Strg+C beendet", TIMES_THERE if done else TIMES)]) + " ──", flush=True)
    _current = Session(argv, env, name, browser, leave, done)
    return attach()


def attach():
    """Shows the application until it ends or is left. -> exit code"""
    global _current
    s = _current
    if s is None:
        raise ToolError(T("Es läuft keine Anwendung"))
    left = s.show()
    if left:
        code = Code(0)
        code.early = True
        return code
    _current = None
    if s.aborted:
        raise ToolError(T("{0} abgebrochen", s.name))
    code = Code(s.code)
    code.early = s.early
    if s.done:
        s.done(code, s.kept.decode("utf-8", "replace"))
        code.early = code.early or not code
    return code


def close():
    """Ends the application, if there is one."""
    global _current
    s, _current = _current, None
    if s and s.code is None:
        s.end()


class Session:
    def __init__(self, argv, env, name, browser=None, leave=True, done=None):
        self.browser, self.leave, self.done, self.opening = browser, leave, done, False
        self.name, self.code, self.aborted, self.early = name, None, False, False
        self.lock, self.shown, self.modes, self.kept, self.cut, self.half = threading.Lock(), False, {}, b"", False, b""
        self.keys_mode, self.seen = b"", False
        self.side = (_WindowsSide if WINDOWS else _PosixSide)(argv, env)
        self.size = self.side.size()
        self.reader = threading.Thread(target=self._read, daemon=True)
        self.reader.start()

    # what it writes

    def _read(self):
        while True:
            ended = self.side.ended()
            data = self.side.read()
            if data:
                with self.lock:
                    self._took(data)
            elif ended:
                break
        self.code = self.side.code()

    @property
    def screen(self):
        """Has it switched to a screen of its own?"""
        return any(self.modes.get(m) == b"h" for m in _SCREEN)

    def _took(self, data):
        text, whole = self.half + data, self.screen
        self.half = (re.search(rb"\x1b[^A-Za-z~]{0,40}$", text) or [b""])[0]
        for m in _MODE.finditer(text):
            if m.end() <= len(text) - len(data):
                continue
            for mode in m[1].decode().split(";") if m[1] else ():
                self.modes[mode] = m[2]
            if m[3] or m[4] or m[5] is not None:
                self.keys_mode = b"" if m[4] or m[5] == b"" else m[0]
        if self.screen and not whole:
            self.kept, self.cut = b"", False        # from here on the whole picture is kept
        if self.shown:
            self.side.put(data)
        elif b"\x1b[6n" in data:
            self.side.write(b"\x1b[1;1R")           # where the cursor is: it must not wait for an answer
        self.kept += data
        if len(self.kept) > KEEP:
            self.kept, self.cut = self.kept[-KEEP:], True

    # to the front and back

    def _front(self, again):
        """The picture as it was: its switches, the last lines or the whole screen, and a new size makes it draw again."""
        with self.lock:
            self.shown = True
            if again:
                self.side.put(b"\x1b[2J\x1b[H")     # what a terminal still shows of it differs from one to the other
            self.side.put(b"".join(b"\x1b[?%s%s" % (m.encode(), v) for m, v in self.modes.items()
                                   if v != _USUAL.get(m, b"l")) + self.keys_mode)
            if not (self.cut and self.screen):      # too much for a repetition: only the new size helps
                self.side.put(_QUESTION.sub(b"", self.kept))

    def _back(self):
        with self.lock:
            self.shown = False
            if not self.screen:                     # one screen full is enough, the rest is above it already
                self.kept = b"\n".join(self.kept.split(b"\n")[-self.size[0]:])
            self.side.put(b"".join(b"\x1b[?%s%s" % (m.encode(), _USUAL.get(m, b"l")) for m, v in self.modes.items()
                                   if v != _USUAL.get(m, b"l")) + (b"\x1b[<u\x1b[>4m" if self.keys_mode else b"") + b"\x1b[0m")

    def _redraw(self):
        """A new size makes every program with a screen of its own draw again."""
        rows, columns = self.side.size()
        try:
            self.side.resize((max(1, rows - 1), columns))
            time.sleep(0.05)
            self.side.resize((rows, columns))
        except OSError:                             # it has just ended
            pass

    def _say(self, text, seconds=0):
        """In the last lines, over the picture of the application; after some seconds it draws itself again."""
        rows, columns = self.side.size()
        text, lines = "".join(c for c in text if c.isprintable()), []
        while text and len(lines) < rows:
            lines.append(_fit(text, columns - 1))
            text = text[len(lines[-1]):]
        with self.lock:
            if self.shown:
                self.side.put(b"\x1b7" + b"".join(b"\x1b[%d;1H\x1b[0;7m%s\x1b[0m\x1b[K" % (n, line.encode())
                                                 for n, line in enumerate(lines, rows - len(lines) + 1)) + b"\x1b8")
            elif seconds:
                print(" ".join(lines), flush=True)  # left meanwhile: the menu shows it with its other messages
        if seconds:
            time.sleep(seconds)
            if self.shown and self.code is None:
                self._redraw()

    def _open(self):
        self._say(T("{0}: Oberfläche wird im Browser geöffnet …", self.name))
        try:
            text = self.browser()
        except Exception as e:                      # the connection itself goes on
            text = str(e) or type(e).__name__
        self.opening = False
        self._say(text, 6 if len(text) < 100 else 15)

    def show(self):
        """-> True when it was left and goes on."""
        again, presses, left = self.seen, _Presses(TIMES_THERE if self.done else TIMES), False
        self.seen = True
        with self.side.raw():
            self._front(again)
            if again and self.code is None:
                self._redraw()
            try:
                while self.reader.is_alive() and not left:
                    if (size := self.side.size()) != self.size:
                        self.size = size
                        self.side.resize(size)
                    keys = self.side.keys(0.05)
                    if keys is None:                # our own terminal is gone
                        self.aborted = True
                        break
                    if self.browser and _BROWSER.search(keys):
                        keys = _BROWSER.sub(b"", keys)
                        if not self.opening:
                            self.opening = True
                            threading.Thread(target=self._open, daemon=True).start()
                    if self.leave and (m := _LEAVE.search(keys)):
                        keys, left = keys[:m.start()], True
                    presses.add(len(_CTRL_C.findall(keys)))
                    if presses.enough:
                        self.aborted, left = True, False
                        break
                    if self.leave:
                        keys = keys.replace(b"\x1b[17;2~", b"\x1b[17~")
                    if self.browser:
                        keys = keys.replace(b"\x1b[18;2~", b"\x1b[18~")
                    self.side.write(keys)
                if self.aborted:
                    self.end()
                    while self.side.keys(0.5):
                        pass                        # further Ctrl+C must not end the menu as well
            finally:
                self._back()
            if not left and not self.aborted:       # an Enter that came too late for it answers "Enter zurück zum Menü"
                self.early = bool(re.search(rb"[\r\n]", self.side.unread()))
        if not left:
            self.side.close()
        return left

    def end(self):
        self.side.end()
        self.reader.join(3)
        if self.code is None:
            self.code = -1


# ---------------------------------------------------------------- the two systems

class _PosixSide:
    def __init__(self, argv, env):
        import pty
        import termios
        self.main, self.sub = pty.openpty()
        termios.tcsetattr(self.sub, termios.TCSANOW, termios.tcgetattr(0))
        self.resize(self.size())
        self.waiting = b""
        self.p = subprocess.Popen(argv, env=env, stdin=self.sub, stdout=self.sub, stderr=self.sub, start_new_session=True)
        os.set_blocking(self.main, False)           # an application that reads nothing must not stop the way back

    def raw(self):
        import contextlib
        import termios
        import tty

        @contextlib.contextmanager
        def raw():
            before = termios.tcgetattr(0)
            tty.setraw(0)
            try:
                yield
            finally:
                termios.tcsetattr(0, termios.TCSADRAIN, before)
        return raw()

    def size(self):
        return tuple(reversed(os.get_terminal_size(0)))

    def resize(self, size):
        import fcntl
        import struct
        import termios
        fcntl.ioctl(self.main, termios.TIOCSWINSZ, struct.pack("HHHH", *size, 0, 0))

    def read(self):
        """`sub` stays open here, so there is no end of file: the end is ended() and nothing left."""
        import select
        try:
            return os.read(self.main, 1 << 16) if select.select([self.main], [], [], 0.05)[0] else b""
        except (BlockingIOError, OSError):
            return b""

    def ended(self):
        return self.p.poll() is not None

    def code(self):
        return self.p.wait()

    def keys(self, seconds):
        import select
        if self.waiting:
            self.write(b"")
        if not select.select([0], [], [], seconds)[0]:
            return b""
        return os.read(0, 1 << 16) or None

    def write(self, data):
        self.waiting = (self.waiting + data)[-(1 << 16):]
        try:
            while self.waiting:
                self.waiting = self.waiting[os.write(self.main, self.waiting):]
        except OSError:                             # full: the rest with the next keys
            pass

    def put(self, data):
        while data:
            data = data[os.write(1, data):]

    def unread(self):
        """Keys it did not read any more. From here on Enter is the end of a line, as our own input() needs it."""
        import termios
        import tty
        mode = termios.tcgetattr(0)
        mode[0] |= termios.ICRNL
        termios.tcsetattr(0, termios.TCSANOW, mode)
        self.waiting += self.keys(0) or b""
        try:
            os.set_blocking(self.sub, False)
            tty.setraw(self.sub, termios.TCSANOW)   # the default would throw the keys away
            return os.read(self.sub, 1 << 16) + self.waiting
        except OSError:
            return self.waiting

    def end(self):
        """The application and what it started, but no service it left running: those have a session of their own."""
        import psutil

        def members():
            out = []
            for q in psutil.process_iter():
                try:
                    if os.getsid(q.pid) == self.p.pid:
                        out.append(q)
                except (OSError, psutil.Error):
                    continue
            return out
        for send in ("terminate", "kill"):
            for q in members():
                try:
                    getattr(q, send)()
                except psutil.Error:
                    continue
            end = time.monotonic() + 1.5
            while time.monotonic() < end and self.p.poll() is None:
                time.sleep(0.05)

    def close(self):
        os.close(self.main)
        os.close(self.sub)


def _fit(text, width):
    from prompt_toolkit.utils import get_cwidth
    while get_cwidth(text) > width:
        text = text[:-1]
    return text


def _has_winpty():
    try:
        import winpty       # noqa: F401
    except ImportError:
        return False
    return True


class _WindowsSide:
    """ConPTY through pywinpty on the side of the application, the console API on ours."""

    def __init__(self, argv, env):
        import ctypes
        from ctypes import wintypes

        import winpty
        self.k = ctypes.WinDLL("kernel32", use_last_error=True)
        self.k.GetStdHandle.restype = wintypes.HANDLE
        self.k.CreateFileW.restype = wintypes.HANDLE
        share, both = 3, 0xC0000000
        self.input, self.screen = (wintypes.HANDLE(self.k.CreateFileW(n, both, share, None, 3, 0, None))
                                   for n in ("CONIN$", "CONOUT$"))
        rows, columns = self.size()
        self.pty, self.first = winpty.PTY(columns, rows), b""
        self.pty.spawn(argv[0], cmdline=" " + subprocess.list2cmdline(argv[1:]), cwd=os.getcwd(),
                       env="\0".join(f"{k}={v}" for k, v in env.items()) + "\0")

    def raw(self):
        import contextlib
        import ctypes

        @contextlib.contextmanager
        def raw():
            before = []
            # input: keys as a terminal sends them, no line and no Ctrl+C of the console; output: escape codes work
            for handle, change in ((self.input, lambda m: 0x200), (self.screen, lambda m: m | 0x1 | 0x4 | 0x8)):
                mode = ctypes.c_ulong()
                if self.k.GetConsoleMode(handle, ctypes.byref(mode)):
                    before.append((handle, mode.value))
                    self.k.SetConsoleMode(handle, change(mode.value))
            try:
                yield
            finally:
                for handle, mode in before:
                    self.k.SetConsoleMode(handle, mode)
        return raw()

    def size(self):
        return tuple(reversed(os.get_terminal_size()))

    def resize(self, size):
        import winpty
        try:
            self.pty.set_size(size[1], size[0])
        except winpty.WinptyError:                  # it has just ended
            pass

    def read(self):
        """After the end ConPTY may still send the last picture: only a quiet moment is the end."""
        import winpty
        for _ in range(20 if self.ended() else 5):
            try:
                if data := self.pty.read(blocking=False):
                    # win32 key codes: asked for by ConPTY, but only plain ones are understood here
                    return self._begin(data.encode("utf-8", "surrogatepass").replace(b"\x1b[?9001h", b""))
            except winpty.WinptyError:              # closed
                pass
            time.sleep(0.01)
        return b""

    def _begin(self, data):
        """ConPTY clears the screen before the application says anything: the line how to come back stays until then."""
        if self.first is None:
            return data
        self.first += data
        if b"\x1b[6n" not in self.first and not _CODES.sub(b"", self.first).strip():
            return b""
        data, self.first = self.first, None
        return data

    def ended(self):
        return not self.pty.isalive()

    def code(self):
        return self.pty.get_exitstatus() or 0

    def keys(self, seconds):
        import ctypes

        class Key(ctypes.Structure):
            _fields_ = [("type", ctypes.c_ushort), ("_", ctypes.c_ushort), ("down", ctypes.c_int),
                        ("repeat", ctypes.c_ushort), ("code", ctypes.c_ushort), ("scan", ctypes.c_ushort),
                        ("char", ctypes.c_ushort), ("state", ctypes.c_ulong)]
        end, count = time.monotonic() + seconds, ctypes.c_ulong()
        while True:
            if not self.k.GetNumberOfConsoleInputEvents(self.input, ctypes.byref(count)):
                return None
            if count.value:
                break
            if time.monotonic() > end:
                return b""
            time.sleep(0.01)
        rows = (Key * min(count.value, 1024))()
        self.k.ReadConsoleInputW(self.input, rows, len(rows), ctypes.byref(count))
        units = []
        for k in rows[:count.value]:
            if k.type == 1 and k.down:
                if k.char:
                    units += ([27] if k.code and k.state & 2 and k.char < 128 else []) + [k.char] * k.repeat    # Alt
                elif k.code in (0x75, 0x76):        # a console that does not translate F6 and F7
                    units += b"\x1b[%d%s~" % (k.code - 0x64, b";2" if k.state & 0x10 else b"")
        text = b"".join(u.to_bytes(2, "little") for u in units).decode("utf-16-le", "replace")
        return text.encode("utf-8")

    def write(self, data):
        import winpty
        if data:
            try:
                self.pty.write(data.decode("utf-8", "replace"))
            except winpty.WinptyError:              # it has just ended
                pass

    def put(self, data):
        import codecs
        import ctypes
        self.decoder = getattr(self, "decoder", None) or codecs.getincrementaldecoder("utf-8")("replace")
        raw = self.decoder.decode(data).encode("utf-16-le", "replace")
        while raw:
            part, raw = raw[:16000], raw[16000:]
            self.k.WriteConsoleW(self.screen, part, len(part) // 2, ctypes.byref(ctypes.c_ulong()), None)

    def unread(self):
        return b""

    def end(self):
        subprocess.run(["taskkill", "/T", "/F", "/PID", str(self.pty.pid)], capture_output=True)

    def close(self):
        for handle in (self.input, self.screen):
            self.k.CloseHandle(handle)
        self.pty = None


def _shared(argv, env, name):
    """Windows without pywinpty: the console is shared, so the application can only be ended, not left.

    Ctrl+C is watched as signal and as key, the latter only while this window is in front.
    """
    import ctypes
    import msvcrt
    print(T("── {0} · {1}× Strg+C beendet und führt zurück ins Menü ──", name, TIMES))
    print(T("   Damit F6 sie verlassen kann, ohne sie zu beenden: uv pip install pywinpty"), flush=True)
    user, kernel = ctypes.windll.user32, ctypes.windll.kernel32
    presses, window, held, last = _Presses(), user.GetForegroundWindow(), False, 0.0

    def press(*_):
        nonlocal last
        if time.monotonic() - last > 0.1:       # one press can arrive as signal and as key
            last = time.monotonic()
            presses.add()
    modes = []
    for n in (-10, -11):
        handle, mode = kernel.GetStdHandle(n), ctypes.c_ulong()
        if kernel.GetConsoleMode(handle, ctypes.byref(mode)):
            modes.append((handle, mode.value))
    before = signal.signal(signal.SIGINT, press)
    try:
        p = TerminalPopen(argv, env=env)
        while p.poll() is None and not presses.enough:
            down = (user.GetForegroundWindow() == window and bool(user.GetAsyncKeyState(0x11) & 0x8000)
                    and bool(user.GetAsyncKeyState(0x43) & 0x8000))
            if down and not held:
                press()
            held = down
            time.sleep(0.03)
        aborted = p.poll() is None
        if aborted:
            subprocess.run(["taskkill", "/T", "/F", "/PID", str(p.pid)], capture_output=True)
            time.sleep(0.5)
            while msvcrt.kbhit():
                msvcrt.getwch()
        code = p.wait()
    finally:
        signal.signal(signal.SIGINT, before)
        for handle, mode in modes:
            kernel.SetConsoleMode(handle, mode)
    if aborted:
        raise ToolError(T("{0} abgebrochen", name))
    return Code(code)
