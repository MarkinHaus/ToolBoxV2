"""A command with the whole terminal, and a way back that does not depend on it (specs.md §2, "Zurück aus dem Terminal").

Most programs with a screen of their own catch Ctrl+C, and one that hangs does not see it at all. So the keys pass
through here: every one reaches the command, and three Ctrl+C in a row end it.
"""
import os
import re
import signal
import subprocess
import sys
import time

from toolboxv2.utils.system.terminal import TerminalPopen

from ..lang import T
from ..cliAdapter import ToolError

TIMES, WITHIN = 3, 2.0
# Ctrl+C as a byte, and as terminals send it once a program has switched on the kitty or xterm key protocol.
_CTRL_C = re.compile(rb"\x03|\x1b\[99;5(?::1)?u|\x1b\[27;5;99~")
_RESET = "\x1b[<u\x1b[>4m\x1b[?1000l\x1b[?1002l\x1b[?1003l\x1b[?1004l\x1b[?1006l\x1b[?2004l\x1b[?1049l\x1b[?25h\x1b[0m"
CTTY = "import fcntl, termios; fcntl.ioctl(0, termios.TIOCSCTTY, 0); " if sys.platform != "win32" else ""


class Code(int):
    """Exit code. early: Enter was pressed while the command was ending, it answers "Enter zurück zum Menü"."""
    early = False


class _Presses:
    def __init__(self):
        self.at = []

    def add(self, count=1):
        now = time.monotonic()
        self.at = [t for t in self.at if now - t < WITHIN] + [now] * count

    @property
    def enough(self):
        return len(self.at) >= TIMES


def run(argv, env, name):
    """argv starts with a Python that runs CTTY first. -> exit code; ToolError when the person ended it."""
    print(T("── {0} · {1}× Strg+C beendet und führt zurück ins Menü ──", name, TIMES), flush=True)
    if not (_windows if sys.platform == "win32" else _posix)(p := _Started(argv, env)):
        code = Code(p.code)
        code.early = p.early
        return code
    sys.stdout.write(_RESET)
    sys.stdout.flush()
    raise ToolError(T("{0} abgebrochen", name))


class _Started:
    def __init__(self, argv, env):
        self.argv, self.env, self.code = argv, env, None
        self.early = False


def _posix(job):
    """The command gets a terminal of its own; this one is only passed through. -> ended by the person?"""
    import fcntl
    import pty
    import select
    import termios
    import tty
    before, size = termios.tcgetattr(0), None
    main, sub = pty.openpty()
    termios.tcsetattr(sub, termios.TCSANOW, before)

    def resize():
        nonlocal size
        now = fcntl.ioctl(0, termios.TIOCGWINSZ, b"\0" * 8)
        if now != size:
            size = now
            fcntl.ioctl(main, termios.TIOCSWINSZ, now)
    resize()
    aborted, presses, waiting = False, _Presses(), b""
    try:
        p = subprocess.Popen(job.argv, env=job.env, stdin=sub, stdout=sub, stderr=sub, start_new_session=True)
        os.set_blocking(main, False)            # a command that reads nothing must not stop this loop
        tty.setraw(0)
        while True:
            ended = p.poll() is not None
            ready, free, _ = select.select([main] if ended else [0, main], [main] if waiting else [], [], 0 if ended else 0.1)
            if main in ready:
                try:
                    _write(os.read(main, 1 << 16))
                except BlockingIOError:
                    pass
                except OSError:                 # the other side is gone; `sub` here keeps it open while it runs
                    if ended:
                        break
                    time.sleep(0.05)
            elif ended:
                break
            if 0 in ready:
                keys = os.read(0, 1 << 16)
                if not keys:                    # our own terminal is gone
                    aborted = True
                    break
                waiting = (waiting + keys)[-(1 << 16):]
                presses.add(len(_CTRL_C.findall(keys)))
                if presses.enough:
                    aborted = True
                    break
            if free:
                try:
                    waiting = waiting[os.write(main, waiting):]
                except (BlockingIOError, OSError):
                    pass
            resize()
        if aborted:
            _end_session(p)
            while select.select([0], [], [], 0.5)[0] and os.read(0, 1 << 16):
                pass                            # further Ctrl+C must not end the menu as well
        job.code = p.wait()
        job.early = not aborted and bool(re.search(rb"[\r\n]", _unread(sub) + waiting))
    finally:
        os.close(main)
        os.close(sub)
        termios.tcsetattr(0, termios.TCSADRAIN, before)
    return aborted


def _unread(sub):
    """Keys the command did not read any more."""
    import termios
    import tty
    try:
        os.set_blocking(sub, False)
        tty.setraw(sub, termios.TCSANOW)     # the default would throw the keys away
        return os.read(sub, 1 << 16)
    except OSError:
        return b""


def _write(data):
    while data:
        data = data[os.write(1, data):]


def _end_session(p):
    """The command and what it started, but no service it left running: those have a session of their own."""
    import psutil

    def members():
        out = []
        for q in psutil.process_iter():
            try:
                if os.getsid(q.pid) == p.pid:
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
        while time.monotonic() < end and p.poll() is None:
            time.sleep(0.05)


def _windows(job):
    """The console is shared there: Ctrl+C is watched as signal and as key, the latter only while this window is in front."""
    import ctypes
    import msvcrt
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
        p = TerminalPopen(job.argv, env=job.env)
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
        job.code = p.wait()
    finally:
        signal.signal(signal.SIGINT, before)
        for handle, mode in modes:
            kernel.SetConsoleMode(handle, mode)
    return aborted
