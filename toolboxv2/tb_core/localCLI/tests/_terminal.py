"""Environment of the localCLI tests: a real `tb` in a real pseudo terminal, read as a screen.

Real: the command `tb`, its processes, files, tb_data, sshd. Nothing of the ToolBox is replaced.
"""
import getpass
import os
import re
import select
import shutil
import signal
import struct
import subprocess
import sys
import time
import unittest
from pathlib import Path

from toolboxv2.tb_core.localUI.tests._helpers import REPO, Home, free_port, wait_for

ESC, ENTER, TAB, UP, DOWN, DELETE = "\x1b", "\r", "\t", "\x1b[A", "\x1b[B", "\x1b[3~"
F2, F3, F4, F5, F6, F7, F8 = ("\x1bOQ", "\x1bOR", "\x1bOS", "\x1b[15~", "\x1b[17~", "\x1b[18~", "\x1b[19~")
FIRST_S = 45          # generous for a loaded machine; the 2 s of A2 have a test of their own
_SEQ = re.compile(r"\x1b(?:\[([0-9;?<>=]*)([ -/]*[@-~])|\][^\x07\x1b]*(?:\x07|\x1b\\)|[()][A-Z0-9]|[=>78cM])")
NO_PTY = unittest.skipIf(sys.platform == "win32", "pseudo terminal; Windows by hand (OODA 5)")


class Screen:
    """The part of a VT100 that prompt_toolkit and plain output use."""

    def __init__(self, rows, cols):
        self.rows, self.cols, self.y, self.x, self.rest = rows, cols, 0, 0, ""
        self.cells, self.answer = [[" "] * cols for _ in range(rows)], []

    def _down(self):
        if self.y == self.rows - 1:
            self.cells = self.cells[1:] + [[" "] * self.cols]
        else:
            self.y += 1

    def feed(self, text):
        text, i = self.rest + text, 0
        self.rest = ""
        while i < len(text):
            c = text[i]
            if c == "\x1b":
                m = _SEQ.match(text, i)
                if m is None and len(text) - i < 64:
                    self.rest = text[i:]                # the sequence is not complete yet
                    return
                if m is not None and m.group(2):
                    self._control(m.group(1), m.group(2))
                i = m.end() if m else i + 1
                continue
            i += 1
            if c == "\r":
                self.x = 0
            elif c == "\n":
                self._down()
            elif c == "\b":
                self.x = max(0, self.x - 1)
            elif c >= " ":
                if self.x >= self.cols:
                    self.x = 0
                    self._down()
                self.cells[self.y][self.x] = c
                self.x += 1

    def _control(self, args, end):
        nums = [int(n) if n.isdigit() else 0 for n in args.lstrip("?<>=").split(";")]
        n = nums[0] or 1
        blank = [" "] * self.cols
        if end in "Hf":
            self.y = min(self.rows, n) - 1
            self.x = min(self.cols, (nums[1] if len(nums) > 1 else 1) or 1) - 1
        elif end == "A":
            self.y = max(0, self.y - n)
        elif end == "B":
            self.y = min(self.rows - 1, self.y + n)
        elif end == "C":
            self.x = min(self.cols - 1, self.x + n)
        elif end == "D":
            self.x = max(0, self.x - n)
        elif end == "G":
            self.x = min(self.cols, n) - 1
        elif end == "K":
            a, b = {0: (self.x, self.cols), 1: (0, self.x + 1)}.get(nums[0], (0, self.cols))
            self.cells[self.y][a:b] = blank[a:b]
        elif end == "J" or end in "hl" and "1049" in args:
            if end == "J" and nums[0] == 0:
                self.cells[self.y][self.x:] = blank[self.x:]
                self.cells[self.y + 1:] = [list(blank) for _ in range(self.rows - self.y - 1)]
            else:
                self.cells = [list(blank) for _ in range(self.rows)]
        elif end == "n" and args == "6":
            self.answer.append(f"\x1b[{self.y + 1};{self.x + 1}R")

    def text(self):
        return "\n".join("".join(r).rstrip() for r in self.cells)


class Terminal:
    """A program in a pseudo terminal. `argv` like in a shell; ends together with the test."""

    def __init__(self, case, argv, env, cwd, rows=30, cols=110):
        import fcntl
        import pty
        import termios
        self.case, self.screen, self.code, self.raw = case, Screen(rows, cols), None, ""
        self.started = time.monotonic()
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            try:
                fcntl.ioctl(0, termios.TIOCSWINSZ, struct.pack("HHHH", rows, cols, 0, 0))
                os.chdir(cwd)
                env = {k: v for k, v in env.items() if k not in ("LINES", "COLUMNS")}
                os.execve(argv[0], [str(a) for a in argv], env)
            finally:
                os._exit(127)
        case.addCleanup(self.close)

    def pump(self, seconds=0.05):
        """Reads what is there. False when the program has closed the terminal."""
        if not select.select([self.fd], [], [], seconds)[0]:
            return True
        try:
            new = os.read(self.fd, 1 << 16).decode("utf-8", "replace")
        except OSError:
            time.sleep(seconds)
            return False
        self.raw += new
        self.screen.feed(new)
        while self.screen.answer:                       # a real terminal answers the cursor question
            os.write(self.fd, self.screen.answer.pop(0).encode())
        return True

    def text(self):
        return self.screen.text()

    def until(self, what, timeout=FIRST_S, seen=True):
        """Waits until the text is (or with seen=False is no longer) on the screen."""
        end = time.monotonic() + timeout
        while True:
            self.pump()
            text = self.text()
            if (what(text) if callable(what) else what in text) is seen:
                return text
            if time.monotonic() > end:
                self.case.fail(f"{what!r} {'not' if seen else 'still'} on the screen after {timeout} s:\n{text}")

    def gone(self, what, timeout=10):
        return self.until(what, timeout, seen=False)

    def line(self, text):
        """The first line of the screen with this text, '' if there is none."""
        return next((row for row in self.text().split("\n") if text in row), "")

    def settle(self, quiet=0.4, timeout=10):
        """Until nothing has been drawn for a moment."""
        end, last = time.monotonic() + timeout, time.monotonic()
        while time.monotonic() - last < quiet and time.monotonic() < end:
            before = len(self.raw)
            self.pump()
            if len(self.raw) != before:
                last = time.monotonic()
        return self.text()

    def press(self, keys):
        os.write(self.fd, keys.encode())

    def ended(self):
        if self.code is None:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.code = os.waitstatus_to_exitcode(status)
        return self.code is not None

    def exit(self, timeout=20):
        """Exit code once the program has ended by itself."""
        end = time.monotonic() + timeout
        while not self.ended():
            self.pump()
            if time.monotonic() > end:
                self.case.fail(f"does not end within {timeout} s:\n{self.text()}")
        while select.select([self.fd], [], [], 0)[0] and self.pump(0):
            pass
        return self.code

    def kill(self):
        """Hard end, like a closed window or a lost connection."""
        if not self.ended():
            os.kill(self.pid, signal.SIGKILL)
            self.code = os.waitstatus_to_exitcode(os.waitpid(self.pid, 0)[1])

    def close(self):
        self.kill()
        os.close(self.fd)


def marked(text):
    """(screen) -> True when the text is in the marked line."""
    return lambda s: any("❯" in row and text in row for row in s.split("\n"))


class CLICase(unittest.TestCase):
    """One TB_HOME per test. PROFILE is written to the manifest."""

    PROFILE = "server"

    def setUp(self):
        self.home = Home()
        self.addCleanup(self.home.close)
        self.addCleanup(self.stop_everything)           # runs before the folder is removed
        self.profile(self.PROFILE)

    def profile(self, name):
        (self.home.path / "tb-manifest.yaml").write_text(f"app:\n  profile: {name}\n", encoding="utf-8")

    def stop_everything(self):
        """Background jobs outlive the CLI on purpose; the tests end their own, and only those."""
        import psutil
        for p in psutil.process_iter(["pid"]):
            try:
                if p.pid != os.getpid() and p.environ().get("TB_HOME") == str(self.home.path):
                    p.kill()
            except (psutil.Error, OSError):
                continue

    def open(self, *argv, rows=30, cols=110, ready="F8", **env):
        """`tb …` in a terminal; waits for the start screen (its key line)."""
        t = Terminal(self, self.home.cmd(*argv), {**self.home.env(), **env}, self.home.root, rows, cols)
        if ready:
            t.until(ready)
        return t

    def search(self, t, text, hit):
        """Types a search and waits until the marked line is the expected hit."""
        t.press(text)
        t.until(lambda s: any("❯" in row and hit in row for row in s.split("\n")), 15)

    def jobs(self):
        return self.home.python("from toolboxv2.tb_core.localCLI import jobs\nout(jobs.all())")

    def job(self, id):
        return next(j for j in self.jobs() if j["id"] == id)

    def finished(self, id=None, timeout=60):
        """The newest job, or the named one, once it is no longer running."""
        def done():
            rows = [j for j in self.jobs() if id in (None, j["id"])]
            return rows[0] if rows and rows[0]["status"] != "running" else None
        return wait_for(done, timeout, "job ends")


class SSHServer:
    """A real sshd of its own on 127.0.0.1, and an `ssh` in PATH that knows only this one.

    The wrapper adds nothing but `-F <config>`: OpenSSH takes its files from the passwd home and would
    otherwise touch the ones of the person running the tests.
    """

    def __init__(self, case):
        root = self.root = Path(case.home.root) / "ssh"
        root.mkdir(mode=0o700)
        self.port, self.target = free_port(), f"{getpass.getuser()}@127.0.0.1"
        for name in ("host", "user", "stranger"):
            subprocess.run([shutil.which("ssh-keygen"), "-q", "-t", "ed25519", "-N", "", "-f", root / name], check=True)
        (root / "authorized").write_text((root / "user.pub").read_text())
        (root / "known").write_text(f"[127.0.0.1]:{self.port} {(root / 'host.pub').read_text()}")
        (root / "sshd_config").write_text(
            f"Port {self.port}\nListenAddress 127.0.0.1\nHostKey {root}/host\nAuthorizedKeysFile {root}/authorized\n"
            f"PidFile {root}/pid\nStrictModes no\nUsePAM no\nPasswordAuthentication no\n"
            "KbdInteractiveAuthentication no\nPermitRootLogin prohibit-password\n")
        self.client("user")
        (root / "bin").mkdir()
        wrapper = root / "bin" / "ssh"
        wrapper.write_text(f'#!/bin/sh\nexec "{shutil.which("ssh")}" -F "{root}/client" "$@"\n')
        wrapper.chmod(0o755)
        self.path = f"{root}/bin{os.pathsep}{os.environ['PATH']}"
        if os.geteuid() == 0:
            os.makedirs("/run/sshd", exist_ok=True)     # sshd refuses to start as root without it
        self.log = open(root / "sshd.log", "wb")
        self.proc = subprocess.Popen([shutil.which("sshd") or "/usr/sbin/sshd", "-D", "-e", "-f", root / "sshd_config"],
                                     stdin=subprocess.DEVNULL, stdout=self.log, stderr=self.log)
        case.addCleanup(self.close)
        wait_for(self._listens, 10, "sshd listens")

    def client(self, key):
        """Which key the client offers."""
        (self.root / "client").write_text(
            f"Host *\n  IdentityFile {self.root}/{key}\n  IdentitiesOnly yes\n  IdentityAgent none\n"
            f"  UserKnownHostsFile {self.root}/known\n  GlobalKnownHostsFile /dev/null\n")

    def _listens(self):
        import socket
        if self.proc.poll() is not None:
            raise AssertionError((self.root / "sshd.log").read_text())
        with socket.socket() as s:
            return s.connect_ex(("127.0.0.1", self.port)) == 0

    def program(self, name, text):
        """A program on the "other device"; its path is what the device entry names."""
        p = self.root / name
        p.write_text(text)
        p.chmod(0o755)
        return str(p)

    def toolbox(self, home):
        """`tb` of the other device: the same checkout with its own TB_HOME."""
        import shlex
        env = " ".join(f"{k}={shlex.quote(v)}" for k, v in home.env().items()
                       if k in ("TB_HOME", "HOME", "PYTHONPATH", "XDG_CONFIG_HOME", "XDG_DATA_HOME", "XDG_STATE_HOME",
                                "BROWSER", "TB_EMBED_LOCAL", "TB_EMBED_AUTOINSTALL", "PYTHONIOENCODING"))
        return self.program("tb", f'#!/bin/sh\nexec env {env} {shlex.quote(sys.executable)} -m toolboxv2 "$@"\n')

    def close(self):
        self.proc.terminate()
        self.proc.wait(10)
        self.log.close()


def package_copy(case):
    """A copy of the package that may be changed, like an installation. -> its root for PYTHONPATH.

    Real copies, no hard links: `tb manifest enable` writes into the feature.yaml of the package.
    """
    import tempfile
    root = Path(tempfile.mkdtemp(prefix="tbcopy_"))
    case.addCleanup(shutil.rmtree, root, True)

    skip = shutil.ignore_patterns("node_modules", "__pycache__", "dist", "target", ".git", ".info", ".data", "logs",
                                  "simple-core", "tests")
    shutil.copytree(REPO / "toolboxv2", root / "toolboxv2", ignore=skip, symlinks=True)
    return root
