"""Gemeinsame Helfer fuer die tb_com-Tests (specs.md §16).

Regeln (docs/devdocs/testing_guide.md): echte Prozesse, echte Sockets, eigenes TB_HOME je Node,
kein Double. Prozesse dienen mehreren Tests nacheinander (_child.py); `fresh=True` verlangt einen neuen.
Ein Test steuert Prozesse wie ein Mensch mehrere Terminals: `p("ausdruck")` rechnet
im Prozess p und liefert das Ergebnis. Jedes Warten hat ein Zeitlimit.
"""
import atexit
import json
import os
import queue
import shutil
import signal
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

import psutil
import yaml
import zmq
from zmq.utils.monitor import recv_monitor_message

TB_PKG_DIR = Path(__file__).resolve().parents[2]     # .../toolboxv2
REPO_ROOT = TB_PKG_DIR.parent
WAIT = 15.0

class Remote(Exception):
    """Fehler, den der gesteuerte Prozess gemeldet hat."""

    def __init__(self, d):
        super().__init__(f"{d['e']}: {d['m']}")
        self.type, self.text, self.offset, self.is_com_error = d["e"], d["m"], d["o"], d["com"]


def kill(p: subprocess.Popen) -> None:
    """Harter Abbruch. In einer Windows-venv ist p nur ein Starter, das Python darunter sein Kind."""
    try:
        both = [*psutil.Process(p.pid).children(recursive=True), psutil.Process(p.pid)]
    except psutil.NoSuchProcess:
        both = []
    for x in both:
        try:
            x.kill()
        except psutil.NoSuchProcess:
            pass
    p.wait(10)
    psutil.wait_procs(both[:-1], 10)


class _Child:
    """Betriebssystem-Prozess mit geladenem Code, ohne `com`."""
    free: list = []

    def __init__(self, wrap=()):
        self.p = subprocess.Popen([*wrap, sys.executable, "-I", str(Path(__file__).with_name("_child.py")),
                                   str(TB_PKG_DIR)], text=True, encoding="utf-8", stdin=subprocess.PIPE,
                                  stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        self.lines = queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        for line in self.p.stdout:
            self.lines.put(line)
        self.lines.put(None)

    def write(self, d: dict) -> None:
        self.p.stdin.write(json.dumps(d) + "\n")
        self.p.stdin.flush()

    @classmethod
    def take(cls) -> "_Child":
        while cls.free:
            c = cls.free.pop()
            if c.p.poll() is None:
                return c
        return cls()

    def give_back(self) -> None:
        """Zurueck in den Vorrat, wenn er sich selbst fuer sauber erklaert."""
        try:
            self.write({"again": 1})
            if self.lines.get(timeout=8) and self.p.poll() is None:
                self.free.append(self)
                return
        except (OSError, queue.Empty):
            pass
        kill(self.p)


@atexit.register
def _end_free():
    for c in _Child.free:
        c.p.kill()


class Proc:
    """Ein ToolBox-Prozess mit offenem `com`."""

    def __init__(self, case, home: Path, app: str, env=None, wrap=(), fresh=False):
        self.home, self.app, self.address, self.pid = home, app, None, None
        self.keep = not (wrap or fresh)
        self.child = _Child.take() if self.keep else _Child(wrap)
        self.p, self._lines, self._open = self.child.p, self.child.lines, 1
        self.err = case.tmp / f"{app}-{time.monotonic_ns()}.err"
        self.order = {"app": app, "err": str(self.err), "cwd": str(case.tmp),
                      "env": {**case.env, "TB_HOME": str(home), **(env or {})}}

    def open(self):
        """Jetzt erst startet die App."""
        self.child.write(self.order)

    def _answer(self, timeout):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(f"{self.app}: keine Antwort in {timeout}s\n{self.stderr()}") from None
        if line is None:
            raise AssertionError(f"{self.app}: Prozess ist zu Ende\n{self.stderr()}")
        self._open -= 1
        d = json.loads(line)
        if "e" in d:
            raise Remote(d)
        self.pid = d.get("pid", self.pid)
        return d["v"]

    def ready(self):
        if self.address is None:
            self.address = self._answer(30)
        return self

    def begin(self, code: str, x=False):
        self.child.write({"c": textwrap.dedent(code).strip(), "x": x})
        self._open += 1

    def __call__(self, code: str, timeout: float = 30):
        """Ausdruck im Prozess auswerten."""
        self.begin(code)
        return self._answer(timeout)

    def do(self, code: str, timeout: float = 30):
        """Anweisungen im Prozess ausfuehren."""
        self.begin(code, x=True)
        return self._answer(timeout)

    def stderr(self) -> str:
        return self.err.read_text(encoding="utf-8", errors="replace")[-4000:] if self.err.exists() else ""

    def kill(self):
        """Harter Abbruch, wie ein Absturz."""
        if self.p.poll() is None and self.pid:              # der Prozess selbst, nicht sein Starter
            os.kill(self.pid, getattr(signal, "SIGKILL", signal.SIGTERM))
            self.p.wait(10)
        else:
            kill(self.p)

    def end(self):
        """Sauberes Ende des Prozesses."""
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(8)
            except subprocess.TimeoutExpired:
                self.kill()

    def done(self):
        """Der Test ist vorbei. Wer noch an etwas arbeitet, wird nicht weiter benutzt."""
        if self.p.poll() is None:
            if self.keep and self.address and not self._open and not self.p.stdin.closed:
                return self.child.give_back()
            kill(self.p)


class ComCase(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbc_")).resolve()
        self.env = {k: v for k, v in os.environ.items() if k != "TB_HOME"}
        self._procs = []
        self.addCleanup(self._end_all)

    def _end_all(self):
        """Aufraeumen laeuft nebenher; der naechste Test hat ohnehin eigene Ordner und Ports."""
        def work():
            ts = [threading.Thread(target=p.done) for p in self._procs]
            [t.start() for t in ts]
            [t.join() for t in ts]
            shutil.rmtree(self.tmp, True)
        threading.Thread(target=work).start()

    # -- Nodes und Prozesse ------------------------------------------------------
    def home(self, name: str = "home", **com) -> Path:
        """Ein TB_HOME = ein Node, mit eigenem Block `com:` im Manifest."""
        h = self.tmp / name
        h.mkdir(exist_ok=True)
        self.manifest(h, com)
        return h

    def manifest(self, home: Path, com: dict = None, **top) -> Path:
        path = home / "tb-manifest.yaml"
        data = {"manifest_version": "1.0.0", "external_key_mode": "strict", "app": {"name": "T"}, **top}
        if com:
            data["com"] = com
        path.write_text(yaml.safe_dump(data), encoding="utf-8")
        return path

    def nodes_of(self, home: Path) -> dict:
        raw = yaml.safe_load((home / "tb-manifest.yaml").read_text(encoding="utf-8"))
        return (raw.get("com") or {}).get("nodes") or {}

    def spawn(self, home: Path, *apps, **kw) -> list:
        """Prozesse gleichzeitig starten; der erste bekommt etwas Vorsprung und wird Vermittler."""
        procs = [Proc(self, home, app, **kw) for app in apps]
        self._procs += procs
        procs[0].open()
        procs[0].ready()
        for p in procs[1:]:
            p.open()
        for p in procs:
            p.ready()
        return procs

    def pair(self, a: Proc, b: Proc, a_gives: dict = None, b_gives: dict = None):
        """a laedt b ein. -> (Name von b bei a, Name von a bei b)"""
        text = a(f"com.invite(**{a_gives or {}!r})")
        name_a = b(f"com.join({text!r}, **{b_gives or {}!r})")
        name_b = next(n for n, v in self.nodes_of(a.home).items() if v["key"] == node(b))
        self.linked(a, b)
        self.linked(b, a)
        return name_b, name_a

    def linked(self, a: Proc, b: Proc, way=None, timeout: float = WAIT):
        """Warten, bis a eine Verbindung zu b anzeigt (und, wenn genannt, auf diesem Weg)."""
        def look():
            for c in a("com.list_connections()"):
                if c["address"] == f"tb://{node(b)}" and way in (None, c["way"]):
                    return c["way"]
        return self.until(look, timeout, f"{a.app} -> {b.app} {way or ''}")

    def until(self, pred, timeout: float = WAIT, what: str = "Bedingung"):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            v = pred()
            if v:
                return v
            time.sleep(0.02)
        raise AssertionError(f"{what}: nicht erfuellt in {timeout}s")

    def fails(self, type_: str, p: Proc, code: str, x=False, timeout: float = 30) -> Remote:
        """Der Aufruf im Prozess p muss genau diesen Fehlertyp melden."""
        with self.assertRaises(Remote) as cm:
            (p.do if x else p)(code, timeout)
        self.assertEqual(cm.exception.type, type_, cm.exception)
        return cm.exception

    # -- Kommandozeile -----------------------------------------------------------
    def tb(self, home: Path, *argv, timeout=60):
        """Der echte Eingang `tb com ...`."""
        return subprocess.run([sys.executable, "-m", "toolboxv2", "com", *argv], cwd=str(self.tmp),
                              env={**self.env, "TB_HOME": str(home), "PYTHONPATH": str(REPO_ROOT)},
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=timeout)


def node(p: Proc) -> str:
    return p.address.removeprefix("tb://").partition("/")[0]


def audit(home: Path) -> list:
    """Audit-Zeilen, die tb_logger geschrieben hat."""
    return [json.loads(line) for f in sorted((home / "logs").glob("audit-*.jsonl"))
            for line in f.read_text(encoding="utf-8").splitlines()]


HELLO = {"k": "hello", "proc": "x.1.a", "app": "x", "regs": [["channel", "x", {"r": 1, "h": False}]], "load": 0}


def handshake(port: int, keys: tuple, server: bytes) -> bool:
    """Laesst der Port diesen Schluessel ueberhaupt herein?"""
    ctx = zmq.Context()
    s = ctx.socket(zmq.DEALER)
    s.curve_publickey, s.curve_secretkey, s.curve_serverkey = *keys, server
    good, bad = zmq.EVENT_HANDSHAKE_SUCCEEDED, zmq.EVENT_HANDSHAKE_FAILED_AUTH | zmq.EVENT_DISCONNECTED
    mon = s.get_monitor_socket(good | bad)
    s.connect(f"tcp://127.0.0.1:{port}")
    try:
        if not mon.poll(5000):
            raise AssertionError("keine Antwort vom Port")
        return recv_monitor_message(mon)["event"] == good
    finally:
        s.disable_monitor()
        mon.close(0)
        ctx.destroy(0)


def knock(port: int, keys: tuple, server: bytes, msgs, wait_ms=1500):
    """Rohes Programm am Port des Vermittlers -> Antworten. msgs: Kopf oder (Kopf, Inhalt)."""
    ctx = zmq.Context()
    s = ctx.socket(zmq.DEALER)
    s.linger = 0
    if keys:
        s.curve_publickey, s.curve_secretkey, s.curve_serverkey = *keys, server
    s.connect(f"tcp://127.0.0.1:{port}")
    for m in msgs:
        head, body = m if isinstance(m, tuple) else (m, b"")
        s.send_multipart([json.dumps(head).encode(), body])
    out, end = [], time.monotonic() + wait_ms / 1000
    while s.poll(max(0, int((end - time.monotonic()) * 1000))):
        m = json.loads(s.recv_multipart()[0])
        if m["k"] != "ping":
            out.append(m)
    ctx.destroy(0)
    return out
