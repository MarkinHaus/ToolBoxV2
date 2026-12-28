"""Gemeinsame Helfer fuer die tb_com-Tests (specs.md §16).

Regeln (docs/devdocs/testing_guide.md): echte Prozesse, echte Sockets, eigenes TB_HOME je Node,
kein Double. Ein Test steuert Prozesse wie ein Mensch mehrere Terminals: `p("ausdruck")` rechnet
im Prozess p und liefert das Ergebnis. Jedes Warten hat ein Zeitlimit.
"""
import json
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from pathlib import Path

import yaml
import zmq
from zmq.utils.monitor import recv_monitor_message

TB_PKG_DIR = Path(__file__).resolve().parents[2]     # .../toolboxv2
REPO_ROOT = TB_PKG_DIR.parent
WAIT = 15.0

_CHILD = r'''
import asyncio, hashlib, io, json, os, sys, threading, time, traceback, types
pkg = types.ModuleType("toolboxv2")              # nur tb_* laden, nicht die ganze App
pkg.__path__ = [sys.argv[1]]
sys.modules["toolboxv2"] = pkg
from toolboxv2 import tb_com
out, sys.stdout = sys.stdout, sys.stderr          # stdout gehoert der Steuerung
com = tb_com.open(sys.argv[2])
got = []                                          # was Callbacks gesehen haben
def rec(m):
    got.append([m.channel, m.data if not isinstance(m.data, bytes) else m.data.hex(), m.sender, m.missed])
G = globals()
def answer(d):
    out.write(json.dumps(d, default=str) + "\n"); out.flush()
answer({"v": com.address})
for line in sys.stdin:
    q = json.loads(line)
    try:
        if q["x"]:
            exec(q["c"], G); answer({"v": None})
        else:
            answer({"v": eval(q["c"], G)})
    except Exception as e:
        answer({"e": type(e).__name__, "m": str(e), "o": getattr(e, "offset", None),
                "com": isinstance(e, tb_com.ComError)})
com.close()
'''


class Remote(Exception):
    """Fehler, den der gesteuerte Prozess gemeldet hat."""

    def __init__(self, d):
        super().__init__(f"{d['e']}: {d['m']}")
        self.type, self.text, self.offset, self.is_com_error = d["e"], d["m"], d["o"], d["com"]


class Proc:
    """Ein ToolBox-Prozess mit offenem `com`."""

    def __init__(self, case, home: Path, app: str, env=None, wrap=()):
        self.errfile = open(case.tmp / f"{app}-{time.monotonic_ns()}.err", "w+")
        self.p = subprocess.Popen(
            [*wrap, sys.executable, "-I", "-c", _CHILD, str(TB_PKG_DIR), app], text=True,
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errfile,
            env={**case.env, "TB_HOME": str(home), **(env or {})}, cwd=str(case.tmp))
        self.home, self.app, self._lines = home, app, queue.Queue()
        threading.Thread(target=self._read, daemon=True).start()
        self.address = None

    def _read(self):
        for line in self.p.stdout:
            self._lines.put(line)
        self._lines.put(None)

    def _answer(self, timeout):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(f"{self.app}: keine Antwort in {timeout}s\n{self.stderr()}") from None
        if line is None:
            raise AssertionError(f"{self.app}: Prozess ist zu Ende\n{self.stderr()}")
        d = json.loads(line)
        if "e" in d:
            raise Remote(d)
        return d["v"]

    def ready(self):
        if self.address is None:
            self.address = self._answer(30)
        return self

    def begin(self, code: str, x=False):
        self.p.stdin.write(json.dumps({"c": textwrap.dedent(code).strip(), "x": x}) + "\n")
        self.p.stdin.flush()

    def __call__(self, code: str, timeout: float = 30):
        """Ausdruck im Prozess auswerten."""
        self.begin(code)
        return self._answer(timeout)

    def do(self, code: str, timeout: float = 30):
        """Anweisungen im Prozess ausfuehren."""
        self.begin(code, x=True)
        return self._answer(timeout)

    def stderr(self) -> str:
        self.errfile.flush()
        self.errfile.seek(0)
        return self.errfile.read()[-4000:]

    def kill(self):
        """Harter Abbruch, wie ein Absturz."""
        self.p.kill()
        self.p.wait(10)

    def end(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(8)
            except subprocess.TimeoutExpired:
                self.kill()
        self.p.stdout.close()
        self.errfile.close()


class ComCase(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbc_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.env = {k: v for k, v in os.environ.items() if k != "TB_HOME"}
        self._procs = []
        self.addCleanup(self._end_all)

    def _end_all(self):
        for p in self._procs:                          # erst alle stoppen, dann warten
            if p.p.poll() is None:
                p.p.kill()
        for p in self._procs:
            p.p.wait(10)
            p.end()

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
        procs = []
        for app in apps:
            p = Proc(self, home, app, **kw)
            self._procs.append(p)
            procs.append(p)
            if len(procs) == 1:
                p.ready()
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
