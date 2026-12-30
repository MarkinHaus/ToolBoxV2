"""Gemeinsame Helfer fuer die tb_web-Tests (specs.md §17).

Regeln (docs/devdocs/testing_guide.md): echte Prozesse, echte Ports, echte ToolBox-App mit echtem CloudM-Login,
eigenes TB_HOME je Testklasse, kein Double. `p("ausdruck")` rechnet im Prozess p. Jedes Warten hat ein Zeitlimit.
"""
import asyncio
import json
import os
import queue
import re
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

import yaml

TB_PKG_DIR = Path(__file__).resolve().parents[2]     # .../toolboxv2
REPO_ROOT = TB_PKG_DIR.parent
APP = "toolboxv2.tb_web.tests._app:app"
WAIT = 15.0

_CHILD = r'''
import json, os, sys, traceback
sys.path.insert(0, sys.argv[1])
out, sys.stdout = sys.stdout, sys.stderr          # stdout gehoert der Steuerung
def answer(d):
    out.write(json.dumps(d, default=str) + "\n"); out.flush()
try:
    from toolboxv2 import tb_web
    from toolboxv2.tb_web.tests._app import *
    from toolboxv2.tb_web.tests._app import app, tb
    answer({"v": os.getpid()})
except BaseException as e:
    traceback.print_exc(); answer({"e": type(e).__name__, "m": str(e), "web": False}); sys.exit(1)
G = globals()
for line in sys.stdin:
    q = json.loads(line)
    try:
        if q["x"]:
            exec(q["c"], G); answer({"v": None})
        else:
            answer({"v": eval(q["c"], G)})
    except BaseException as e:
        answer({"e": type(e).__name__, "m": str(e), "web": isinstance(e, tb_web.WebError)})
app.close()
os._exit(0)
'''


class Remote(Exception):
    """Fehler, den der gesteuerte Prozess gemeldet hat."""

    def __init__(self, d):
        super().__init__(f"{d['e']}: {d['m']}")
        self.type, self.text, self.is_web_error = d["e"], d["m"], d["web"]


class Proc:
    """Ein ToolBox-Prozess mit der Testanwendung; `port` nach serve()."""

    def __init__(self, tmp: Path, home: Path, env=None):
        self.home, self._lines, self.port = home, queue.Queue(), None
        self.errfile = open(tmp / f"p-{time.monotonic_ns()}.err", "w+")
        self.p = subprocess.Popen(
            [sys.executable, "-I", "-c", _CHILD, str(REPO_ROOT)], text=True, cwd=str(tmp),
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=self.errfile, env=environment(home, env))
        threading.Thread(target=self._read, daemon=True).start()

    def _read(self):
        with self.p.stdout:
            for line in self.p.stdout:
                self._lines.put(line)
        self._lines.put(None)

    def _answer(self, timeout):
        try:
            line = self._lines.get(timeout=timeout)
        except queue.Empty:
            raise AssertionError(f"keine Antwort in {timeout}s\n{self.stderr()}") from None
        if line is None:
            raise AssertionError(f"Prozess ist zu Ende\n{self.stderr()}")
        d = json.loads(line)
        if "e" in d:
            raise Remote(d)
        return d["v"]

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

    def serve(self, background=False, host="0.0.0.0", port=0) -> "Proc":
        self.do(f"srv = app.serve(host={host!r}, port={port}, blocking=False, background={background})")
        self.port = self("srv.effective_port")
        return self

    def stderr(self) -> str:
        self.errfile.flush()
        self.errfile.seek(0)
        return self.errfile.read()[-6000:]

    def kill(self):
        """Harter Abbruch, wie ein Absturz."""
        self.p.kill()
        self.p.wait(10)

    def end(self):
        if self.p.poll() is None:
            self.p.stdin.close()
            try:
                self.p.wait(12)
            except subprocess.TimeoutExpired:
                self.kill()
        self.errfile.close()                            # stdout schliesst der Lesefaden: er sieht das Ende


def environment(home: Path, extra=None) -> dict:
    # Schluessel und Umgebung des Entwicklers duerfen das Ergebnis nicht aendern
    drop = ("TB_HOME", "TB_COOKIE_SECRET", "TB_JWT_SECRET", "TOKEN_SECRET", "TB_ENV", "TB_CORS_ORIGINS",
            "TOOLBOXV2_REMOTE_BASE", "LIVE_DASHBOARD_KEY")
    return {**{k: v for k, v in os.environ.items() if k not in drop},
            "TB_HOME": str(home), "TB_JWT_SECRET": "test-" + "j" * 40, **(extra or {})}


class Answer:
    def __init__(self, status, headers, body):
        self.status, self.headers, self.body = status, headers, body

    @property
    def text(self):
        return self.body.decode("utf-8", "replace")

    @property
    def json(self):
        return json.loads(self.body)

    def __repr__(self):
        return f"<{self.status} {self.text[:300]!r}>"


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None


_opener = urllib.request.build_opener(_NoRedirect, urllib.request.ProxyHandler({}))


def http(port, path, *, method=None, data=None, headers=None, token=None, host="127.0.0.1", timeout=30) -> Answer:
    """Ein Aufruf; dict als `data` wird JSON. Folgt keiner Umleitung."""
    headers = dict(headers or {})
    if isinstance(data, dict):
        data = json.dumps(data).encode()
        headers.setdefault("Content-Type", "application/json")
    if token:
        headers["Authorization"] = f"Bearer {token}"
    req = urllib.request.Request(f"http://{host}:{port}{path}", data=data, headers=headers, method=method)
    try:
        with _opener.open(req, timeout=timeout) as r:
            return Answer(r.status, r.headers, r.read())
    except urllib.error.HTTPError as e:
        return Answer(e.code, e.headers, e.read())


def lan_ip() -> str:
    """Eigene Adresse, die nicht Loopback ist: damit kommt ein Aufruf `aus dem Netz`."""
    with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
        try:
            s.connect(("192.0.2.1", 9))                 # sendet nichts, waehlt nur die Karte
            ip = s.getsockname()[0]
        except OSError:
            ip = "127.0.0.1"
    if ip.startswith("127."):
        raise unittest.SkipTest("kein Netz: Aufruf von aussen nicht pruefbar")
    return ip


def free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class Refused(Exception):
    """Der Server hat den WS-Handschlag abgelehnt."""


_loop = None


def in_loop(coro, timeout=30):
    global _loop
    if _loop is None:
        _loop = asyncio.new_event_loop()
        threading.Thread(target=_loop.run_forever, daemon=True).start()
    return asyncio.run_coroutine_threadsafe(coro, _loop).result(timeout)


class Ws:
    """Eine WS-Verbindung mit einfachen, wartenden Aufrufen."""

    def __init__(self, port, path, *, headers=None, protocols=(), host="127.0.0.1"):
        async def go():
            import aiohttp
            self._s = aiohttp.ClientSession()
            try:
                return await self._s.ws_connect(f"http://{host}:{port}{path}", headers=headers,
                                                protocols=protocols, max_msg_size=0)
            except aiohttp.WSServerHandshakeError as e:
                await self._s.close()
                raise Refused(e.status) from None
        self.ws = in_loop(go())
        self.protocol = self.ws.protocol

    def send(self, value):
        in_loop(self.ws.send_str(value if isinstance(value, str) else json.dumps(value)))

    def recv(self, timeout=10):
        m = in_loop(self.ws.receive(timeout), timeout + 5)
        if not isinstance(m.data, str):
            raise AssertionError(f"geschlossen statt Nachricht: {m.type} {self.ws.close_code}")
        return json.loads(m.data)

    def quiet(self, s=0.5) -> bool:
        """Kommt in dieser Zeit nichts?"""
        try:
            in_loop(self.ws.receive(s), s + 5)
        except TimeoutError:
            return True
        return False

    def code(self, timeout=10):
        """Warten, bis der Server schliesst -> Code."""
        m = in_loop(self.ws.receive(timeout), timeout + 5)
        if isinstance(m.data, str):
            raise AssertionError(f"Nachricht statt Schliessen: {m.data}")
        # what the server sent; close_code turns to 1006 if the reply no longer gets through
        return m.data if isinstance(m.data, int) else self.ws.close_code

    def close(self):
        in_loop(self.ws.close())
        in_loop(self._s.close())


class WebCase(unittest.TestCase):
    """Ein Ordner und ein TB_HOME je Testklasse. MANIFEST = zusaetzliche Manifest-Bloecke."""

    MANIFEST: dict = {}

    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="tbw_")).resolve()
        cls.addClassCleanup(shutil.rmtree, cls.tmp, True)
        cls._procs = []
        cls.addClassCleanup(cls._end_all)
        cls.home = cls.make_home("home", **cls.MANIFEST)

    @classmethod
    def _end_all(cls):
        for p in cls._procs:                          # erst alle stoppen, dann warten
            if p.p.poll() is None:
                p.p.kill()
        for p in cls._procs:
            p.p.wait(10)
            p.end()

    @classmethod
    def make_home(cls, name, **top) -> Path:
        h = cls.tmp / name
        h.mkdir(exist_ok=True)
        data = {"manifest_version": "1.0.0", "app": {"name": "T"}, "nginx": {"enabled": False}, **top}
        (h / "tb-manifest.yaml").write_text(yaml.safe_dump(data), encoding="utf-8")
        return h

    @classmethod
    def spawn(cls, n=1, home=None, env=None):
        """n Prozesse gleichzeitig starten -> einer oder Liste."""
        procs = [Proc(cls.tmp, home or cls.home, env) for _ in range(n)]
        cls._procs += procs
        for p in procs:
            p.pid = p._answer(60)
        return procs if n > 1 else procs[0]

    @classmethod
    def command(cls, *args, home=None, cwd=None, wait_for=None):
        """Der echte Eingang `python -m toolboxv2.tb_web ...` -> Popen, sobald `wait_for` in der Ausgabe steht."""
        log = cls.tmp / f"cmd-{time.monotonic_ns()}.log"
        with open(log, "w") as out:
            p = subprocess.Popen([sys.executable, "-m", "toolboxv2.tb_web", *map(str, args)], stdout=out,
                                 stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, cwd=str(cwd or cls.tmp),
                                 env={**environment(home or cls.home), "PYTHONPATH": str(REPO_ROOT)})
        p.log = log
        cls.addClassCleanup(lambda: (p.kill(), p.wait(10)))
        if wait_for:
            end = time.monotonic() + 30
            while not (m := re.search(wait_for, log.read_text())):
                if p.poll() is not None or time.monotonic() > end:
                    raise AssertionError(f"nicht bereit ({wait_for}):\n{log.read_text()[-4000:]}")
                time.sleep(0.05)
            p.match = m
        return p

    def notes(self, name, home=None) -> list:
        """Zeilen, die die Anwendung mit note() geschrieben hat -> [(pid, Wert)]."""
        f = (home or self.home) / f"{name}.log"
        return [(int(a), b) for a, _, b in (line.partition(" ") for line in f.read_text().splitlines())] \
            if f.exists() else []

    def until(self, pred, timeout: float = WAIT, what: str = "Bedingung"):
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            v = pred()
            if v:
                return v
            time.sleep(0.02)
        raise AssertionError(f"{what}: nicht erfuellt in {timeout}s")

    def fails(self, type_: str, p: Proc, code: str, x=False) -> Remote:
        """Der Aufruf im Prozess p muss genau diesen Fehlertyp melden."""
        with self.assertRaises(Remote) as cm:
            (p.do if x else p)(code)
        self.assertEqual(cm.exception.type, type_, cm.exception)
        return cm.exception
