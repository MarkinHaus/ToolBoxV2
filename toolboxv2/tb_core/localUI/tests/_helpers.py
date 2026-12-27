"""Betriebsumgebung der localUI-Tests (specs.md §10, testing_guide Regeln 1, 2, 6, 12, 13).

Echt: Befehl `tb`, Server, Runner, Dateien, tb_data. Doubles nur an der Prozessgrenze:
Sprachmodell (HTTP-Server FakeAnbieter), Browser-Programm (BROWSER), Uhr (Argument der reinen Funktionen).
"""
import http.client
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path

REPO = Path(__file__).resolve().parents[4]
START_S = 60
RUN_S = 60

PROBE = '''
"""Probe-Mod der Tests."""
import os
import time
from toolboxv2 import App, Result, get_app

Name = "Probe"
version = "0.0.1"
export = get_app("Probe.Export").tb


@export(mod_name=Name, version=version)
def add(a: int, b: int = 2) -> int:
    """Zaehlt zwei Zahlen zusammen."""
    return a + b


@export(mod_name=Name, version=version)
def items(n: int = 3) -> list:
    """Liste von 1 bis n."""
    return list(range(1, n + 1))


@export(mod_name=Name, version=version)
def login(user: str, password: str, max_tokens: int = 5) -> str:
    """Nimmt ein Geheimnis."""
    return "hallo " + user


@export(mod_name=Name, version=version)
def boom() -> str:
    """Wirft."""
    raise ValueError("absichtlich kaputt")


@export(mod_name=Name, version=version)
def refuse() -> Result:
    """Meldet einen Fehler als Result."""
    return Result.default_user_error("abgelehnt")


@export(mod_name=Name, version=version)
def crash() -> str:
    """Beendet den Prozess hart."""
    os._exit(7)


@export(mod_name=Name, version=version)
def slow(path: str, seconds: int = 30) -> str:
    """Blockiert und schreibt danach eine Datei."""
    time.sleep(seconds)
    open(path, "w").write("fertig")
    return "fertig"


@export(mod_name=Name, version=version)
def talk() -> str:
    """Schreibt auf stdout."""
    print("zwischenstand-4711")
    return "ende"


@export(mod_name=Name, version=version)
def page(count: int = 0) -> Result:
    """HTML mit htmx-Knopf und einem Ausbruchsversuch."""
    return Result.html(
        f"<p id='n'>{count}</p>"
        f"<button hx-post='/api/Probe/page' hx-vals='{{\\"count\\": {count + 1}}}' hx-target='body'>mehr</button>"
        "<button id='fremd' hx-post='/api/Other/hit' hx-target='#n'>fremd</button>"
        "<script>try{parent.document.title='AUSGEBROCHEN'}catch(e){}"
        "fetch('/api/local/state',{method:'POST',headers:{'Content-Type':'application/json'},"
        "body:'{\\"view\\":\\"pro\\"}'}).catch(()=>{})</script>")


@export(mod_name=Name, version=version, request_as_kwarg=True)
def needs_request(request) -> str:
    """Nur ueber HTTP."""
    return "x"
'''

OTHER = '''
"""Zweiter Mod, der eine Spur hinterlaesst."""
import os
from toolboxv2 import get_app
Name = "Other"
version = "0.0.1"
export = get_app("Other.Export").tb


@export(mod_name=Name, version=version)
def hit() -> str:
    """Hinterlaesst eine Datei."""
    open(os.path.join(os.environ["TB_HOME"], "hit"), "a").write("x")
    return "getroffen"
'''

HELLO_FLOW = '''
"""Gruesst."""
NAME = "hello_home"


async def run(app, args_sto=None, who="Welt", **kwargs):
    print("hallo " + who)
    return "hallo " + who
'''

ASK_FLOW = '''
"""Fragt im Terminal."""
NAME = "asks_terminal"


async def run(app, args_sto=None, **kwargs):
    return input("Name? ")
'''


def dedent(text):
    return textwrap.dedent(text).lstrip()


def free_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


def wait_for(pred, timeout, what):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if v:
            return v
        time.sleep(0.1)
    raise AssertionError(f"{what}: nicht innerhalb von {timeout} s")


def alive(pid):
    try:
        import psutil
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE
    except psutil.NoSuchProcess:
        return False


class Home:
    """Eigenes TB_HOME (Profil local, kein Konto) mit Probe-Mod und zwei Flows."""

    def __init__(self, samples=True):
        self.root = Path(tempfile.mkdtemp(prefix="localui_"))
        self.path = self.root / "home"
        (self.path / "mods").mkdir(parents=True)
        (self.path / "flows").mkdir()
        (self.path / "tb-manifest.yaml").write_text("app:\n  profile: local\n", encoding="utf-8")
        self.browser_log = self.root / "browser.log"
        browser = self.root / "browser"
        browser.write_text(f'#!/bin/sh\necho "$1" >> "{self.browser_log}"\n')
        browser.chmod(0o755)
        self.extra = {"BROWSER": f"{browser} %s"}
        if samples:
            self.mod("Probe", PROBE)
            self.mod("Other", OTHER)
            self.mod("Broken", 'Name = "Broken"\ndef kaputt(:\n')
            self.flow("hello_home", HELLO_FLOW)
            self.flow("asks_terminal", ASK_FLOW)

    def mod(self, name, text):
        (self.path / "mods" / f"{name}.py").write_text(dedent(text), encoding="utf-8")

    def flow(self, name, text):
        (self.path / "flows" / f"{name}.py").write_text(dedent(text), encoding="utf-8")

    def env(self):
        env = {k: v for k, v in os.environ.items()
               if k not in ("EXTERNAL_PATH_RUNNABLE", "TB_LOCAL_UI_PORT", "DISPLAY")}
        x = self.root / "xdg"
        env.update(TB_HOME=str(self.path), HOME=str(self.root), XDG_CONFIG_HOME=str(x / "c"),
                   XDG_DATA_HOME=str(x / "d"), XDG_STATE_HOME=str(x / "s"), APPDATA=str(x / "a"),
                   LOCALAPPDATA=str(x / "l"), PYTHONPATH=str(REPO), PYTHONIOENCODING="utf-8",
                   PYTHONUNBUFFERED="1", TERM="xterm-256color", TB_EMBED_LOCAL="0", TB_EMBED_AUTOINSTALL="0",
                   NO_PROXY="127.0.0.1,localhost", no_proxy="127.0.0.1,localhost")
        env.update(self.extra)
        return env

    def cmd(self, *args):
        return [sys.executable, "-m", "toolboxv2", *map(str, args)]

    def tb(self, *args, timeout=90, **env):
        """`tb …` wie im Terminal, ohne Eingabe, aus einem fremden Ordner."""
        return subprocess.run(self.cmd(*args), cwd=self.root, env={**self.env(), **env}, timeout=timeout,
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8",
                              errors="replace")

    def python(self, code, timeout=90, **env):
        """Python-Code in dieser Umgebung; `out(x)` gibt x zurueck (stdout gehoert der App)."""
        ziel = self.root / "out.json"
        ziel.unlink(missing_ok=True)
        head = f"import json\ndef out(x):\n    open({str(ziel)!r}, 'w').write(json.dumps(x))\n"
        p = subprocess.run([sys.executable, "-c", head + textwrap.dedent(code)], cwd=self.root,
                           env={**self.env(), **env}, timeout=timeout, stdin=subprocess.DEVNULL,
                           capture_output=True, text=True, encoding="utf-8", errors="replace")
        if not ziel.exists():
            raise AssertionError(f"kein Ergebnis, Exit {p.returncode}\n{p.stdout[-1500:]}\n{p.stderr[-3000:]}")
        return json.loads(ziel.read_text())

    def opened(self):
        return self.browser_log.read_text().split() if self.browser_log.exists() else []

    def close(self):
        shutil.rmtree(self.root, ignore_errors=True)


class UI:
    """`tb local-ui` als eigener Prozess; von aussen ueber HTTP bedient."""

    def __init__(self, home, port=None, browser=False):
        self.home, self.port = home, port or free_port()
        self.log = home.root / f"ui_{self.port}.log"
        self._f = open(self.log, "ab")
        args = ["local-ui", "--port", self.port] + ([] if browser else ["--no-browser"])
        self.proc = subprocess.Popen(home.cmd(*args), cwd=home.root, env=home.env(), stdin=subprocess.DEVNULL,
                                     stdout=self._f, stderr=self._f)

    def text(self):
        return self.log.read_text(encoding="utf-8", errors="replace")

    def ready(self):
        def ping():
            if self.proc.poll() is not None:
                raise AssertionError(f"`tb local-ui` endete mit {self.proc.returncode}:\n{self.text()[-2000:]}")
            try:
                return self.http("GET", "/api/local/ping")[1] == {"app": "localui"}
            except OSError:
                return False
        try:
            wait_for(ping, START_S, "localUI antwortet")
        except AssertionError:
            self.stop()
            raise
        return self

    def raw(self, method, path, data=None, headers=None, timeout=30):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=timeout)
        h = {"Content-Type": "application/json", "Host": f"127.0.0.1:{self.port}", **(headers or {})}
        c.request(method, path, None if data is None else json.dumps(data), h)
        r = c.getresponse()
        body = r.read()
        c.close()
        return r.status, dict(r.getheaders()), body

    def http(self, method, path, data=None, headers=None):
        status, _, body = self.raw(method, path, data, headers)
        try:
            return status, json.loads(body)
        except ValueError:
            return status, body.decode("utf-8", "replace")

    def get(self, path):
        status, body = self.http("GET", "/api/local/" + path)
        assert status == 200, (path, status, body)
        return body

    def post(self, path, **data):
        status, body = self.http("POST", "/api/local/" + path, data)
        assert status == 200, (path, status, body)
        return body

    def item(self, kind, name):
        return next((i for i in self.get("catalog")["items"] if (i["kind"], i["name"]) == (kind, name)), None)

    def run_of(self, run_id):
        return next((r for r in self.get("runs")["runs"] if r["id"] == run_id), None)

    def wait(self, run_id, timeout=RUN_S):
        def done():
            r = self.run_of(run_id)
            return r if r and r["status"] != "running" else None
        return wait_for(done, timeout, f"Lauf {run_id} endet")

    def run(self, kind, name, timeout=RUN_S, **args):
        return self.wait(self.post("run", kind=kind, name=name, args=args)["run_id"], timeout)

    def children(self):
        import psutil
        return [p.pid for p in psutil.Process(self.proc.pid).children(recursive=True)]

    def stop(self):
        if self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(15)
            except subprocess.TimeoutExpired:
                self.proc.kill()
                self.proc.wait(5)
        self._f.close()


class UICase(unittest.TestCase):
    """Ein Server je Klasse."""

    @classmethod
    def setUpClass(cls):
        cls.home = Home()
        cls.addClassCleanup(cls.home.close)
        cls.prepare()
        cls.ui = UI(cls.home)
        cls.addClassCleanup(cls.ui.stop)
        cls.ui.ready()

    @classmethod
    def prepare(cls):
        """Vor dem Start: Dateien oder Umgebung ergaenzen."""

    def refused(self, status, method, path, data=None, headers=None):
        got, body = self.ui.http(method, "/api/local/" + path, data, headers)
        self.assertEqual(status, got, body)
        self.assertIsInstance(body, dict, body)
        self.assertTrue(body.get("error"), body)
        return body["error"]


def v(x):
    return {"value": x}


def ref(x):
    return {"ref": x}


# Ablauf aus den Specs: Summe bilden, je nach Groesse Text oder HTML ausgeben.
SUM_FLOW = [
    {"id": "s", "type": "start", "inputs": [{"name": "zahl", "type": "int"},
                                            {"name": "wort", "type": "str", "default": "Summe"}]},
    {"id": "f", "type": "function", "target": "Probe.add", "args": {"a": ref("s.zahl"), "b": v(10)}},
    {"id": "w", "type": "if", "left": ref("f"), "op": "gt", "right": v(100),
     "then": [{"id": "o1", "type": "output", "format": "text", "content": v("gross")}],
     "else": [{"id": "t", "type": "text", "template": "{wort}: {x}", "args": {"wort": ref("s.wort"), "x": ref("f")}},
              {"id": "o2", "type": "output", "format": "text", "content": ref("t")}]},
]
