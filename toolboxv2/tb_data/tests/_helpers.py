"""Gemeinsame Helfer fuer die tb_data-Tests (specs.md §16).

Regeln (docs/devdocs/testing_guide.md):
- eigenes TB_HOME (und HOME) je Test im Tempordner, echte Dateien, echtes SQLite,
  echte Prozesse, echtes `cryptography` (Regel 1, 6)
- einziges Double: die Uhr (time.time / time.time_ns), Prozessgrenze (Regel 2)
- jeder Unterprozess und jedes Warten hat ein Zeitlimit (Regel 12)
- kein `except Exception: pass` (Regel 11)
"""
import base64
import contextlib
import hashlib
import io
import json
import os
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import textwrap
import time
import unittest
from pathlib import Path
from unittest import mock

PKG_DIR = Path(__file__).resolve().parents[1]      # .../toolboxv2/tb_data
TB_PKG_DIR = PKG_DIR.parent                         # .../toolboxv2
REPO_ROOT = TB_PKG_DIR.parent
FIXTURES = Path(__file__).resolve().parent / "fixtures" / "legacy"

SUBPROCESS_TIMEOUT = 120
WAIT = 10.0
APP = "app1"
PACKAGE_KEY_RE = re.compile(r"tbd1-[A-Za-z0-9_-]+={0,2}")

# Envs, die tb_data nicht lesen darf (specs §11) bzw. die ein Test selbst setzt
_CLEARED = ("TB_HOME", "TB_DATA_KEY", "OLD_TB_DATA_KEY", "TB_R_KEY", "DB_MODE_KEY",
            "DB_MODE_KEY_TEST", "IS_OFFLINE_DB", "DEVICE_KEY_DIR", "TB_USER_FILES_DB",
            "SERVER_ID")


def wait_until(pred, timeout: float = WAIT, step: float = 0.02, what: str = "condition"):
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if v:
            return v
        time.sleep(step)
    raise AssertionError(f"{what} not met within {timeout}s")


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree_snapshot(root: Path) -> dict:
    """relpath -> sha256 of every file below root (what a person sees on disk)."""
    out = {}
    for p in sorted(Path(root).rglob("*")):
        if p.is_file():
            out[p.relative_to(root).as_posix()] = sha256_file(p)
    return out


def b64url_decode(text: str) -> bytes:
    text = text + "=" * (-len(text) % 4)
    return base64.urlsafe_b64decode(text)


class DataCase(unittest.TestCase):
    """Own TB_HOME + HOME per test; envs from §11 cleared; stores closed afterwards."""

    manifest_db = None          # dict -> `database:` block written before the first open

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbd_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.userhome = self.tmp / "userhome"
        self.home.mkdir()
        self.userhome.mkdir()
        env = {k: v for k, v in os.environ.items()
               if k not in _CLEARED and not k.startswith(("MINIO_", "CLOUD_"))}
        env.update(TB_HOME=str(self.home), HOME=str(self.userhome), USERPROFILE=str(self.userhome))
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)
        self._stores = []
        if self.manifest_db is not None:
            self.write_manifest(self.manifest_db)

    def tearDown(self):
        for s in reversed(self._stores):
            s.close()

    # -- tb_data ---------------------------------------------------------------
    @property
    def tbd(self):
        from toolboxv2 import tb_data
        return tb_data

    def open(self, app: str = APP):
        store = self.tbd.open_store(app)
        if store not in self._stores:
            self._stores.append(store)
        return store

    def ns(self, name: str = "t", app: str = APP):
        return self.open(app).namespace(name)

    def use_home(self, home: Path):
        """Switch TB_HOME (a second 'device' in the same process)."""
        home.mkdir(parents=True, exist_ok=True)
        os.environ["TB_HOME"] = str(home)

    # -- files -----------------------------------------------------------------
    def app_dir(self, app: str = APP, home: Path = None) -> Path:
        return (home or Path(os.environ["TB_HOME"])) / ".data" / app

    def db_path(self, app: str = APP, home: Path = None) -> Path:
        return self.app_dir(app, home) / "tb_data.db"

    def blobs_dir(self, app: str = APP, home: Path = None) -> Path:
        return self.app_dir(app, home) / "blobs"

    def key_file(self, home: Path = None) -> Path:
        return (home or Path(os.environ["TB_HOME"])) / ".info" / "tb_data.key"

    def sql(self, query: str, args=(), app: str = APP, home: Path = None):
        """Read the documented schema (§4) from outside, like a person with sqlite3."""
        con = sqlite3.connect(str(self.db_path(app, home)), timeout=30)
        try:
            return con.execute(query, args).fetchall()
        finally:
            con.close()

    def sql_write(self, query: str, args=(), app: str = APP, home: Path = None):
        con = sqlite3.connect(str(self.db_path(app, home)), timeout=30)
        try:
            con.execute(query, args)
            con.commit()
        finally:
            con.close()

    def write_manifest(self, database: dict = None, extra: str = "", strict: bool = False,
                       home: Path = None):
        db = database or {}
        lines = ["manifest_version: '1.0.0'",
                 f"external_key_mode: {'strict' if strict else 'open'}",
                 "app: {name: T, instance_id: tbv2_test}",
                 "observability: {terminal_level: CRITICAL}"]
        if db:
            lines.append("database:")
            lines += [f"  {k}: {v}" for k, v in db.items()]
        text = "\n".join(lines) + "\n" + textwrap.dedent(extra)
        path = (home or Path(os.environ["TB_HOME"])) / "tb-manifest.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        from toolboxv2 import tb_manifest as tm
        tm.get_manifest(reload=True)
        return path

    # -- clock (process boundary) ----------------------------------------------
    def fix_clock(self, start: float = 1_800_000_000.0):
        """Freeze time.time()/time.time_ns(); advance with self.advance(seconds)."""
        self.now = start
        for target, fn in (("time.time", lambda: self.now),
                           ("time.time_ns", lambda: int(self.now * 1_000_000_000))):
            p = mock.patch(target, new=fn)
            p.start()
            self.addCleanup(p.stop)

    def advance(self, seconds: float):
        self.now += seconds

    # -- tb_logger (what lands in TB_HOME/logs) --------------------------------
    def start_logger(self):
        from toolboxv2 import tb_logger as tbl
        tbl.shutdown(timeout=1.0)
        self.addCleanup(tbl.shutdown, 1.0)
        tbl.start()
        return tbl

    def log_text(self, cat: str) -> str:
        from toolboxv2 import tb_logger as tbl
        tbl.flush(2.0)
        logs = Path(os.environ["TB_HOME"]) / "logs"
        return "".join(p.read_text(encoding="utf-8") for p in sorted(logs.glob(f"{cat}-*.jsonl")))

    # -- CLI -------------------------------------------------------------------
    def cli(self, *argv):
        """tb_data.cli.main(argv) as the `tb data` dispatcher calls it -> (code, out, err)."""
        from toolboxv2.tb_data import cli
        out, err = io.StringIO(), io.StringIO()
        with contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
            code = cli.main(list(argv))
        return code, out.getvalue(), err.getvalue()

    def tb(self, *argv, env=None, input_bytes=None, cwd=None):
        """The real entry point `tb data ...` in a child process."""
        e = dict(os.environ)
        e["PYTHONPATH"] = str(REPO_ROOT)
        e.update(env or {})
        return subprocess.run([sys.executable, "-m", "toolboxv2", "data", *argv], env=e,
                              cwd=str(cwd or self.tmp), input=input_bytes,
                              stdin=None if input_bytes is not None else subprocess.DEVNULL,
                              capture_output=True, timeout=SUBPROCESS_TIMEOUT)

    def child(self, code: str, *args, env=None, timeout=SUBPROCESS_TIMEOUT):
        """Fresh interpreter; `toolboxv2` as bare namespace (only tb_* load)."""
        e = dict(os.environ)
        e.update(env or {})
        return subprocess.run([sys.executable, "-I", "-c", CHILD_PRELUDE + code,
                               str(TB_PKG_DIR), *args], env=e, cwd=str(self.tmp),
                              capture_output=True, text=True, timeout=timeout)

    def spawn(self, code: str, *args, env=None):
        e = dict(os.environ)
        e.update(env or {})
        return subprocess.Popen([sys.executable, "-I", "-c", CHILD_PRELUDE + code,
                                 str(TB_PKG_DIR), *args], env=e, cwd=str(self.tmp),
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

    # -- legacy fixtures ---------------------------------------------------------
    def expected_legacy(self) -> dict:
        return json.loads((FIXTURES / "expected.json").read_text(encoding="utf-8"))

    def install_legacy(self, parts=("home", "userhome")):
        """Copy the checked-in legacy tree (made with the old code) into TB_HOME / HOME."""
        for part, dst in (("home", self.home), ("userhome", self.userhome)):
            if part in parts:
                shutil.copytree(FIXTURES / part, dst, dirs_exist_ok=True)
        os.environ["TB_R_KEY"] = self.expected_legacy()["TB_R_KEY"]


# Child prelude: register toolboxv2 as a bare namespace so only tb_data, tb_manifest,
# tb_logger (and their deps) load; toolboxv2/__init__.py has side effects outside.
CHILD_PRELUDE = r"""
import json, os, sys, types
pkg = types.ModuleType("toolboxv2")
pkg.__path__ = [sys.argv[1]]
sys.modules["toolboxv2"] = pkg
ARGS = sys.argv[2:]
def foreign():
    return sorted(m for m in sys.modules if m.startswith("toolboxv2") and m != "toolboxv2"
                  and not m.startswith(("toolboxv2.tb_data", "toolboxv2.tb_logger",
                                        "toolboxv2.tb_manifest")))
"""
