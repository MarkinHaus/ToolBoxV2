"""Shared test helpers for tb_manifest (specs.md §10).

Rules (docs/devdocs/testing_guide.md):
- real files in temp dirs, own TB_HOME per test (Regel 1, 6)
- doubles only at process boundaries: clock (time.time) and network
  (a real local HTTP server, no mocked transport) (Regel 2)
- every subprocess / network call has a timeout (Regel 12)
"""
import json
import os
import shutil
import socket
import subprocess
import sys
import tempfile
import textwrap
import threading
import time
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest import mock

import yaml

PKG_DIR = Path(__file__).resolve().parents[1]   # .../toolboxv2/tb_manifest
TB_PKG_DIR = PKG_DIR.parent                      # .../toolboxv2
REPO_ROOT = TB_PKG_DIR.parent

SUBPROCESS_TIMEOUT = 90
REMOVED_ENVS = ("TB_INSTALL_DIR", "TB_DATA_DIR", "TB_MANIFEST_DIR",
                "TB_DIST_DIR", "TOOLBOX_HOME")


def val(x):
    """Enum or plain value -> plain value."""
    return getattr(x, "value", x)


class HomeCase(unittest.TestCase):
    """Every test runs with its own empty TB_HOME; removed envs are cleared."""

    def setUp(self):
        # resolved: macOS /var -> /private/var must not decide path equality
        self.tmp = Path(tempfile.mkdtemp(prefix="tbm_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.home.mkdir()
        env = {k: v for k, v in os.environ.items()
               if k not in REMOVED_ENVS and k != "TB_HOME"}
        env["TB_HOME"] = str(self.home)
        patcher = mock.patch.dict(os.environ, env, clear=True)
        patcher.start()
        self.addCleanup(patcher.stop)

    # -- files ---------------------------------------------------------------
    @property
    def manifest_path(self) -> Path:
        return self.home / "tb-manifest.yaml"

    def write_manifest(self, text: str, home: Path = None) -> Path:
        path = (home or self.home) / "tb-manifest.yaml"
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")
        return path

    def raw(self, home: Path = None) -> dict:
        path = (home or self.home) / "tb-manifest.yaml"
        return yaml.safe_load(path.read_text(encoding="utf-8")) or {}

    def raw_text(self) -> str:
        return self.manifest_path.read_text(encoding="utf-8")

    def bump_mtime(self, path: Path, seconds: float = 5.0):
        st = path.stat()
        os.utime(path, (st.st_atime + seconds, st.st_mtime + seconds))

    # -- clock (process boundary: time.time, specs.md §6) --------------------
    def fix_clock(self, start: float = 1_800_000_000.0):
        """Freeze time.time(); advance with self.advance(seconds)."""
        self.now = start
        patcher = mock.patch("time.time", new=lambda: self.now)
        patcher.start()
        self.addCleanup(patcher.stop)

    def advance(self, seconds: float):
        self.now += seconds

    # -- subprocess -----------------------------------------------------------
    def subprocess_env(self, **extra) -> dict:
        env = dict(os.environ)
        env["PYTHONPATH"] = str(REPO_ROOT)
        env.update({k: str(v) for k, v in extra.items()})
        return env


def run_python(code: str, args=(), env=None, cwd=None, isolated=False):
    """Run code in a fresh interpreter; returns CompletedProcess (text)."""
    cmd = [sys.executable] + (["-I"] if isolated else []) + ["-c", code, *args]
    return subprocess.run(cmd, env=env, cwd=cwd, capture_output=True,
                          text=True, timeout=SUBPROCESS_TIMEOUT)


def closed_port_url(path: str = "/manifest") -> str:
    """URL on a port nothing listens on (connection refused)."""
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return f"http://127.0.0.1:{port}{path}"


class RemoteServer:
    """Real HTTP server playing the remote manifest master (specs.md §5, §6).

    GET  {base}                 -> manifest body (YAML or JSON)
    POST {base}/instances       -> upsert {id, com_address, role}, 200 + list
    DELETE {base}/instances/<id> -> remove, 200
    Every request is recorded with its headers and body.
    """

    def __init__(self, body: str = "", content_type: str = "application/x-yaml",
                 delay: float = 0.0, base: str = "/manifest"):
        self.body = body
        self.content_type = content_type
        self.delay = delay
        self.base = base
        self.requests = []
        self.instances = {}
        self._server = None
        self._thread = None

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self._server.server_address[1]}{self.base}"

    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *a):  # keep test output clean
                pass

            def _record(self):
                n = int(self.headers.get("Content-Length") or 0)
                body = self.rfile.read(n).decode("utf-8") if n else ""
                # headers: email.message.Message -> .get() is case-insensitive,
                # as HTTP header names are (RFC 9110 §5.1)
                outer.requests.append({"method": self.command, "path": self.path,
                                       "headers": self.headers, "body": body})
                return body

            def _send(self, code, payload: str, ctype="application/json"):
                data = payload.encode("utf-8")
                self.send_response(code)
                self.send_header("Content-Type", ctype)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_GET(self):
                self._record()
                if outer.delay:
                    threading.Event().wait(outer.delay)
                if self.path == outer.base:
                    self._send(200, outer.body, outer.content_type)
                else:
                    self._send(404, "{}")

            def do_POST(self):
                body = self._record()
                if self.path == outer.base + "/instances":
                    item = json.loads(body)
                    outer.instances[item["id"]] = item
                    self._send(200, json.dumps(list(outer.instances.values())))
                else:
                    self._send(404, "{}")

            def do_DELETE(self):
                self._record()
                prefix = outer.base + "/instances/"
                if self.path.startswith(prefix):
                    outer.instances.pop(self.path[len(prefix):], None)
                    self._send(200, json.dumps(list(outer.instances.values())))
                else:
                    self._send(404, "{}")

        self._server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self._server.daemon_threads = True
        self._thread = threading.Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()
        return self

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def elapsed(fn):
    """Run fn, return (exception_or_None, seconds)."""
    t = time.perf_counter()
    try:
        fn()
        return None, time.perf_counter() - t
    except Exception as e:  # returned to the test, which asserts on it
        return e, time.perf_counter() - t
