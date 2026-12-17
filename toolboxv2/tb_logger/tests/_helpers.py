"""Shared test helpers for tb_logger (specs.md §13).

Rules (docs/devdocs/testing_guide.md):
- real files in a temp TB_HOME per test, real manifest, real engine thread (Regel 1, 6)
- doubles only at process boundaries (Regel 2):
  network  -> FakeO2: a real local HTTP(S) server with OpenObserve's answer shapes
              (v1.2.0: src/api/ingest/src/request/logs/ingest.rs, ingestion_tokens.rs,
              tests/api-testing/tests/orgs/test_ingestion_tokens.py)
  clock    -> time.time / time.time_ns
  stderr   -> captured stream (what the user sees)
  docker   -> fake executable on PATH (test_openobserve)
- every wait has a timeout (Regel 12)
"""
import base64
import io
import json
import os
import secrets
import shutil
import socket
import ssl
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

PKG_DIR = Path(__file__).resolve().parents[1]      # .../toolboxv2/tb_logger
TB_PKG_DIR = PKG_DIR.parent                         # .../toolboxv2
REPO_ROOT = TB_PKG_DIR.parent
CERTS = Path(__file__).resolve().parent / "certs"
CA_FILE = CERTS / "ca.pem"

SALT = "a" * 64
INGEST_USER = "tkn_tests"
INGEST_TOKEN = "o2oi_" + "T3stTok3n" * 3 + "abcd"     # 37 chars like O2
WAIT = 20.0                                          # seconds, any single wait
SUBPROCESS_TIMEOUT = 120
CATS = ("system", "audit", "error")
STREAMS = {"system": "system_logs", "audit": "audit_logs", "error": "error_logs"}

_LEGACY_ENVS = ("TOOLBOX_LOGGING_LEVEL",)


def free_port() -> int:
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    port = s.getsockname()[1]
    s.close()
    return port


def wait_until(pred, timeout: float = WAIT, step: float = 0.05):
    """Poll pred() until truthy; returns its value or raises AssertionError."""
    end = time.monotonic() + timeout
    while time.monotonic() < end:
        v = pred()
        if v:
            return v
        time.sleep(step)
    raise AssertionError(f"condition not met within {timeout}s")


def read_jsonl(path: Path) -> list:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


class FakeO2:
    """Real HTTP(S) server answering like OpenObserve.

    POST /api/{org}/{stream}/_json   Basic auth, token checked; body = JSON array
         default answer 200 {"code":200,"status":[{"name":stream,"successful":n,"failed":0}]}
         self.script: list of (status, body_or_None) consumed per ingest request
    GET  /healthz                    200 {"status":"ok"}
    POST /api/{org}/ingestion-tokens Basic root auth -> {"data": {name, token, enabled, ...}}
    """

    def __init__(self, tls=True, token=INGEST_TOKEN, port=0, delay=0.0,
                 root=("root@example.com", "R00t-Pass#1")):
        self.tls = tls
        self.token = token
        self.port = port
        self.delay = delay
        self.root = root
        self.script = []
        self.requests = []          # every request: method, path, headers, body
        self.stored = {}            # stream -> list of accepted records
        self.created_tokens = []
        self._server = None

    # -- urls ----------------------------------------------------------------
    @property
    def endpoint(self) -> str:
        scheme = "https" if self.tls else "http"
        return f"{scheme}://127.0.0.1:{self._server.server_address[1]}"

    def ingest_requests(self, stream=None):
        return [r for r in self.requests if r["path"].endswith("/_json")
                and (stream is None or f"/{stream}/_json" in r["path"])]

    def records(self, stream):
        return list(self.stored.get(stream, []))

    # -- server --------------------------------------------------------------
    def start(self):
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"      # keep-alive like O2

            def log_message(self, *a):
                pass

            def _body(self):
                n = int(self.headers.get("Content-Length") or 0)
                return self.rfile.read(n) if n else b""

            def _send(self, code, payload):
                data = json.dumps(payload).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def _auth(self):
                h = self.headers.get("Authorization", "")
                if not h.startswith("Basic "):
                    return None, None
                user, _, pw = base64.b64decode(h[6:]).decode().partition(":")
                return user, pw

            def do_GET(self):
                outer.requests.append({"method": "GET", "path": self.path,
                                       "headers": dict(self.headers), "body": b""})
                if self.path == "/healthz":
                    self._send(200, {"status": "ok"})
                else:
                    self._send(404, {"code": 404, "message": "not found"})

            def do_POST(self):
                body = self._body()
                outer.requests.append({"method": "POST", "path": self.path,
                                       "headers": dict(self.headers), "body": body})
                if outer.delay:
                    time.sleep(outer.delay)
                parts = self.path.strip("/").split("/")
                user, pw = self._auth()
                if len(parts) == 3 and parts[0] == "api" and parts[2] == "ingestion-tokens":
                    if (user, pw) != outer.root:
                        return self._send(401, {"code": 401, "message": "Unauthorized Access"})
                    name = json.loads(body or b"{}").get("name", "")
                    tok = {"name": name, "token": "o2oi_" + secrets.token_hex(16),
                           "description": "", "enabled": True, "is_default": False,
                           "created_by": user}
                    outer.created_tokens.append(tok)
                    return self._send(200, {"data": tok})
                if len(parts) == 4 and parts[0] == "api" and parts[3] == "_json":
                    stream = parts[2]
                    if pw != outer.token:
                        return self._send(401, {"code": 401, "message": "Unauthorized Access"})
                    rows = json.loads(body)
                    if outer.script:
                        code, payload = outer.script.pop(0)
                        if code == 200 and payload is None:
                            outer.stored.setdefault(stream, []).extend(rows)
                            payload = {"code": 200, "status": [
                                {"name": stream, "successful": len(rows), "failed": 0}]}
                        elif code == 200:                 # partial write: O2 keeps some
                            ok = payload["status"][0]["successful"]
                            outer.stored.setdefault(stream, []).extend(rows[:ok])
                        return self._send(code, payload or {"code": code, "message": "error"})
                    outer.stored.setdefault(stream, []).extend(rows)
                    return self._send(200, {"code": 200, "status": [
                        {"name": stream, "successful": len(rows), "failed": 0}]})
                self._send(404, {"code": 404, "message": "not found"})

        srv = ThreadingHTTPServer(("127.0.0.1", self.port), Handler)
        srv.daemon_threads = True
        if self.tls:
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(CERTS / "server.pem", CERTS / "server.key")
            srv.socket = ctx.wrap_socket(srv.socket, server_side=True)
        self._server = srv
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        return self

    def stop(self):
        if self._server:
            self._server.shutdown()
            self._server.server_close()
            self._server = None


def manifest_yaml(endpoint="", send=None, log_level="INFO", extra_ingest="", extra="",
                  ca_file=CA_FILE, logs_dir="./logs") -> str:
    send = {"system": False, "audit": False, "error": True, **(send or {})}
    send_s = ", ".join(f"{k}: {str(v).lower()}" for k, v in send.items())
    ca = str(ca_file).replace("\\", "/") if ca_file else ""
    return textwrap.dedent(f"""\
        app: {{name: T, log_level: {log_level}, instance_id: tbv2_test}}
        paths: {{logs_dir: "{logs_dir}"}}
        observability:
          terminal_level: CRITICAL
          salt: "${{TB_LOG_SALT:}}"
          send: {{{send_s}}}
          ingest:
            endpoint: "{endpoint}"
            org: default
            user: "${{OPENOBSERVE_INGEST_USER:}}"
            token: "${{OPENOBSERVE_INGEST_TOKEN:}}"
            ca_file: "{ca}"
            flush_interval_ms: 50
        """) + extra_ingest + extra                 # caller gives the indentation


class LoggerCase(unittest.TestCase):
    """Own TB_HOME, env without legacy/O2 vars, stderr captured, tb_logger shut down after."""

    salt = SALT

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbl_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.home = self.tmp / "home"
        self.home.mkdir()
        env = {k: v for k, v in os.environ.items()
               if k not in _LEGACY_ENVS and k != "TB_HOME"
               and not k.startswith(("OPENOBSERVE_", "TB_LOG_"))}
        env.update(TB_HOME=str(self.home), OPENOBSERVE_INGEST_USER=INGEST_USER,
                   OPENOBSERVE_INGEST_TOKEN=INGEST_TOKEN)
        if self.salt:
            env["TB_LOG_SALT"] = self.salt
        p = mock.patch.dict(os.environ, env, clear=True)
        p.start()
        self.addCleanup(p.stop)
        # process boundary: what the user sees on stderr
        self.err = io.StringIO()
        p = mock.patch("sys.stderr", self.err)
        p.start()
        self.addCleanup(p.stop)
        import toolboxv2.tb_logger as tbl
        self.tbl = tbl
        tbl.shutdown(timeout=1.0)          # one started by other tests (App) in this process
        self.addCleanup(self._stop_logger)

    def _stop_logger(self):
        self.tbl.shutdown(timeout=1.0)

    # -- setup ---------------------------------------------------------------
    def write_manifest(self, text: str):
        (self.home / "tb-manifest.yaml").write_text(text, encoding="utf-8")

    def server(self, **kw) -> FakeO2:
        s = FakeO2(**kw).start()
        self.addCleanup(s.stop)
        return s

    def start(self, endpoint="", debug=False, **kw):
        self.write_manifest(manifest_yaml(endpoint=endpoint, **kw))
        from toolboxv2 import tb_manifest as tm
        tm.get_manifest(reload=True)
        return self.tbl.start(debug=debug)

    # -- files ---------------------------------------------------------------
    @property
    def logs(self) -> Path:
        return self.home / "logs"

    def files(self, cat):
        return sorted(self.logs.glob(f"{cat}-*.jsonl"))

    def lines(self, cat):
        out = []
        for f in self.files(cat):
            out += read_jsonl(f)
        return out

    def stderr_lines(self):
        return [l for l in self.err.getvalue().splitlines() if l.startswith("[tb_logger]")]


def run_python(code: str, args=(), env=None, cwd=None, isolated=True):
    cmd = [sys.executable] + (["-I"] if isolated else []) + ["-c", code, *args]
    return subprocess.run(cmd, env=env, cwd=cwd, capture_output=True, text=True,
                          encoding="utf-8", errors="replace", timeout=SUBPROCESS_TIMEOUT)


# Child prelude: register toolboxv2 as a bare namespace so only tb_logger and
# tb_manifest load (toolboxv2/__init__.py has side effects outside the package).
CHILD_PRELUDE = r"""
import json, sys, types
pkg = types.ModuleType("toolboxv2")
pkg.__path__ = [sys.argv[1]]
sys.modules["toolboxv2"] = pkg
def foreign():
    return sorted(m for m in sys.modules if m.startswith("toolboxv2") and m != "toolboxv2"
                  and not m.startswith(("toolboxv2.tb_logger", "toolboxv2.tb_manifest")))
"""
