"""D13 (owner 2026-12-17): one O2 ingestion-token name per installation.

OpenObserve v1.2.0 (src/core/src/ingestion_tokens.rs) refuses a second token with the same
name in an org (HTTP 400) and has no DELETE for tokens. With the former fixed name
`tb-logger` a second installation could never `tb logs connect` to the same O2.
Name now: tb-logger-<instance_id>-<8 hex of HMAC(TB_LOG_SALT)>. The default instance_id
`tbv2_main` is shared by many installations, so the salt tag is what makes it unique.
"""
import json
import os
import re
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from toolboxv2 import tb_manifest as tm
from toolboxv2.tb_logger.tests.test_openobserve import _O2Case

ROOT = ("root@example.com", "R00t-Pass#1")


class _TokenO2:
    """Only POST /api/{org}/ingestion-tokens, with O2's duplicate and charset rules."""

    def __init__(self):
        self.names = {}
        outer = self

        class H(BaseHTTPRequestHandler):
            def log_message(self, *a):
                pass

            def _send(self, code, body):
                data = json.dumps(body).encode()
                self.send_response(code)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers.get("Content-Length", 0))) or b"{}")
                org = self.path.strip("/").split("/")[1]
                name = str(body.get("name", "")).strip()
                if not name or len(name) > 256 or not all(c.isalnum() or c in "-_" for c in name):
                    return self._send(400, {"code": 400, "message": "Token name can only contain "
                                            "alphanumeric characters, hyphens, and underscores"})
                if (org, name) in outer.names:
                    return self._send(400, {"code": 400, "message":
                                            f"Token with name '{name}' already exists in this org"})
                tok = "o2oi_" + secrets.token_hex(16)
                outer.names[(org, name)] = tok
                return self._send(200, {"data": {"name": name, "token": tok, "enabled": True}})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class TokenNamePerInstallationTest(_O2Case):

    def setUp(self):
        super().setUp()
        self.fake = _TokenO2()
        self.addCleanup(self.fake.close)
        os.environ.pop("OPENOBSERVE_INGEST_USER", None)
        os.environ.pop("OPENOBSERVE_INGEST_TOKEN", None)

    def _install(self, salt, instance_id=None):
        """Switch to 'another installation': own salt (and optionally instance_id), fresh .env."""
        os.environ["TB_LOG_SALT"] = salt
        (self.home / ".env").write_text(f"TB_LOG_SALT={salt}\n", encoding="utf-8")
        self.manifest(5080)
        if instance_id is not None:
            m = tm.get_manifest()
            m.app.instance_id = instance_id
            tm.save_manifest(m)
            tm.get_manifest(reload=True)

    def _connect(self):
        return self.o2.connect(self.fake.url, "default", admin_user=ROOT[0], admin_password=ROOT[1])

    def test_second_installation_same_default_instance_id_connects(self):
        self._install("a" * 64)
        first = self._connect()["token_name"]
        self._install("b" * 64)                       # same default instance_id tbv2_main
        second = self._connect()["token_name"]
        self.assertNotEqual(first, second)
        self.assertEqual(2, len(self.fake.names))
        for n in (first, second):
            self.assertRegex(n, r"^tb-logger-tbv2_main-[0-9a-f]{8}$")

    def test_name_stable_per_installation_and_rerun_says_why(self):
        self._install("c" * 64)
        name = self.o2.token_name(tm.get_manifest())
        self.assertEqual(name, self.o2.token_name(tm.get_manifest(reload=True)))
        self._connect()
        with self.assertRaises(self.o2.ServerSetupError) as cm:
            self._connect()
        msg = str(cm.exception)
        self.assertIn("already exists", msg)
        self.assertIn("belongs to this installation", msg)

    def test_salt_not_in_name_and_instance_id_sanitized(self):
        salt = "d" * 64
        self._install(salt, instance_id="my.box 01/ä")
        name = self.o2.token_name(tm.get_manifest())
        self.assertNotIn(salt[:8], name)
        self.assertRegex(name, r"^tb-logger-[A-Za-z0-9_-]+-[0-9a-f]{8}$")
        self.assertIn("my-box-01", name)
        self.assertEqual("ok", self._connect() and "ok")   # O2 charset rules accept it
