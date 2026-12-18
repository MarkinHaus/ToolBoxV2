"""F48 (owner run 2026-12-18, real O2 `toolbox-openobserve`): `connect` with org `default`
failed with "HTTP 404 Organization not found" and no way forward; a wrong login gave a bare 401.

OpenObserve v1.2.0, src/api/common/src/auth/validator.rs `check_and_create_org`: an org that
does not exist is a 404 before the token handler runs; O2 only creates it on a root *ingest*.
GET /api/organizations lists the account's orgs ({"data": [{"identifier", "name"}]}).
connect now names the existing orgs and the command to use, and says what a 401 means.
"""
import base64
import json
import os
import secrets
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

from toolboxv2.tb_logger.tests.test_openobserve import _O2Case

ROOT = ("root@example.com", "R00t-Pass#1")


class _OrgO2:
    def __init__(self, orgs, version="v1.2.0", materialized=None):
        self.orgs = dict(orgs)                       # identifier -> name (as listed)
        self.version = version
        self.real = set(self.orgs if materialized is None else materialized)
        self.tokens = {}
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

            def _login_ok(self):
                want = "Basic " + base64.b64encode(f"{ROOT[0]}:{ROOT[1]}".encode()).decode()
                return self.headers.get("Authorization") == want

            def do_GET(self):
                if self.path == "/config":
                    return self._send(200, {"version": outer.version})
                if not self._login_ok():
                    return self._send(401, {"code": 401, "message": "Unauthorized Access"})
                if self.path == "/api/organizations":
                    return self._send(200, {"data": [{"id": n, "identifier": i, "name": nm}
                                                     for n, (i, nm) in enumerate(outer.orgs.items())]})
                return self._send(404, {"code": 404, "message": "not found"})

            def do_POST(self):
                self.rfile.read(int(self.headers.get("Content-Length", 0)))
                if not self._login_ok():
                    return self._send(401, {"code": 401, "message": "Unauthorized Access"})
                org = self.path.strip("/").split("/")[1]
                if org not in outer.real:
                    return self._send(404, {"code": 404, "message": "Organization not found"})
                tok = "o2oi_" + secrets.token_hex(16)
                outer.tokens[org] = tok
                return self._send(200, {"data": {"name": "n", "token": tok, "enabled": True}})

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), H)
        self.url = f"http://127.0.0.1:{self.httpd.server_address[1]}"
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()

    def close(self):
        self.httpd.shutdown()
        self.httpd.server_close()


class ConnectOrgTest(_O2Case):

    def setUp(self):
        super().setUp()
        os.environ.pop("OPENOBSERVE_INGEST_USER", None)
        os.environ.pop("OPENOBSERVE_INGEST_TOKEN", None)
        self.manifest(5080)

    def _fake(self, orgs, **kw):
        f = _OrgO2(orgs, **kw)
        self.addCleanup(f.close)
        return f

    def _fail(self, fake, org="default", login=ROOT):
        with self.assertRaises(self.o2.ServerSetupError) as cm:
            self.o2.connect(fake.url, org, admin_user=login[0], admin_password=login[1])
        return str(cm.exception)

    def test_missing_org_names_existing_ones_and_the_command(self):
        fake = self._fake({"main_org": "Main", "x_7": "x_7"})
        msg = self._fail(fake)
        self.assertIn("Organization not found", msg)
        self.assertIn("`main_org` (Main), `x_7`", msg)
        self.assertIn(f"--org main_org", msg)
        self.assertNotIn(ROOT[1], msg)
        self.assertEqual({}, fake.tokens)            # nothing created anywhere

    def test_then_connect_with_named_org_works(self):
        fake = self._fake({"main_org": "Main"})
        r = self.o2.connect(fake.url, "main_org", admin_user=ROOT[0], admin_password=ROOT[1])
        self.assertEqual("main_org", r["org"])
        self.assertIn("main_org", fake.tokens)

    def test_no_org_at_all_says_create_one(self):
        msg = self._fail(self._fake({}))
        self.assertIn("sees none", msg)

    def test_listed_org_refused_names_version_not_missing(self):
        """Owner's O2 v0.60.0: `default` listed, but no ingestion-token API -> 404."""
        msg = self._fail(self._fake({"default": "default"}, version="v0.60.0", materialized=()))
        self.assertIn("OpenObserve v0.60.0 lists `default` but refuses it", msg)
        self.assertIn(f"tested with {self.o2.TESTED_VERSION}", msg)
        self.assertNotIn("does not exist", msg)

    def test_listed_org_refused_on_tested_version_says_no_data_yet(self):
        msg = self._fail(self._fake({"default": "default"}, materialized=()))
        self.assertIn("`default` has never received data", msg)
        self.assertNotIn("update the container", msg)

    def test_wrong_login_says_what_to_use(self):
        msg = self._fail(self._fake({"default": "default"}), login=(ROOT[0], "wrong-pass"))
        self.assertIn("HTTP 401", msg)
        self.assertIn("login refused for `root@example.com`", msg)
        self.assertNotIn("wrong-pass", msg)
