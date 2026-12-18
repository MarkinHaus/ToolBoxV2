"""specs.md E6, E8, E9, E10, E14, E19, E20, §6 Antwort, §7: sending to a real
local OpenObserve-shaped server over TLS with our own CA.
"""
import base64
import json
import os
import subprocess
import sys
import time
import unittest

from ._helpers import (CHILD_PRELUDE, INGEST_TOKEN, INGEST_USER, STREAMS, TB_PKG_DIR,
                       LoggerCase, free_port, manifest_yaml, run_python, wait_until)

E = STREAMS["error"]


class RequestShapeTest(LoggerCase):

    def test_post_json_array_basic_token_to_stream(self):
        srv = self.server()
        self.start(endpoint=srv.endpoint)
        self.tbl.get_logger().error("hello o2")
        self.assertTrue(self.tbl.flush())
        (req,) = srv.ingest_requests()
        self.assertEqual(req["path"], f"/api/default/{E}/_json")
        auth = base64.b64decode(req["headers"]["Authorization"][6:]).decode()
        self.assertEqual(auth, f"{INGEST_USER}:{INGEST_TOKEN}")
        body = json.loads(req["body"])
        self.assertEqual([r["msg"] for r in body], ["hello o2"])
        # byte-identical to the local file (E7: what is sent is traceable)
        local = self.files("error")[0].read_bytes().splitlines()
        self.assertEqual([json.dumps(r, sort_keys=True) for r in body],
                         [json.dumps(json.loads(l), sort_keys=True) for l in local])

    def test_token_never_in_files_or_manifest(self):
        srv = self.server()
        self.start(endpoint=srv.endpoint)
        self.tbl.get_logger().error("leaking %s", INGEST_TOKEN)
        self.tbl.flush()
        for p in self.home.rglob("*"):
            if p.is_file():
                self.assertNotIn(INGEST_TOKEN, p.read_text(encoding="utf-8", errors="ignore"), p)


class CategorySwitchTest(LoggerCase):

    def test_defaults_error_only(self):
        srv = self.server()
        self.start(endpoint=srv.endpoint, send={})
        log = self.tbl.get_logger()
        log.warning("sys")
        log.error("err")
        self.tbl.AuditLogger(log).log_action("u", "A", "/r")
        self.assertTrue(self.tbl.flush())
        self.assertEqual({r["path"] for r in srv.ingest_requests()}, {f"/api/default/{E}/_json"})
        self.assertEqual(len(self.lines("system")), 1)
        self.assertEqual(len(self.lines("audit")), 1)

    def test_each_category_on_its_own_stream(self):
        srv = self.server()
        self.start(endpoint=srv.endpoint, send={"system": True, "audit": True, "error": False})
        log = self.tbl.get_logger()
        log.warning("sys")
        log.error("err")
        self.tbl.AuditLogger(log).log_action("u", "A", "/r")
        self.assertTrue(self.tbl.flush())
        self.assertEqual([r["msg"] for r in srv.records("system_logs")], ["sys"])
        self.assertEqual(len(srv.records("audit_logs")), 1)
        self.assertEqual(srv.records(E), [])

    def test_empty_endpoint_sends_nothing(self):
        self.start(endpoint="")
        self.tbl.get_logger().error("local only")
        self.assertTrue(self.tbl.flush())
        self.assertEqual(self.stderr_lines(), [])


class AnswerTest(LoggerCase):

    def test_5xx_retried_same_batch_stored_once(self):
        srv = self.server()
        srv.script = [(503, None)]
        self.start(endpoint=srv.endpoint)
        self.tbl.get_logger().error("retry me")
        wait_until(lambda: srv.records(E), timeout=30)
        reqs = srv.ingest_requests()
        self.assertEqual(len(reqs), 2)
        self.assertEqual(reqs[0]["body"], reqs[1]["body"])
        self.assertEqual([r["msg"] for r in srv.records(E)], ["retry me"])

    def test_partial_write_not_retried_loud_once(self):
        srv = self.server()
        srv.script = [(200, {"code": 200, "status": [
            {"name": E, "successful": 1, "failed": 1, "error": "bad field"}]})]
        log = self.tbl.get_logger()
        log.error("a")                       # queued before start -> one batch
        log.error("b")
        self.start(endpoint=srv.endpoint)
        self.assertTrue(self.tbl.flush())
        time.sleep(1.5)
        self.assertEqual(len(srv.ingest_requests()), 1)
        lines = self.stderr_lines()
        self.assertEqual(len(lines), 1, lines)
        self.assertIn("failed", lines[0])

    def test_400_batch_kept_in_rejected_then_continue(self):
        srv = self.server()
        srv.script = [(400, {"code": 400, "message": "stream x: records could not be ingested"})]
        self.start(endpoint=srv.endpoint)
        log = self.tbl.get_logger()
        log.error("rejected one")
        wait_until(lambda: srv.ingest_requests())
        log.error("after")
        self.assertTrue(self.tbl.flush())
        rej = list((self.logs / "rejected").glob("error-*.jsonl"))
        self.assertEqual(len(rej), 1)
        self.assertIn("rejected one", rej[0].read_text(encoding="utf-8"))
        self.assertEqual([r["msg"] for r in srv.records(E)], ["after"])
        self.assertEqual(len(self.stderr_lines()), 1)

    def test_401_loud_once_then_pause(self):
        srv = self.server(token="o2oi_other_token_xxxxxxxxxxxxxxxxxxxxx")
        self.start(endpoint=srv.endpoint)
        log = self.tbl.get_logger()
        log.error("x")
        wait_until(lambda: srv.ingest_requests())
        log.error("y")
        time.sleep(3)
        self.assertEqual(len(srv.ingest_requests()), 1)
        self.assertEqual(len(self.stderr_lines()), 1)
        self.assertIn("401", self.tbl.status()["error"]["last_error"])


class LoudOnceTest(LoggerCase):

    def test_outage_one_line_recovery_one_line(self):
        port = free_port()
        self.start(endpoint=f"https://127.0.0.1:{port}")
        self.tbl.get_logger().error("x")
        wait_until(lambda: self.tbl.status()["error"]["failures"] >= 2, timeout=30)
        self.assertEqual(len(self.stderr_lines()), 1, self.stderr_lines())
        srv = self.server(port=port)
        wait_until(lambda: srv.records(E), timeout=90)
        wait_until(lambda: len(self.stderr_lines()) == 2)
        time.sleep(0.5)
        self.assertEqual(len(self.stderr_lines()), 2, self.stderr_lines())
        self.assertEqual(self.tbl.status()["error"]["last_error"], "")


class TlsTest(LoggerCase):

    def test_unknown_ca_not_sent_loud(self):
        srv = self.server()
        self.start(endpoint=srv.endpoint, ca_file=None)          # system trust store only
        self.tbl.get_logger().error("x")
        wait_until(lambda: self.tbl.status()["error"]["failures"] >= 1)
        self.assertEqual(srv.records(E), [])
        self.assertIn("certificate", self.tbl.status()["error"]["last_error"].lower())
        self.assertEqual(len(self.stderr_lines()), 1)

    def test_http_only_loopback(self):
        srv = self.server(tls=False)
        self.start(endpoint=srv.endpoint)                       # http://127.0.0.1:<port>
        self.tbl.get_logger().error("loopback http")
        self.assertTrue(self.tbl.flush())
        self.assertEqual(len(srv.records(E)), 1)

    def test_http_remote_refused_unless_allowed(self):
        self.start(endpoint="http://tb-logger-test.invalid:5080")
        self.tbl.get_logger().error("x")
        wait_until(lambda: self.tbl.status()["error"]["last_error"])
        refused = self.tbl.status()["error"]["last_error"]
        self.assertIn("https", refused)
        self.tbl.shutdown()
        self.start(endpoint="http://tb-logger-test.invalid:5080",
                   extra_ingest="    allow_http_hosts: [tb-logger-test.invalid]\n")
        self.tbl.get_logger().error("y")
        wait_until(lambda: self.tbl.status()["error"]["failures"] >= 1)
        self.assertNotIn("https", self.tbl.status()["error"]["last_error"])


_CHILD = CHILD_PRELUDE + r"""
import toolboxv2.tb_logger as tbl
tbl.start()
for i in range(300):
    tbl.get_logger().error("%s-%d", sys.argv[2], i)
tbl.shutdown(timeout=20)
"""


class TwoProcessesTest(LoggerCase):
    """E19: shared day file, exactly one sender (lock), nothing twice, nothing lost."""

    def test_two_processes_each_record_once(self):
        srv = self.server()
        self.write_manifest(manifest_yaml(endpoint=srv.endpoint))
        env = dict(os.environ)
        procs = [subprocess.Popen(
            [sys.executable, "-I", "-c", _CHILD, str(TB_PKG_DIR), name],
            env=env, cwd=str(self.tmp)) for name in ("p1", "p2")]
        for p in procs:
            self.assertEqual(p.wait(120), 0)
        wait_until(lambda: len(srv.records(E)) >= 600, timeout=60)
        time.sleep(1)
        msgs = sorted(r["msg"] for r in srv.records(E))
        self.assertEqual(msgs, sorted(f"{n}-{i}" for n in ("p1", "p2") for i in range(300)))
        self.assertEqual(len(self.lines("error")), 600)


if __name__ == "__main__":
    unittest.main()
