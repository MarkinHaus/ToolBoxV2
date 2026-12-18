"""specs.md §3, §4, E6, E11: record format, category per entry (fixes C),
fixed logger name (fixes B), audit API.

Through the operating entry: tb_logger.start() with a real manifest in a temp
TB_HOME, logging via get_logger() / AuditLogger.log_action, reading the files.
"""
import logging
import socket
import time
import unittest

from ._helpers import LoggerCase, SALT, wait_until
from toolboxv2.tb_logger.anonymize import Anonymizer


class FormatTest(LoggerCase):

    def test_error_line_has_spec_fields(self):
        self.start()
        log = self.tbl.get_logger()
        try:
            raise ValueError("boom")
        except ValueError:
            log.error("failed %s", "op", exc_info=True,
                      extra={"obj": object(), "n": 1})
        before = time.time()
        self.assertTrue(self.tbl.flush())
        (rec,) = self.lines("error")
        self.assertEqual(rec["level"], "ERROR")
        self.assertEqual(rec["cat"], "error")
        self.assertEqual(rec["msg"], "failed op")
        self.assertEqual(rec["logger"], "toolboxV2")
        self.assertEqual(rec["instance"], "tbv2_test")
        self.assertEqual(rec["func"], "test_error_line_has_spec_fields")
        self.assertIn("ValueError: boom", rec["exc"])
        self.assertEqual(rec["extra"]["n"], 1)
        self.assertIsInstance(rec["extra"]["obj"], str)
        self.assertIsInstance(rec["_timestamp"], int)
        self.assertLessEqual(abs(rec["_timestamp"] / 1e6 - before), 5)
        self.assertTrue(rec["ts"].endswith("Z"))
        for key in ("module", "line", "pid"):
            self.assertIn(key, rec)

    def test_no_hostname_in_line(self):
        self.start()
        self.tbl.get_logger().error("x")
        self.tbl.flush()
        (rec,) = self.lines("error")
        self.assertFalse({"host", "hostname", "node"} & set(rec))
        self.assertNotIn(socket.gethostname(), (self.files("error")[0]).read_text(encoding="utf-8"))


class CategoryTest(LoggerCase):

    def test_category_per_entry_in_one_batch(self):
        self.start()
        log = self.tbl.get_logger()
        audit = self.tbl.AuditLogger(log)
        audit.log_action("user_1", "LOGIN", "/auth")      # first in the batch
        log.info("system info")
        log.warning("system warning")
        log.error("an error")
        log.critical("critical error")
        log.error("audit wins over level", extra={"audit_action": "DELETE"})
        self.assertTrue(self.tbl.flush())
        self.assertEqual([r["msg"] for r in self.lines("system")], ["system info", "system warning"])
        self.assertEqual([r["msg"] for r in self.lines("error")], ["an error", "critical error"])
        self.assertEqual(len(self.lines("audit")), 2)
        self.assertEqual({r["cat"] for r in self.lines("audit")}, {"audit"})

    def test_below_file_level_not_written(self):
        self.start(log_level="WARNING")
        log = self.tbl.get_logger()
        log.info("dropped by level")
        log.warning("kept")
        self.tbl.flush()
        self.assertEqual([r["msg"] for r in self.lines("system")], ["kept"])


class LoggerNameTest(LoggerCase):

    def test_fixed_name_across_restarts_and_debug(self):
        self.assertEqual(self.tbl.LOGGER_NAME, "toolboxV2")
        a = self.start()
        self.tbl.shutdown()
        b = self.start(debug=True)
        self.assertIs(a, b)
        self.assertIs(self.tbl.get_logger(), logging.getLogger("toolboxV2"))
        child = logging.getLogger("toolboxV2.mods.x")
        child.error("from child")
        self.tbl.flush()
        self.assertEqual([r["logger"] for r in self.lines("error")], ["toolboxV2.mods.x"])

    def test_records_before_start_are_kept(self):
        self.tbl.get_logger().error("before start")
        self.start()
        self.assertTrue(self.tbl.flush())
        self.assertEqual([r["msg"] for r in self.lines("error")], ["before start"])

    def test_start_is_idempotent_one_thread(self):
        import threading
        self.start()
        self.tbl.start()
        self.tbl.start()
        names = [t.name for t in threading.enumerate()]
        self.assertEqual(names.count("tb-logger"), 1)
        self.tbl.shutdown()
        wait_until(lambda: "tb-logger" not in [t.name for t in threading.enumerate()])


class AuditTest(LoggerCase):

    def test_log_action_signature_and_pseudonym(self):
        self.start()
        audit = self.tbl.AuditLogger(self.tbl.get_logger())
        audit.log_action("user_42", "LOGIN", "/auth/login")
        audit.log_action("user_42", "UPDATE", "/profile", status="FAILURE",
                         details={"field": "email", "password": "hunter22"}, ip="203.0.113.9")
        self.assertTrue(self.tbl.flush())
        first, second = self.lines("audit")
        p = Anonymizer(SALT).pseudonym("user_42")
        self.assertEqual(first["audit"], {"action": "LOGIN", "user": p, "resource": "/auth/login",
                                          "status": "SUCCESS", "details": {}})
        self.assertEqual(second["audit"]["status"], "FAILURE")
        self.assertEqual(second["audit"]["details"], {"field": "email", "password": "[REDACTED]"})
        self.assertEqual(second["extra"]["ip"], "203.0.113.0")
        text = "".join(f.read_text(encoding="utf-8") for f in self.files("audit"))
        self.assertNotIn("user_42", text)
        self.assertNotIn("hunter22", text)

    def test_audit_off_still_written_locally(self):
        self.start(send={"audit": False})
        self.tbl.AuditLogger(self.tbl.get_logger()).log_action("u", "A", "/r")
        self.tbl.flush()
        self.assertEqual(len(self.lines("audit")), 1)


if __name__ == "__main__":
    unittest.main()
