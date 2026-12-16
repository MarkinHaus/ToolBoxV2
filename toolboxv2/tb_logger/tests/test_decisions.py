"""OODA 4 decisions approved by the owner: D2 (F22), D3 (F25), D8."""
import logging

from ._helpers import LoggerCase


class DiskFailureTest(LoggerCase):                 # D2 / F22

    def test_flush_gives_up_and_says_so_once(self):
        blocker = self.home / "not_a_dir"
        blocker.write_text("x", encoding="utf-8")   # logs_dir is a file: every write fails
        self.start(logs_dir="./not_a_dir/logs")
        log = self.tbl.get_logger()
        for i in range(3):
            log.warning("w%d", i)
            self.assertFalse(self.tbl.flush(timeout=2.0))
        said = [l for l in self.stderr_lines() if "could not" in l or "cannot" in l]
        self.assertEqual(len(said), 1, self.stderr_lines())
        self.tbl.shutdown(timeout=1.0)
        self.assertTrue(any("lost" in l for l in self.stderr_lines()), self.stderr_lines())


class AuditAlwaysWrittenTest(LoggerCase):          # D3 / F25

    def test_audit_written_below_file_level(self):
        self.start(log_level="ERROR")
        self.tbl.AuditLogger(self.tbl.get_logger()).log_action(
            user_id="u1", action="login", resource="/x", status="SUCCESS")
        self.tbl.get_logger().info("dropped")
        self.assertTrue(self.tbl.flush(timeout=5.0))
        self.assertEqual(len(self.lines("audit")), 1)
        self.assertEqual(self.lines("system"), [])


class AnsiStrippedTest(LoggerCase):                # D8

    def test_colour_codes_removed_text_kept(self):
        self.start()
        log = self.tbl.get_logger()
        log.warning("\x1b[100mgrey\x1b[0m and \x1b[1;31mred\x1b[0m \x1b]8;;http://a\x07link\x1b]8;;\x07")
        try:
            raise ValueError("\x1b[31mboom\x1b[0m")
        except ValueError:
            log.error("failed", exc_info=True)
        self.assertTrue(self.tbl.flush(timeout=5.0))
        sys_msg = self.lines("system")[0]["msg"]
        self.assertEqual(sys_msg, "grey and red link")
        err = self.lines("error")[0]
        self.assertNotIn("\x1b", err["exc"])
        self.assertIn("ValueError: boom", err["exc"])
