"""OODA 5 tb_logger, F32: a TB_HOME the app cannot write (root-owned bind mount)
must not crash the app (E10). Found with Docker: PermissionError from ensure_salt.

Runs as root too: `.env` and the manifest lock are directories, so opening
them fails the same way a permission error does.
"""
import json
import unittest

from toolboxv2.tb_logger.tests._helpers import LoggerCase


class UnwritableHomeTest(LoggerCase):
    salt = ""                                        # no TB_LOG_SALT in the env

    def test_start_does_not_crash_and_still_pseudonymizes(self):
        (self.home / ".env").mkdir()
        (self.home / "tb-manifest.yaml.lock").mkdir()
        log = self.tbl.start()                       # must not raise
        self.tbl.AuditLogger(log).log_action(user_id="alice", action="login",
                                             resource="/r", status="SUCCESS")
        self.assertTrue(self.tbl.flush(timeout=5.0))
        lines = (self.logs.glob("audit-*.jsonl"))
        entries = [json.loads(l) for f in lines for l in f.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(1, len(entries))
        self.assertTrue(entries[0]["audit"]["user"].startswith("u_"))
        self.assertNotIn("alice", json.dumps(entries))
        said = [l for l in self.stderr_lines() if "TB_LOG_SALT" in l]
        self.assertEqual(1, len(said), self.stderr_lines())


if __name__ == "__main__":
    unittest.main()
