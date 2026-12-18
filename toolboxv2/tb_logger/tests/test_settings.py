"""specs.md §8 (manifest block, tb_manifest schema), §5 Salt, E9, E13, E15, E18."""
import os
import re
import stat
import unittest

from dotenv import dotenv_values

from ._helpers import LoggerCase, manifest_yaml
from toolboxv2 import tb_manifest as tm
from toolboxv2.tb_logger.anonymize import Anonymizer


class SchemaDefaultsTest(LoggerCase):
    """The schema change in tb_manifest: defaults as in specs §8 / E13."""

    def test_defaults(self):
        (self.home / "tb-manifest.yaml").write_text("app: {name: T}\n", encoding="utf-8")
        o = tm.get_manifest(reload=True).observability
        self.assertEqual((o.send.system, o.send.audit, o.send.error), (False, False, True))
        self.assertEqual(o.terminal_level, "WARNING")
        self.assertTrue(o.ingest.verify_ssl)
        self.assertEqual(o.ingest.endpoint, "")
        self.assertEqual(dict(o.ingest.streams), {"system": "system_logs",
                                                  "audit": "audit_logs", "error": "error_logs"})
        self.assertEqual(o.ingest.allow_http_hosts, [])
        self.assertEqual((o.ingest.flush_interval_ms, o.ingest.batch_max_kb), (200, 1024))
        self.assertEqual((o.server.port, o.server.bind, o.server.data_dir),
                         (5080, "127.0.0.1", ".data/openobserve"))
        self.assertNotIn(":latest", o.server.image)
        self.assertRegex(o.server.image, r":v?\d+\.\d+")
        self.assertEqual((o.cleanup.max_age_days, o.cleanup.max_size_mb, o.cleanup.keep_audit),
                         (30, 500, True))
        self.assertTrue(o.dashboard.verify_ssl)                       # E13

    def test_secret_fields_default_to_env_syntax(self):
        from toolboxv2.tb_manifest.schema import TBManifest
        o = TBManifest().model_dump(mode="json")["observability"]
        for value in (o["salt"], o["ingest"]["user"], o["ingest"]["token"],
                      o["server"]["root_password"]):
            self.assertRegex(value, r"^\$\{[A-Z_]+:?.*\}$")


class SaltTest(LoggerCase):
    salt = None                        # TB_LOG_SALT not set

    def test_generated_once_into_env_file_never_manifest(self):
        self.start()
        env_file = self.home / ".env"
        values = dotenv_values(env_file)
        salt = values.get("TB_LOG_SALT")
        self.assertRegex(salt or "", r"^[0-9a-f]{64}$")
        if os.name == "posix":
            self.assertEqual(stat.S_IMODE(env_file.stat().st_mode), 0o600)
        self.assertNotIn(salt, (self.home / "tb-manifest.yaml").read_text(encoding="utf-8"))
        audit = self.tbl.AuditLogger(self.tbl.get_logger())
        audit.log_action("user_42", "A", "/r")
        self.tbl.shutdown()
        # restart in the same installation: same salt, same pseudonym
        self.start()
        audit.log_action("user_42", "B", "/r")
        self.tbl.flush()
        self.assertEqual(dotenv_values(env_file).get("TB_LOG_SALT"), salt)
        users = {r["audit"]["user"] for r in self.lines("audit")}
        self.assertEqual(users, {Anonymizer(salt).pseudonym("user_42")})

    def test_existing_env_file_appended_not_overwritten(self):
        (self.home / ".env").write_text("KEEP=me\n", encoding="utf-8")
        self.start()
        values = dotenv_values(self.home / ".env")
        self.assertEqual(values["KEEP"], "me")
        self.assertIn("TB_LOG_SALT", values)


class LevelTest(LoggerCase):

    def test_legacy_env_warns_once_and_has_no_effect(self):
        os.environ["TOOLBOX_LOGGING_LEVEL"] = "DEBUG"
        self.start(log_level="WARNING")
        log = self.tbl.get_logger()
        log.info("not written")
        log.warning("written")
        self.tbl.flush()
        self.tbl.shutdown()
        self.start(log_level="WARNING")              # second start: no second warning
        self.assertEqual([r["msg"] for r in self.lines("system")], ["written"])
        hits = [l for l in self.stderr_lines() if "TOOLBOX_LOGGING_LEVEL" in l]
        self.assertEqual(len(hits), 1, self.stderr_lines())

    def test_debug_writes_debug(self):
        self.start(log_level="WARNING", debug=True)
        self.tbl.get_logger().debug("dbg")
        self.tbl.flush()
        self.assertEqual([r["msg"] for r in self.lines("system")], ["dbg"])


class SecretValuesTest(LoggerCase):
    """E18 + E9: values from TB_HOME/.env (>= 8 chars) and resolved ${VAR} secrets are redacted."""

    def test_env_file_values_redacted_in_files(self):
        (self.home / ".env").write_text("DB_PASS=Zq9!plain-db-pass\nSHORT=abc\n", encoding="utf-8")
        os.environ["DB_PASS"] = "Zq9!plain-db-pass"
        self.start()
        self.tbl.get_logger().error("connect Zq9!plain-db-pass abc")
        self.tbl.flush()
        (rec,) = self.lines("error")
        self.assertEqual(rec["msg"], "connect [REDACTED] abc")


if __name__ == "__main__":
    unittest.main()
