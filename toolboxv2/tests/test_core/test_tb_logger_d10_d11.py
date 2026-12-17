"""tb_logger, owner decisions 2026-12-16:
D10 b: the terminal shows no secrets (key, pattern, .env value); pseudonyms and IPs stay readable.
D11 b: a .env readable by others is set to 0600 when tb_logger starts, said once.
"""
import os
import stat
import subprocess
import sys
import unittest

from toolboxv2.tb_logger.tests._helpers import LoggerCase

ENV_VALUE = "Wert-aus-der-env-1234"


class TerminalSecretsTest(LoggerCase):                     # D10

    def _terminal(self):
        return [l for l in self.err.getvalue().splitlines() if "CRITICAL" in l or "Error" in l]

    def test_secrets_redacted_rest_readable(self):
        (self.home / ".env").write_text(f"MY_SERVICE_VALUE={ENV_VALUE}\n")
        os.environ["MY_SERVICE_VALUE"] = ENV_VALUE
        log = self.start()
        log.critical("auth Bearer abcdef0123456789xyz value %s by bob@example.com from 10.1.2.3",
                     ENV_VALUE)
        try:
            raise RuntimeError("password=hunter2hunter2")
        except RuntimeError:
            log.critical("failed", exc_info=True)
        out = self.err.getvalue()
        self.assertNotIn("abcdef0123456789xyz", out)
        self.assertNotIn(ENV_VALUE, out)
        self.assertNotIn("hunter2hunter2", out)
        self.assertIn("[REDACTED]", out)
        self.assertIn("bob@example.com", out)           # D10 b: no pseudonyms on the terminal
        self.assertIn("10.1.2.3", out)

    def test_before_start_patterns_apply(self):
        # fresh interpreter: other tests in this process may have replaced the handlers
        p = subprocess.run([sys.executable, "-c",
                            "import toolboxv2.tb_logger as t\n"
                            "t.get_logger().critical('early sk-ant-abcdefghijklmnop1234')"],
                           env=dict(os.environ), capture_output=True, text=True, timeout=120)
        self.assertEqual(0, p.returncode, p.stderr)
        self.assertNotIn("sk-ant-abcdefghijklmnop1234", p.stderr)
        self.assertIn("early [REDACTED]", p.stderr)


class EnvOwnerOnlyTest(LoggerCase):                        # D11

    def _said(self):
        return [l for l in self.stderr_lines() if "readable by others" in l]

    def test_open_env_tightened_once(self):
        if os.name != "posix":
            return                                         # file modes: POSIX only
        env = self.home / ".env"
        env.write_text(f"TB_LOG_SALT={self.salt}\n")
        env.chmod(0o644)
        self.start()
        self.assertEqual(0o600, stat.S_IMODE(env.stat().st_mode))
        self.assertEqual(1, len(self._said()), self.stderr_lines())
        self.tbl.shutdown(timeout=1.0)
        self.start()                                       # second start: nothing to say
        self.assertEqual(1, len(self._said()), self.stderr_lines())

    def test_owner_only_env_left_alone(self):
        if os.name != "posix":
            return
        env = self.home / ".env"
        env.write_text(f"TB_LOG_SALT={self.salt}\n")
        env.chmod(0o600)
        self.start()
        self.assertEqual(0o600, stat.S_IMODE(env.stat().st_mode))
        self.assertEqual([], self._said())


if __name__ == "__main__":
    unittest.main()
