"""OODA 5 tb_logger: `tb logs` runs without the App and keeps its exit code
(F28, F29); the old `tb obs` points to `tb logs` instead of running `tb status` (F30).

Real process boundary: `python -m toolboxv2` in a fresh interpreter, temp TB_HOME.
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

APP_STATE = (".data", ".info", "logs")      # what an App start leaves in TB_HOME


class LogsRunnerTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name) / "home"
        self.home.mkdir()
        self.cwd = Path(self._tmp.name) / "cwd"
        self.cwd.mkdir()

    def _tb(self, *args):
        env = {k: v for k, v in os.environ.items()
               if not k.startswith(("TB_", "OPENOBSERVE_")) and k != "TOOLBOX_LOGGING_LEVEL"}
        env["TB_HOME"] = str(self.home)
        return subprocess.run([sys.executable, "-m", "toolboxv2", *args], env=env,
                              cwd=self.cwd, capture_output=True, text=True, timeout=120)

    def _no_app_state(self):
        left = [n for n in APP_STATE if (self.home / n).exists()]
        self.assertEqual([], left, "the App was started")

    def test_status_without_app(self):
        p = self._tb("logs", "status")
        self.assertEqual(0, p.returncode, p.stderr)
        self.assertIn("pending", p.stdout)
        self._no_app_state()

    def test_error_exit_code_is_kept(self):
        p = self._tb("logs", "send", "on", "telemetry")
        self.assertEqual(2, p.returncode, p.stdout + p.stderr)
        self.assertIn("unknown category 'telemetry'", p.stderr)
        self._no_app_state()

    def test_main_flag_before_runner(self):
        p = self._tb("--debug", "logs", "status")
        self.assertEqual(0, p.returncode, p.stderr)
        self.assertIn("pending", p.stdout)

    def test_old_obs_points_to_logs(self):
        p = self._tb("obs", "status")
        self.assertEqual(2, p.returncode, p.stdout + p.stderr)
        self.assertIn("tb obs was replaced by tb logs", p.stderr)
        self.assertNotIn("P2P", p.stdout)
        self._no_app_state()


if __name__ == "__main__":
    unittest.main()
