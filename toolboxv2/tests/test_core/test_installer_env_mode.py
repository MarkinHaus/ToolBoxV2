"""OODA 5 tb_logger, F31: the installer creates .env owner-only (0600).

The .env later holds TB_JWT_SECRET and TB_LOG_SALT. Real bash runs the
installer's own phase_write_manifests; only its output helpers are stubbed.
"""
import os
import shutil
import stat
import subprocess
import tempfile
import unittest
from pathlib import Path

INSTALLER = Path(__file__).resolve().parents[3] / "installer.sh"
SCRIPT = r'''
set -euo pipefail
source <(sed -n '/^phase_write_manifests() {/,/^}/p' "$1")
step() { :; }; log() { :; }; info() { :; }; yaml_get() { echo "${3:-}"; }
umask 022
phase_write_manifests 0.1.29
'''


class InstallerEnvModeTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.root = Path(self._tmp.name)
        self.install = self.root / "tbv2"
        self.install.mkdir()

    def _run(self):
        env = {"PATH": os.environ.get("PATH", "/usr/bin:/bin"), "HOME": str(self.root),
               "INSTALL_PATH": str(self.install), "ENVIRONMENT": "development",
               "INSTALL_MODE": "uv", "INSTANCE_ID": "tbv2_main", "OS": "linux",
               "FEATURES": "core", "FEATURES_IMMUTABLE": "mini", "INSTALLER_VERSION": "t",
               "PYTHON_BIN": "python3", "RUNTIME": "uv", "SOURCE_BRANCH": "master",
               "SOURCE_FROM": "git", "TB_CORE_BUILD": "", "UV_BIN": "uv"}
        return subprocess.run(["bash", "-c", SCRIPT, "x", str(INSTALLER)], env=env,
                              capture_output=True, text=True, timeout=60)

    def test_new_env_file_is_0600(self):
        if os.name != "posix" or not shutil.which("bash"):
            return                                   # file modes: POSIX only
        p = self._run()
        self.assertEqual(0, p.returncode, p.stderr)
        env_file = self.install / ".env"
        self.assertIn("TB_ENV=", env_file.read_text())
        self.assertEqual(0o600, stat.S_IMODE(env_file.stat().st_mode))

    def test_existing_env_file_untouched(self):
        if os.name != "posix" or not shutil.which("bash"):
            return
        env_file = self.install / ".env"
        env_file.write_text("MINE=1\n")
        env_file.chmod(0o640)
        p = self._run()
        self.assertEqual(0, p.returncode, p.stderr)
        self.assertEqual("MINE=1\n", env_file.read_text())
        self.assertEqual(0o640, stat.S_IMODE(env_file.stat().st_mode))


if __name__ == "__main__":
    unittest.main()
