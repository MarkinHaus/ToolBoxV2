"""OODA 5: removed path envs warn once on stderr, the value is never taken over.

Real process boundary: a fresh interpreter imports toolboxv2 with a
controlled env (Regel 6: temp TB_HOME, no global state touched).
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

LEGACY = ("TB_DATA_DIR", "TB_INSTALL_DIR", "TB_MANIFEST_DIR",
          "TB_DIST_DIR", "TOOLBOX_HOME")
PROBE = ("import toolboxv2\n"
         "from toolboxv2.tb_manifest import paths\n"
         "print(paths.home())\n"
         "print(paths.data_root())\n")


class LegacyEnvWarningTest(unittest.TestCase):

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.home = Path(self._tmp.name) / "home"
        self.home.mkdir()
        self.elsewhere = Path(self._tmp.name) / "elsewhere"

    def _run(self, extra, code=PROBE):
        env = {k: v for k, v in os.environ.items()
               if k not in LEGACY and k != "_TB_LEGACY_ENV_WARNED"}
        env["TB_HOME"] = str(self.home)
        env.update(extra)
        return subprocess.run([sys.executable, "-c", code], env=env,
                              capture_output=True, text=True, timeout=120)

    def _lines(self, proc):
        return [l for l in proc.stderr.splitlines() if "has no effect any more" in l]

    def test_each_set_legacy_env_warns_once_and_is_ignored(self):
        for name in LEGACY:
            with self.subTest(env=name):
                p = self._run({name: str(self.elsewhere)})
                self.assertEqual(0, p.returncode, p.stderr)
                lines = self._lines(p)
                self.assertEqual(1, len(lines), p.stderr)
                self.assertIn(name, lines[0])
                self.assertIn("TB_HOME", lines[0])
                home, data = p.stdout.splitlines()[-2:]
                self.assertEqual(self.home.resolve(), Path(home).resolve())
                self.assertEqual((self.home / ".data").resolve(), Path(data).resolve())
                self.assertNotIn(str(self.elsewhere), p.stdout)

    def test_gegenprobe_no_legacy_env_no_warning(self):
        p = self._run({})
        self.assertEqual(0, p.returncode, p.stderr)
        self.assertEqual([], self._lines(p))

    def test_empty_value_does_not_warn(self):
        p = self._run({"TB_DATA_DIR": ""})
        self.assertEqual([], self._lines(p))

    def test_legacy_env_from_old_env_file_warns(self):
        (self.home / ".env").write_text(
            "TOOLBOX_HOME=" + str(self.elsewhere) + "\nTB_DIST_DIR=/x\n", encoding="utf-8")
        p = self._run({})
        names = sorted(n for n in LEGACY if any(n in l for l in self._lines(p)))
        self.assertEqual(["TB_DIST_DIR", "TOOLBOX_HOME"], names, p.stderr)

    def test_child_process_does_not_repeat_warning(self):
        child = ("import subprocess, sys\n"
                 "import toolboxv2\n"
                 "r = subprocess.run([sys.executable, '-c', 'import toolboxv2'],"
                 " capture_output=True, text=True, timeout=120)\n"
                 "sys.stderr.write('CHILD:' + r.stderr)\n")
        p = self._run({"TB_DATA_DIR": str(self.elsewhere)}, code=child)
        self.assertEqual(0, p.returncode, p.stderr)
        parent, _, child_err = p.stderr.partition("CHILD:")
        self.assertEqual(1, parent.count("has no effect any more"), p.stderr)
        self.assertEqual(0, child_err.count("has no effect any more"), p.stderr)


if __name__ == "__main__":
    unittest.main()
