"""OODA 5: a real `tb` start leaves a clean TB_HOME layout on every OS.

Found in the Docker replay: __main__ built paths as str(dir) + "\\", which
on Linux/macOS created the directories `.info\\` and `.info/pids\\` and pid
files named `pids\\bg-<name>.pid` that pids_dir() readers never see.
Real process boundary, temp TB_HOME and cwd (Regel 6).
"""
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path


class TbHomeLayoutCleanTest(unittest.TestCase):

    def test_tb_start_creates_no_backslash_entries(self):
        with tempfile.TemporaryDirectory() as td:
            home = Path(td) / "home"
            cwd = Path(td) / "cwd"
            home.mkdir()
            cwd.mkdir()
            env = dict(os.environ, TB_HOME=str(home))
            for argv in (["manifest", "validate"], ["-v"]):     # a tool without an App; the App itself
                p = subprocess.run([sys.executable, "-m", "toolboxv2", *argv], cwd=cwd, env=env,
                                   capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=180)
                self.assertEqual(0, p.returncode, p.stdout[-2000:] + p.stderr[-2000:])
            entries = [x.relative_to(home).as_posix() for x in home.rglob("*")]
            self.assertTrue((home / ".info" / "pids").is_dir(), entries)
            # Names, not paths: on Windows every path has a backslash, a name never can.
            self.assertEqual([], [x.name for x in home.rglob("*") if "\\" in x.name])
            self.assertEqual([], list(cwd.iterdir()))


if __name__ == "__main__":
    unittest.main()
