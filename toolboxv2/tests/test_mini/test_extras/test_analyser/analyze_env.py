"""Shared by the tests of tb analyze: temporary folders and stand-in programs in PATH (the process boundary)."""
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from toolboxv2.utils.extras.code_analyzer import tb_analyze_static as static

MODULE = "toolboxv2.utils.extras.code_analyzer.tb_analyze"
ROOT = Path(static.__file__).parents[4]
BAD = "import os\n\n\ndef run(cmd):\n    eval(cmd)\n    return missing\n"     # ruff F821, bandit B307


def program(folder: Path, name: str, code: str) -> None:
    """A real program `name` that runs the given Python code."""
    folder.mkdir(parents=True, exist_ok=True)
    script = folder / f"{name}_impl.py"
    script.write_text(code, encoding="utf-8")
    if os.name == "nt":
        (folder / f"{name}.bat").write_text(f'@"{REAL_PYTHON}" "{script}" %*\n', encoding="utf-8")
    else:
        (folder / name).write_text(f'#!/bin/sh\nexec "{REAL_PYTHON}" "{script}" "$@"\n', encoding="utf-8")
        (folder / name).chmod(0o755)


REAL_PYTHON = sys.executable
BROKEN = "import sys\nprint('boom', file=sys.stderr)\nsys.exit(2)\n"


class AnalyzeCase(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory(prefix="tb_an_", ignore_cleanup_errors=True)
        self.addCleanup(tmp.cleanup)
        self.dir = Path(tmp.name).resolve()

    def write(self, files: dict, root="") -> Path:
        base = self.dir / root
        for name, text in files.items():
            p = base / name
            p.parent.mkdir(parents=True, exist_ok=True)
            p.write_bytes(text if isinstance(text, bytes) else text.encode())
        base.mkdir(parents=True, exist_ok=True)
        return base

    def env(self, **values):
        p = patch.dict(os.environ, values)
        p.start()
        self.addCleanup(p.stop)

    def broken(self, *names):
        """These tools end with exit 2, as on a broken installation."""
        for n in names:
            program(self.dir / "fake", n, BROKEN)
        self.env(PATH=f"{self.dir / 'fake'}{os.pathsep}{os.environ['PATH']}")

    def no_tools(self, python_code: str):
        """Neither PATH nor the folder of Python has a tool. "Python" itself runs the given code (it plays pip)."""
        program(self.dir / "empty", "python", python_code)
        self.env(PATH=str(self.dir / "empty"))
        exe = self.dir / "empty" / ("python.bat" if os.name == "nt" else "python")
        for p in (patch.object(sys, "executable", str(exe)), patch.dict(getattr(static, "_install_failed", {}), clear=True)):
            p.start()
            self.addCleanup(p.stop)
