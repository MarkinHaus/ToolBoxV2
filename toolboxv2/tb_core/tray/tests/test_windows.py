"""The tray on Windows, operated with the mouse: on Windows itself, or in Wine (specs.md §9; A1, A2, A4, A10, A16).

In Wine: TB_WINE_PYTHON is a python.exe for Windows, TB_WINE_SITE a folder with the Windows wheels of toolboxv2[tray],
WINEPREFIX a prefix. Needs wine and Xvfb. How to make them: README.md.
"""
import json
import os
import shutil
import subprocess
import sys
import time
import unittest
from pathlib import Path

from toolboxv2.tb_core.localUI.tests._helpers import REPO

from ._env import TrayCase

WINDOWS = sys.platform == "win32"
WINE = all(map(os.getenv, ("TB_WINE_PYTHON", "TB_WINE_SITE", "WINEPREFIX"))) and shutil.which("wine") \
    and shutil.which("Xvfb")
HERE = Path(__file__).parent


def in_wine(path):
    return "Z:" + str(path).replace("/", "\\")


@unittest.skipUnless(WINDOWS or WINE, "needs Windows, or Wine with TB_WINE_PYTHON, TB_WINE_SITE and WINEPREFIX")
class WindowsTest(TrayCase):

    def run_it(self):
        result = self.home.root / "seen.json"
        if WINDOWS:
            cmd, env = [sys.executable, HERE / "_win_run.py", result, REPO], self.home.env()
            subprocess.run(cmd, env=env, input="", text=True, timeout=300, check=True)
            return json.loads(result.read_text(encoding="utf-8"))
        # A clean environment: wine 9 aborts with some variables of containers.
        env = {"PATH": "/usr/bin:/bin", "HOME": str(self.home.root), "WINEPREFIX": os.environ["WINEPREFIX"],
               "WINEDEBUG": "-all", "WINEDLLOVERRIDES": "mscoree,mshtml=", "PYTHONUTF8": "1",
               "PYTHONDONTWRITEBYTECODE": "1", "TB_HOME": in_wine(self.home.path), "TB_EMBED_LOCAL": "0",
               "PYTHONPATH": f"{in_wine(os.environ['TB_WINE_SITE'])};{in_wine(REPO)}"}
        r, w = os.pipe()
        x = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1024x768x24"], pass_fds=[w],
                             stderr=subprocess.DEVNULL)
        os.close(w)
        self.addCleanup(x.wait)
        self.addCleanup(x.kill)
        env["DISPLAY"] = ":" + os.read(r, 20).decode().strip()
        os.close(r)
        subprocess.Popen(["wine", "explorer", "/desktop=shell,1024x768"], env=env, stdout=subprocess.DEVNULL,
                         stderr=subprocess.DEVNULL, stdin=subprocess.DEVNULL)
        time.sleep(3)
        out = open(self.home.root / "wine.log", "wb")
        self.addCleanup(out.close)
        # only pipes: Wine gives Python no usable handle for /dev/null or a file
        p = subprocess.Popen(["wine", os.environ["TB_WINE_PYTHON"], in_wine(HERE / "_win_run.py"), in_wine(result),
                              in_wine(REPO)], env=env, stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.STDOUT)
        cat = subprocess.Popen(["cat"], stdin=p.stdout, stdout=out)
        p.stdout.close()
        self.addCleanup(cat.wait)
        self.addCleanup(subprocess.run, ["wineserver", "-k"], env=env)          # first: they hold the pipe
        self.addCleanup(p.stdin.close)
        p.wait(300)
        self.assertTrue(result.exists(), (self.home.root / "wine.log").read_text(errors="replace")[-3000:])
        return json.loads(result.read_text(encoding="utf-8"))

    def test_with_the_mouse(self):
        s = self.run_it()
        if "error" in s:
            self.fail(s["error"])
        with self.subTest("A4: only one"):
            self.assertEqual(([0] * 5, [s["icon"]]), (s["starts"], s["icons"]))
        with self.subTest("A16: main thread"):
            self.assertEqual(*s["threads"])
        if WINDOWS:                                     # Wine: another process cannot read the labels
            with self.subTest("menu"):
                self.assertTrue(s["menu"][0].startswith("ToolBox"), s["menu"])
                self.assertEqual("Beenden", s["menu"][-1])
        with self.subTest("A1: stop"):
            self.assertEqual((True, "stopped"), (s["stopped"], s["state_after_stop"]))
        with self.subTest("A10: start after the login"):
            on, entries, off, left = s["autostart"]
            self.assertEqual((0, 0, {"Musik": "musik.exe"}), (on, off, left))
            self.assertEqual(1, sum("--sm" in v for k, v in entries.items() if k != "Musik"))
        with self.subTest("A2: quit"):
            self.assertEqual([True, True], s["quit"])


if __name__ == "__main__":
    unittest.main()
