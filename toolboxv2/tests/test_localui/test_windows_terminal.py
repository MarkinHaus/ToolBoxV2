"""Windows: what gets the terminal is seen and hears its keys, everything else stays hidden. Runs only there."""
import ctypes
import subprocess
import sys
import unittest

import toolboxv2  # noqa: F401  (hides the windows of all processes)
from toolboxv2.utils.system.terminal import TerminalPopen

ASK = "import ctypes, sys; sys.exit(ctypes.windll.kernel32.GetConsoleProcessList((ctypes.c_uint * 64)(), 64))"


@unittest.skipUnless(sys.platform == "win32", "consoles of Windows")
class WindowsTerminalTest(unittest.TestCase):

    def test_shares_the_console_only_when_asked(self):
        """The child counts the processes on its console: alone on a hidden one, or together with us."""
        if not ctypes.windll.kernel32.GetConsoleProcessList((ctypes.c_uint * 64)(), 64):
            self.skipTest("this process has no console")
        self.assertEqual(1, subprocess.Popen([sys.executable, "-c", ASK]).wait())
        self.assertGreater(TerminalPopen([sys.executable, "-c", ASK]).wait(), 1)


if __name__ == "__main__":
    unittest.main()
