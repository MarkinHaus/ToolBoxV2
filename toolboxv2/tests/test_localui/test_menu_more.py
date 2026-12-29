"""Terminal-Menue, Ergaenzung: `+` sammelt, Mod zeigt seine Funktionen, Esc leert erst die Suche."""
import os
import select
import sys
import time
import unittest

from toolboxv2.tb_core.localUI.tests import test_menu as base
from toolboxv2.tb_core.localUI.tests._helpers import UI


@unittest.skipIf(sys.platform == "win32", "pty")
class MenuMoreTest(unittest.TestCase):
    setUp, start, kill, until, keys = (getattr(base.TerminalTest, n) for n in ("setUp", "start", "kill", "until", "keys"))

    def quit(self):
        """Exit-Code. Zaehlt Zeit statt Runden: ist das Terminal zu, kehrt jedes Lesen sofort zurueck."""
        end = time.monotonic() + 15
        while time.monotonic() < end:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.code = os.waitstatus_to_exitcode(status)
                return self.code
            if select.select([self.fd], [], [], 0.05)[0]:
                try:
                    os.read(self.fd, 65536)
                except OSError:
                    time.sleep(0.05)
        self.fail("Menue endet nicht")

    def test_plus_collects_for_the_browser_too(self):
        self.start()
        self.until("Enter starten")
        self.keys("probe.add")
        self.until("Probe.add")
        self.keys("+")
        self.until("★ Probe.add")
        time.sleep(1)  # jeder Bildschirm zeichnet sich beim Verlassen noch einmal, Text allein sagt nicht "bereit"
        self.keys(base.ESC)
        time.sleep(1)
        self.keys(base.ESC)
        self.assertEqual(0, self.quit())
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        self.assertEqual([{"kind": "function", "name": "Probe.add"}], ui.get("state")["collection"])

    def test_services_and_back(self):
        self.start()
        self.until("Enter starten")
        self.keys("\x1bOQ")
        self.until("eigener Dienst")
        self.keys(base.ESC)
        self.until("+ anheften")
        time.sleep(1)
        self.keys(base.ESC)
        self.assertEqual(0, self.quit())
