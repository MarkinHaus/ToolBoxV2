"""Local CLI: a flow with the whole terminal never holds the person captive. Real flows in a real terminal."""
import fcntl
import struct
import sys
import termios
import time
import unittest

import psutil

from toolboxv2.tb_core.localCLI.tests._terminal import ENTER, NO_PTY, CLICase, marked

CTRL_C = "\x03"
FLOW = '''"""Haengt."""
import os, signal, subprocess, sys, time
NAME = "haenger"


async def run(app, args_sto=None, **kwargs):
    input_wanted = False                    # `input(` makes it a flow for the terminal
    if input_wanted:
        input("")
{body}
'''
STUCK = '''    for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        signal.signal(s, signal.SIG_IGN)
    away = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"], start_new_session=True)
    print("DIENST", away.pid, flush=True)
    print("HAENGT", flush=True)
    import tty
    tty.setraw(0)                           # like every program with a screen of its own: Ctrl+C is only a key
    while True:
        time.sleep(1)
'''
TALKS = '''    got = []
    signal.signal(signal.SIGINT, lambda *_: got.append(1))
    print("BEREIT", os.get_terminal_size().columns, flush=True)
    while not got:
        time.sleep(0.05)
    print("STRG-C BEKOMMEN", os.get_terminal_size().columns, flush=True)
    print("Antwort", input("Frage? "), flush=True)
    raise SystemExit(7)
'''


@NO_PTY
class ForegroundTest(CLICase):

    def begin(self, body, ready):
        self.home.flow("haenger", FLOW.format(body=body))
        t = self.open()
        self.search(t, "haenger", "haenger")
        t.press(ENTER)
        t.until("3× Strg+C beendet", 10)                # at once, before the flow shows anything
        t.until(ready, 40)
        return t

    def test_three_times_ctrl_c_ends_a_flow_that_hangs(self):
        t = self.begin(STUCK, "HAENGT")
        service = int(t.line("DIENST").split()[1])
        for _ in range(150):
            t.press("x" * 1000)                         # nobody reads: must not block the way back
            t.pump(.002)
        t.settle(.5)
        for _ in range(6):                              # more than needed: the menu itself stays open
            t.press(CTRL_C)
            time.sleep(.1)
        t.until("haenger abgebrochen", 15)
        t.until("Enter starten", 5)
        self.assertFalse(t.ended())
        self.assertEqual([], [c for c in psutil.Process(t.pid).children() if c.status() != psutil.STATUS_ZOMBIE])
        self.assertNotEqual(psutil.STATUS_ZOMBIE, psutil.Process(service).status())     # what it started as a service goes on
        t.press("\x7f" * 10)
        self.search(t, "probe.add", "Probe.add")

    def test_once_belongs_to_the_flow(self):
        t = self.begin(TALKS, "BEREIT 110")
        fcntl.ioctl(t.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 30, 100, 0, 0))
        time.sleep(.5)
        t.press(CTRL_C)
        t.until("STRG-C BEKOMMEN 100", 10)              # the new size arrives as well
        t.press("ja" + ENTER)
        t.until("Antwort ja", 10)
        t.until("Exit-Code 7", 30)
        t.press(ENTER)
        t.until("Enter starten", 10)

    def test_slow_presses_do_not_add_up(self):
        t = self.begin(STUCK, "HAENGT")
        for _ in range(4):
            t.press(CTRL_C)
            time.sleep(1.2)
        t.settle(.5)
        self.assertNotIn("abgebrochen", t.text())
        self.assertIn("HAENGT", t.text())


if __name__ == "__main__":
    unittest.main()
