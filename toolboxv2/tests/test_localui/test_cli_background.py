"""Local CLI: F6 leaves an application that has the terminal, it goes on, and F6 leads back (localCLI/specs.md §2)."""
import time
import unittest

import psutil

from toolboxv2.tb_core.localCLI.tests._terminal import DOWN, ENTER, ESC, NO_PTY, CLICase

F6, ALT_6, CTRL_C = "\x1b[17~", "\x1b6", "\x03"
FLOW = '''"""{name}."""
import os, signal, sys, time
NAME = "{name}"


async def run(app, args_sto=None, **kwargs):
    if False:
        input("")                           # makes it a flow for the terminal
{body}
'''
COUNTS = '''    print("PID", os.getpid(), flush=True)
    for i in range(1000):
        print("ZAHL", i, flush=True)
        time.sleep(.2)
'''
STUBBORN = "    signal.signal(signal.SIGHUP, signal.SIG_IGN)\n" + COUNTS      # a closed terminal does not end it
ASKS = '''    print("PID", os.getpid(), flush=True)
    print("Antwort", input("Frage? "), flush=True)
    raise SystemExit(int(input("Code? ")))
'''
SCREEN = '''    import tty
    tty.setraw(0)
    sys.stdout.write("\\x1b[?1049h\\x1b[2J\\x1b[H\\x1b[?2004hVOLLBILD")
    sys.stdout.flush()
    while True:
        k = os.read(0, 100)
        sys.stdout.write("\\r\\nTASTE " + repr(k))
        sys.stdout.flush()
'''
SHORT = '''    print("ANFANG", flush=True)
    time.sleep(3)
    print("ERGEBNIS 42", flush=True)
'''


@NO_PTY
class BackgroundTest(CLICase):

    def begin(self, body, ready, name="dauert", t=None):
        self.home.flow(name, FLOW.format(name=name, body=body))
        t = t or self.open()
        self.search(t, name, name)
        t.press(ENTER)
        if ready:
            t.until(ready, 40)
        return t

    def pid(self, t):
        return int(t.line("PID").split()[1])

    def alive(self, pid):
        return psutil.pid_exists(pid) and psutil.Process(pid).status() != psutil.STATUS_ZOMBIE

    def away(self, t, key=F6, name="dauert"):
        t.press(key)
        t.until(f"● {name} läuft", 10)
        t.until("Enter starten", 5)
        t.settle()

    def test_out_and_in_again_while_it_goes_on(self):
        t = self.begin(COUNTS, "ZAHL 3")
        pid = self.pid(t)
        self.away(t)
        self.assertNotIn("ZAHL", t.text())
        t.press("\x7f" * 10)
        self.search(t, "probe.add", "Probe.add")                # the menu is a whole one
        time.sleep(2)
        before = len(t.raw)
        t.press(ALT_6)
        t.until("ZAHL 1", 5)
        self.assertIn("\x1b[2J", t.raw[before:t.raw.index("ZAHL", before)], "some terminals still show the old lines")
        seen = [int(x.split()[1]) for x in t.text().split("\n") if x.startswith("ZAHL ")]
        self.assertEqual(list(range(seen[0], seen[0] + len(seen))), seen, "nothing printed meanwhile is missing or doubled")
        self.assertGreater(seen[-1], 9)
        self.away(t, ALT_6)
        t.press(F6)
        t.until("ZAHL", 5)
        for _ in range(3):
            t.press(CTRL_C)
        t.until("dauert abgebrochen", 15)
        self.assertFalse(self.alive(pid))
        self.assertNotIn("● dauert", t.text())

    def test_a_question_waits(self):
        t = self.begin(ASKS, "Frage?")
        self.away(t)
        t.press(F6)
        t.until("Frage?", 5)
        t.press("ja" + ENTER)
        t.until("Antwort ja", 5)
        t.press("7" + ENTER)
        t.until("Exit-Code 7", 20)
        t.press(ENTER)
        t.until("Enter starten", 10)

    def test_a_program_with_a_screen_of_its_own(self):
        t = self.begin(SCREEN, "VOLLBILD")
        t.press("a")
        t.until("TASTE b'a'", 5)
        self.away(t)
        self.assertNotIn("VOLLBILD", t.text())
        before = len(t.raw)
        t.press(F6)
        t.until("TASTE b'a'", 5)
        self.assertIn("VOLLBILD", t.text())
        self.assertIn("\x1b[?2004h", t.raw[before:])
        self.assertNotIn("17~", t.text())                       # the key itself never reached it
        t.press("b")
        t.until("TASTE b'b'", 5)
        t.press("\x1b[17;2~")                                   # Shift+F6: the application has an F6 of its own
        t.until("[17~'", 5)

    def test_what_ended_meanwhile_is_shown_once(self):
        t = self.begin(SHORT, "ANFANG")
        self.away(t)
        t.until("dauert ist fertig", 20)
        self.assertNotIn("ERGEBNIS", t.text())
        t.press(F6)
        t.until("ERGEBNIS 42", 5)
        t.press(ENTER)
        t.until("Enter starten", 10)
        self.assertNotIn("dauert ist fertig", t.text())

    def test_a_second_application(self):
        self.home.flow("danach", FLOW.format(name="danach", body=ASKS))
        t = self.begin(COUNTS, "ZAHL 1")
        pid = self.pid(t)
        self.away(t)
        t.press("\x7f" * 10)
        self.search(t, "danach", "danach")
        t.press(ENTER)
        t.until("dauert läuft noch und muss zuerst geschlossen werden", 15)
        t.settle()
        t.press(ESC)                                            # not at all
        t.until("Enter starten", 5)
        self.assertTrue(self.alive(pid))
        t.settle()
        t.press(ENTER)
        t.until("muss zuerst geschlossen", 15)
        t.settle()
        t.press(DOWN + ENTER)                                   # back to the first one
        t.until("ZAHL", 5)
        self.away(t)
        t.press(ENTER)
        t.until("muss zuerst geschlossen", 15)
        t.settle()
        t.press(ENTER)                                          # close it, start the new one
        t.until("Frage?", 40)
        self.assertFalse(self.alive(pid))

    def test_leaving_the_cli_asks_and_closes_the_application(self):
        t = self.begin(STUBBORN, "ZAHL 1")
        pid = self.pid(t)
        self.away(t)
        t.press(CTRL_C)
        t.until("dauert läuft noch. Sicher beenden?", 5)
        t.settle()
        t.press(ENTER)                                          # first choice: back to the application
        t.until("ZAHL", 5)
        self.away(t)
        t.press("\x7f" * 10)
        t.settle()
        t.press(ESC)
        t.until("Sicher beenden?", 5)
        t.settle()
        t.press(DOWN + ENTER)
        self.assertEqual(0, t.exit())
        self.assertFalse(self.alive(pid))

    def test_a_closed_window_ends_it_too(self):
        t = self.begin(COUNTS, "ZAHL 1")
        pid = self.pid(t)
        self.away(t)
        t.kill()
        end = time.monotonic() + 10
        while self.alive(pid) and time.monotonic() < end:
            time.sleep(.1)
        self.assertFalse(self.alive(pid))


if __name__ == "__main__":
    unittest.main()
