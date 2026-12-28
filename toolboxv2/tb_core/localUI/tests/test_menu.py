"""Terminal-Menue `tb` (specs E19, §2b), bedient wie von Hand ueber ein Pseudo-Terminal."""
import os
import re
import select
import signal
import sys
import time
import unittest

from toolboxv2.tb_core.localCLI import menu as M

from ._helpers import UI, Home

ANSI = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]|\x1b[()][A-Z0-9]|\x1b[=>78]|\x1b\][^\x07]*\x07")
ESC, ENTER, DOWN, TAB = "\x1b", "\r", "\x1b[B", "\t"


def entry(kind, name, desc="", title=None):
    return {"kind": kind, "name": name, "title": title or name, "desc": desc, "callable": True}


class SearchTest(unittest.TestCase):

    CAT = [entry("function", "CloudM.Version", "Zeigt die Version"), entry("flow", "nachrichten", "Sucht Neues"),
           entry("function", "nachrichten.suchen", "Suche"), entry("mod", "DB", "Datenbank")]

    def names(self, text, collection=()):
        return [e["name"] for e in M.search(self.CAT, list(collection), text)]

    def test_collection_first_when_nothing_typed(self):
        coll = [{"kind": "mod", "name": "DB"}]
        self.assertEqual(["DB"], self.names("", coll))

    def test_collected_hits_come_first(self):
        self.assertEqual(["nachrichten", "nachrichten.suchen"], self.names("nachr"))
        coll = [{"kind": "function", "name": "nachrichten.suchen"}]
        self.assertEqual(["nachrichten.suchen", "nachrichten"], self.names("nachr", coll))

    def test_case_words_and_description(self):
        self.assertEqual(["CloudM.Version"], self.names("cloud VERS"))
        self.assertEqual(["DB"], self.names("datenbank"))
        self.assertEqual([], self.names("gibtsnicht"))

    def test_search_is_fast(self):
        """§8: unter 50 ms je Taste, auch mit 5000 Eintraegen."""
        cat = [entry("function", f"Mod{i}.fn{i}", "Beschreibung " * 5) for i in range(5000)]
        t = time.perf_counter()
        M.search(cat, [], "fn49")
        self.assertLess(time.perf_counter() - t, 0.05)


@unittest.skipIf(sys.platform == "win32", "Pseudo-Terminal; Windows von Hand (OODA 5)")
class TerminalTest(unittest.TestCase):

    def setUp(self):
        self.home = Home()
        self.addCleanup(self.home.close)

    def start(self):
        import fcntl
        import pty
        import struct
        import termios
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.chdir(self.home.root)
            os.execve(sys.executable, self.home.cmd(), self.home.env())
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 110, 0, 0))
        self.code = None
        self.addCleanup(self.kill)

    def kill(self):
        if self.code is None:
            os.kill(self.pid, signal.SIGKILL)
            os.waitpid(self.pid, 0)
        os.close(self.fd)

    def until(self, text, timeout=45):
        """Liest, bis der Text zu sehen ist (oder bei None bis das Programm endet)."""
        raw, end = b"", time.monotonic() + timeout
        while time.monotonic() < end:
            if select.select([self.fd], [], [], 0.2)[0]:
                try:
                    raw += os.read(self.fd, 65536)
                except OSError:
                    break
            # prompt_toolkit fragt die Cursor-Position ab; ein echtes Terminal antwortet
            if b"\x1b[6n" in raw:
                raw = raw.replace(b"\x1b[6n", b"")
                os.write(self.fd, b"\x1b[1;1R")
            seen = ANSI.sub("", raw.decode("utf-8", "replace"))
            if text and text in seen:
                return seen
        seen = ANSI.sub("", raw.decode("utf-8", "replace"))
        if text:
            self.fail(f"{text!r} nicht gesehen:\n{seen[-2500:]}")
        return seen

    def keys(self, text):
        os.write(self.fd, text.encode())

    def quit(self):
        end = time.monotonic() + 20         # seconds, not reads: a closed terminal answers every read at once
        while time.monotonic() < end:
            pid, status = os.waitpid(self.pid, os.WNOHANG)
            if pid:
                self.code = os.waitstatus_to_exitcode(status)
                return self.code
            if select.select([self.fd], [], [], 0.1)[0]:
                try:
                    os.read(self.fd, 65536)
                except OSError:
                    time.sleep(0.1)
        self.fail("Menue endet nicht")

    def test_search_fill_run_and_leave(self):
        """Tippen, Enter, Pflichtwert eingeben, Ergebnis sehen, Esc. Der Lauf ist ein Auftrag, das Menue bleibt offen."""
        self.start()
        self.until("Enter starten")
        self.keys("probe add")
        self.until("Probe.add")
        self.keys(ENTER)
        time.sleep(1)
        self.keys("40" + ENTER)
        self.until("42")
        time.sleep(1)
        self.keys(ESC)  # leert eine Suche, falls noch eine da ist
        time.sleep(1)
        if os.waitpid(self.pid, os.WNOHANG) == (0, 0):
            self.keys(ESC)
            self.assertEqual(0, self.quit())
        else:
            self.code = 0

    def test_collection_is_shared_with_the_browser(self):
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        ui.post("state", collection=[{"kind": "flow", "name": "hello_home"}])
        ui.stop()
        self.start()
        self.until("hello_home")
        self.keys(ESC)
        self.assertEqual(0, self.quit())

    def test_without_terminal_status(self):
        p = self.home.tb()
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        self.assertIn("Dienste", p.stdout)
        self.assertLess(len(p.stdout.splitlines()), 40)

    def test_old_name_still_works(self):
        p = self.home.tb("local-cli")
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        self.assertIn("Dienste", p.stdout)


if __name__ == "__main__":
    unittest.main()
