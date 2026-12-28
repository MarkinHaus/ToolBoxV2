"""Terminal-Seite „Nodes“ (`tb com` ohne Befehl, tb_com specs §12), bedient wie von Hand."""
import os
import re
import sys
import unittest

from toolboxv2.tb_com.tests._helpers import REPO_ROOT, ComCase, node

from . import test_menu as T


@unittest.skipIf(sys.platform == "win32", "Pseudo-Terminal; Windows von Hand")
class NodesTest(ComCase):
    keys, quit, until_seen, kill = (T.TerminalTest.keys, T.TerminalTest.quit, T.TerminalTest.until,
                                    T.TerminalTest.kill)

    def start(self, home):
        import fcntl
        import pty
        import struct
        import termios
        self.pid, self.fd = pty.fork()
        if self.pid == 0:
            os.chdir(self.tmp)
            os.execve(sys.executable, [sys.executable, "-m", "toolboxv2", "com"],
                      {**self.env, "TB_HOME": str(home), "PYTHONPATH": str(REPO_ROOT), "TERM": "xterm-256color"})
        fcntl.ioctl(self.fd, termios.TIOCSWINSZ, struct.pack("HHHH", 40, 200, 0, 0))
        self.code = None
        self.addCleanup(self.kill)
        self.until_seen("einladen")

    def enter(self, *lines):
        """Je Zeile auf die Frage warten, dann antworten."""
        for ask, text in lines:
            self.until_seen(ask)
            self.keys(text + T.ENTER)

    def test_invite_rights_and_block(self):
        ha = self.home("ha")
        b, = self.spawn(self.home("hb"), "b")
        self.start(ha)
        self.keys("+")
        self.enter(("Funktionen", "render"), ("Kanäle", "news chat.*"), ("Ströme", ""))
        text = re.search(r"tbc1-[\w-]+", self.until_seen("Enter zurück"))[0]
        b(f"com.join({text!r})")
        name, = self.nodes_of(ha)
        self.assertEqual(self.nodes_of(ha)[name],
                         {"key": node(b), "blocked": False, "run": ["render"], "channel": ["news", "chat.*"],
                          "stream": []})
        self.keys(T.ENTER)
        self.until_seen(name)
        self.keys(T.ENTER)
        self.enter(("Funktionen", " bild.*"), ("Kanäle", ""), ("Ströme", ""))       # Vorgabe steht schon da
        self.until_seen("render bild.*")
        self.assertEqual(self.nodes_of(ha)[name]["run"], ["render", "bild.*"])
        self.keys(T.TAB)
        self.enter(("sperren?", "j"))
        self.until_seen("gesperrt")
        self.assertTrue(self.nodes_of(ha)[name]["blocked"])
        self.keys(T.ESC)
        self.assertEqual(self.quit(), 0)

    def test_join_and_wrong_text(self):
        a, = self.spawn(self.home("ha"), "a")
        hb = self.home("hb")
        self.start(hb)
        self.keys("\x1bOR")                         # F3
        self.enter(("Einladung", "tbc1-quatsch"), ("Fehler:", ""))
        self.until_seen("beitreten")
        self.keys("\x1bOR")
        self.enter(("Einladung", a("com.invite()")), ("Gekoppelt mit", ""))
        self.until_seen("Netzwerk")
        self.assertEqual([n["key"] for n in self.nodes_of(hb).values()], [node(a)])
        self.keys(T.ESC)
        self.assertEqual(self.quit(), 0)


if __name__ == "__main__":
    unittest.main()
