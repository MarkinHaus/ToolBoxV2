"""`tb @device` against a real sshd (specs.md §4; A8). Needs OpenSSH (client and server)."""
import json
import os
import shutil
import sys
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import Home

from ._terminal import DOWN, ENTER, ESC, F5, CLICase, SSHServer, Terminal

RECORD = '''#!/bin/sh
exec "{python}" -c 'import json,sys; print("ARGV" + json.dumps(sys.argv[1:])); print("err", file=sys.stderr); sys.exit(7)' "$@"
'''


@unittest.skipIf(sys.platform == "win32", "sshd of its own")
class SSHTest(CLICase):

    def setUp(self):
        super().setUp()
        if not shutil.which("ssh") or not (shutil.which("sshd") or os.path.exists("/usr/sbin/sshd")):
            self.fail("OpenSSH client and server are needed: apt-get install openssh-client openssh-server")
        self.sshd = SSHServer(self)
        self.home.extra["PATH"] = self.sshd.path

    def device(self, name="web1", tb="tb", port=None, target=None):
        self.home.python(f"from toolboxv2.tb_core.localCLI import devices\n"
                         f"devices.save({name!r}, {target or self.sshd.target!r}, port={port or self.sshd.port}, tb={tb!r})\n"
                         f"out(1)")

    def other(self):
        """A second ToolBox, reached through ssh."""
        home = Home(samples=False)
        self.addCleanup(home.close)
        (home.path / "tb-manifest.yaml").write_text("app:\n  profile: developer\n")
        self.device(tb=self.sshd.toolbox(home))
        return home

    def test_arguments_output_and_exit_code_arrive_unchanged(self):
        self.device(tb=self.sshd.program("tb rec", RECORD.replace("{python}", sys.executable)))
        words = ["a b", "x;touch /tmp/tb_nein", "$(id)", "`id`", "it's", 'say "hi"', "*", "", "ä€", "\\n", "--json", "-n"]
        p = self.home.tb("@web1", "logs", *words)
        self.assertEqual(7, p.returncode, p.stderr)
        self.assertEqual("ARGV" + json.dumps(["logs", *words]) + "\n", p.stdout)
        self.assertIn("err", p.stderr)
        self.assertFalse(os.path.exists("/tmp/tb_nein"))

    def test_status_of_the_other_one(self):
        self.other()
        p = self.home.tb("@web1", "status", "--json")
        self.assertEqual(0, p.returncode, p.stderr)
        self.assertEqual("developer", json.loads(p.stdout)["profile"])

    def test_the_cli_of_the_other_one_and_back(self):
        """Its own start screen, marked as remote; its end is the end of the call."""
        self.other()
        t = self.open("@web1")
        self.assertIn("Developer", t.text())
        self.assertIn("SSH", t.text())
        t.press(ESC)
        self.assertEqual(0, t.exit())

    def test_from_the_list_into_the_device_and_back(self):
        self.other()
        t = self.open()
        self.assertIn("Server", t.text())
        t.press(F5)
        t.until("web1")
        t.until("Developer", 40)                       # the state came by itself
        t.press(ENTER)
        t.until("SSH", 40)
        t.settle()
        t.press(ESC)
        t.until("web1", 20)
        self.assertNotIn("SSH", t.screen.text().split("\n")[0])

    def test_a_job_there_survives_the_lost_connection(self):
        home = self.other()
        mark = home.root / "mark"
        home.mod("Slow", 'import time\nfrom toolboxv2 import get_app\nName = "Slow"\nexport = get_app("Slow.E").tb\n\n\n'
                         '@export(mod_name=Name, version="1")\ndef warte() -> str:\n    """Wartet."""\n    time.sleep(6)\n'
                         f'    open({str(mark)!r}, "w").write("x")\n    return "da"\n')
        t = self.open("@web1")
        self.search(t, "slow.warte", "Slow.warte")
        t.press(ENTER)
        t.until("läuft")
        t.kill()
        t2 = self.open("@web1")
        t2.until("fertig", 40)
        self.assertTrue(mark.exists())

    def test_errors_in_plain_words(self):
        self.device(tb="/gibts/nicht/tb")
        self.assertIn("nicht gefunden", self.failure("@web1", "status"))
        self.device("tot", port=1)
        self.assertIn("nicht erreichbar", self.failure("@tot", "status"))
        self.device("alt", tb=self.sshd.program("alt", "#!/bin/sh\necho 'unknown command'\nexit 1\n"))
        self.sshd.client("stranger")
        self.assertIn("Schlüssel", self.failure("@web1", "status"))
        self.assertIn("gibt es nicht", self.failure("@gibtsnicht", "status"))

    def failure(self, *argv):
        p = self.home.tb(*argv)
        self.assertNotEqual(0, p.returncode)
        self.assertNotIn("Traceback", p.stderr)
        return p.stderr

    def test_a_changed_host_key_is_refused(self):
        (self.sshd.root / "known").write_text(
            f"[127.0.0.1]:{self.sshd.port} {(self.sshd.root / 'stranger.pub').read_text()}")
        self.device(tb=self.sshd.program("rec", RECORD.replace("{python}", sys.executable)))
        p = self.home.tb("@web1", "status")
        self.assertNotIn("ARGV", p.stdout)
        self.assertNotEqual(0, p.returncode)

    def test_without_ssh(self):
        self.device()
        p = self.home.tb("@web1", "status", PATH=str(self.sshd.root))
        self.assertNotEqual(0, p.returncode)
        self.assertIn("ssh", p.stderr)
        self.assertNotIn("Traceback", p.stderr)

    def test_the_list_says_what_is_wrong_and_stays_usable(self):
        self.device("alt", tb=self.sshd.program("alt", "#!/bin/sh\necho 'unknown command'\nexit 1\n"))
        self.device("tot", port=1)
        self.device("weg", tb="/gibts/nicht/tb")
        t = self.open()
        t.press(F5)
        t.until("tot")
        t.press(DOWN)                                   # moves although the answers are still missing
        t.until(lambda s: any("❯" in row and "tot" in row for row in s.split("\n")), 3)
        t.until("nicht erreichbar", 15)
        t.until("nicht gefunden", 15)
        t.until("zu alt", 15)

    def test_plain_output_in_scripts_terminal_in_a_terminal(self):
        tty = self.sshd.program("tty", "#!/bin/sh\nif [ -t 1 ]; then echo TERMINAL; else echo ROHR; fi\n")
        self.device(tb=tty)
        self.assertEqual("ROHR\n", self.home.tb("@web1", "status").stdout)
        t = Terminal(self, self.home.cmd("@web1", "status"), self.home.env(), self.home.root)
        t.until("TERMINAL")
        self.assertEqual(0, t.exit())


if __name__ == "__main__":
    unittest.main()
