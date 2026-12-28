"""specs.md §12: `tb com ...` ueber den echten Eingang."""
import os
import signal
import subprocess
import sys
import unittest

from ._helpers import REPO_ROOT, ComCase, node


class CliTest(ComCase):

    def ok(self, home, *argv):
        r = self.tb(home, *argv)
        self.assertEqual(r.returncode, 0, r.stderr)
        return r.stdout

    def test_status_names_processes_and_nodes(self):
        a, = self.spawn(self.home(), "meine-app")
        a("com.register('rechne', lambda: 1)")
        out = self.ok(a.home, "status")
        for part in (node(a), "meine-app", "rechne", str(a.p.pid), "tb com invite"):
            self.assertIn(part, out)

    def test_whole_life_of_a_pairing(self):
        """Handpruefung: einladen, beitreten, Nodes zeigen, Rechte setzen, sperren."""
        a = self.spawn(self.home("ha"), "a")[0]
        b = self.spawn(self.home("hb"), "b")[0]
        text = self.ok(a.home, "invite", "--no-wait", "--run", "f", "g.*").strip()
        self.assertTrue(text.startswith("tbc1-") and "\n" not in text, text)
        self.assertIn("paired", self.ok(b.home, "join", text, "--channel", "chat"))
        self.linked(a, b)
        name, = self.nodes_of(a.home)
        out = self.ok(a.home, "nodes")
        for part in (name, "lan", node(b), "f g.*"):
            self.assertIn(part, out)
        self.ok(a.home, "allow", name, "--run", "h")
        self.assertEqual(self.nodes_of(a.home)[name]["run"], ["h"])
        self.ok(a.home, "block", name)
        self.assertIn("blocked", self.ok(a.home, "nodes"))
        self.until(lambda: not [n for n in a("com.status()['nodes']") if n["way"]], 3)

    def test_invite_waits_until_paired_without_running_app(self):
        """Ohne laufende ToolBox: der Befehl selbst wartet auf den anderen Node."""
        ha, b = self.home("ha"), self.spawn(self.home("hb"), "b")[0]
        p = subprocess.Popen([sys.executable, "-m", "toolboxv2", "com", "invite"], text=True, cwd=str(self.tmp),
                             env={**self.env, "TB_HOME": str(ha), "PYTHONPATH": str(REPO_ROOT)},
                             stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
        self.addCleanup(p.kill)
        b(f"com.join({p.stdout.readline().strip()!r})")
        out, err = p.communicate(timeout=20)
        self.assertEqual(p.returncode, 0, err)
        self.assertIn("paired with", out)

    def test_relay_allow_takes_every_key(self):
        """Jeder 64. Schluessel beginnt mit einem Minus; das ist keine Option."""
        h = self.home()
        for key in ("A" * 43, "-" + "B" * 42):
            self.assertIn(key, self.ok(h, "relay", "allow", key))

    def test_wrong_use(self):
        h = self.home()
        for argv in ((), ("quatsch",), ("join",), ("relay", "allow")):
            r = self.tb(h, *argv)
            self.assertEqual(r.returncode, 2, (argv, r.stderr))
            self.assertIn("tb com", r.stderr)

    def test_errors_are_one_line_and_exit_1(self):
        h = self.home()
        for argv, part in ((("join", "tbc1-kaputt"), "invitation"), (("block", "niemand"), "tb com nodes")):
            r = self.tb(h, *argv)
            self.assertEqual(r.returncode, 1, r.stderr)
            self.assertIn(part, r.stderr)
            self.assertNotIn("Traceback", r.stderr)

    @unittest.skipIf(os.name == "nt", "Strg+C nur unter Unix so ausloesbar")
    def test_hub_and_relay_end_with_ctrl_c(self):
        h = self.home()
        for argv in (("hub",), ("relay", "--port", "0")):
            p = subprocess.Popen([sys.executable, "-m", "toolboxv2", "com", *argv], text=True, cwd=str(self.tmp),
                                 env={**self.env, "TB_HOME": str(h), "PYTHONPATH": str(REPO_ROOT)},
                                 stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            self.addCleanup(p.kill)
            self.assertIn("runs", p.stdout.readline())
            if argv == ("hub",):
                a, = self.spawn(h, "a")
                self.assertEqual(a("com.status()['pid']"), p.pid)
            p.send_signal(signal.SIGINT)
            _, err = p.communicate(timeout=10)
            self.assertEqual(p.returncode, 130, err)
            self.assertNotIn("Traceback", err)


if __name__ == "__main__":
    unittest.main()
