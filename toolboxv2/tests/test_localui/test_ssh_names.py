"""F5 and `tb @name`: servers that ssh already knows are found and offered (localCLI/specs.md §4)."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toolboxv2.tb_core.localCLI import devices, ssh_names
from toolboxv2.tb_core.localCLI.tests._terminal import ENTER, F5, CLICase, SSHServer, marked

CONFIG = """# servers
Include conf.d/*.conf
Host c0
    HostName 10.0.0.5
    User deploy
    Port 2222
    IdentityFile ~/.ssh/geheim
host = Web.Shop "db two" !alt *.intern
  hostname=shop.example.org
Host github.com
  User git
Match host x
  User nobody
Host *
  User root
"""
KNOWN = """|1|abc=|def= ssh-ed25519 AAAA
[10.0.0.9]:2200 ssh-ed25519 AAAA
nas.local,192.168.0.3 ssh-ed25519 AAAA
nas.local ssh-rsa AAAA
10.0.0.5 ssh-ed25519 AAAA
github.com ssh-ed25519 AAAA
@revoked bad.example ssh-ed25519 AAAA
*.wild.example ssh-ed25519 AAAA
-oProxyCommand=x ssh-ed25519 AAAA
"""


class NamesTest(unittest.TestCase):

    def setUp(self):
        root = Path(tempfile.mkdtemp(prefix="ssh_names_"))
        self.addCleanup(shutil.rmtree, root, True)
        (root / "tb-manifest.yaml").write_text("app:\n  profile: server\n")
        self.ssh = root / ".ssh"
        (self.ssh / "conf.d").mkdir(parents=True)
        patch = mock.patch.dict(os.environ, {"TB_HOME": str(root), "HOME": str(root), "USERPROFILE": str(root)})
        patch.start()
        self.addCleanup(patch.stop)

    def names(self):
        return {d["name"]: d["target"] for d in ssh_names.found(devices.all()) if str(self.ssh) in d["file"]}

    def test_names_of_the_config_and_of_known_hosts(self):
        (self.ssh / "config").write_text(CONFIG)
        (self.ssh / "conf.d" / "a.conf").write_text("Include config\nHost more\n")      # a circle ends
        (self.ssh / "known_hosts").write_text(KNOWN)
        self.assertEqual({"more": "more", "c0": "c0", "web-shop": "Web.Shop", "10-0-0-9": "10.0.0.9",
                          "nas-local": "nas.local"}, self.names())
        found = {d["name"]: d for d in ssh_names.found([])}
        self.assertEqual("deploy@10.0.0.5", found["c0"]["shown"])
        self.assertEqual((22, 2200), (found["c0"]["port"], found["10-0-0-9"]["port"]))
        self.assertNotIn("geheim", str(found))

    def test_what_is_saved_is_not_offered_again(self):
        (self.ssh / "config").write_text(CONFIG)
        devices.save("mine", "c0")
        devices.save("shop", "tb@shop.example.org")
        self.assertEqual({}, self.names())
        devices.remove("mine")
        devices.save("c0", "tb@elsewhere")                  # the name is taken, the server is not
        self.assertEqual({"c0-2": "c0"}, self.names())

    def test_without_files_and_with_a_broken_one(self):
        self.assertEqual({}, self.names())
        (self.ssh / "config").write_bytes(b'Host "open\nHost\n\xff\xfe\nHost good\n')
        self.assertEqual({"good": "good"}, self.names())

    def test_the_port_of_the_ssh_config_counts(self):
        """`-p 22` would win over `Port 2222` of the config."""
        d = {"name": "c0", "target": "c0", "port": 22, "tb": "tb"}
        self.assertNotIn("-p", devices.command(d, [], tty=False))
        self.assertIn("-p", devices.command({**d, "port": 2222}, [], tty=False))


class RealSSHTest(CLICase):

    def setUp(self):
        super().setUp()
        self.sshd = SSHServer(self)
        self.home.extra["PATH"] = self.sshd.path
        user, host = self.sshd.target.split("@")
        folder = Path(self.home.env()["HOME"]) / ".ssh"
        folder.mkdir(parents=True, exist_ok=True)
        config = f"Host c0\n  HostName {host}\n  User {user}\n  Port {self.sshd.port}\n"
        (folder / "config").write_text(config)
        client = self.sshd.root / "client"                  # what the real ssh of this test reads
        client.write_text(config + client.read_text())
        self.program = self.sshd.program("tb", '#!/bin/sh\necho "DORT $*"\n')

    def test_offered_taken_over_and_reached(self):
        t = self.open()
        t.press(F5)
        t.until("c0", 15)
        t.until("Enter übernimmt", 5)
        self.assertIn("@127.0.0.1", t.line("c0"))
        t.settle()
        t.press(ENTER)
        t.until("c0 gespeichert", 10)
        t.until("nicht gefunden", 20)                       # connected with the key of the config; no `tb` in the PATH there
        t.until(marked("c0"), 5)
        self.assertEqual([{"name": "c0", "target": "c0", "port": 22, "tb": "tb"}],
                         self.home.python("from toolboxv2.tb_core.localCLI import devices\nout(devices.all())"))
        self.assertNotIn("übernimmt", t.text())

    def test_change_before_saving_and_no_deleting(self):
        t = self.open()
        t.press(F5)
        t.until("Enter übernimmt", 15)
        t.settle()
        t.press("d")
        t.until("Vorschlag", 5)
        t.press("e")
        t.until("Tab alle Felder", 5)
        t.press("\t")
        t.until("Pfad zu tb", 5)
        t.settle()
        t.press("\t\t" + "\x7f\x7f" + self.program + ENTER)
        t.until("c0 gespeichert", 10)
        p = self.home.tb("@c0", "status")
        self.assertEqual((0, "DORT status\n"), (p.returncode, p.stdout), p.stderr)

    def test_the_name_works_without_saving(self):
        p = self.home.tb("@c0", "status")
        self.assertIn("nicht gefunden", p.stderr)           # reached; the answer is the one of its shell
        self.assertEqual(127, p.returncode)
        self.assertRegex(self.home.tb("@").stdout, r"(?m)^c0 .*127\.0\.0\.1")


if __name__ == "__main__":
    unittest.main()
