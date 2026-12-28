"""Devices: what may be stored and how `ssh` is called (specs.md §4; A9). The real way is in test_ssh.py."""
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toolboxv2.tb_core.localCLI import devices


class DevicesTest(unittest.TestCase):

    def setUp(self):
        root = Path(tempfile.mkdtemp(prefix="devices_"))
        self.addCleanup(shutil.rmtree, root, True)
        (root / "tb-manifest.yaml").write_text("app:\n  profile: server\n")
        patch = mock.patch.dict(os.environ, {"TB_HOME": str(root)})
        patch.start()
        self.addCleanup(patch.stop)

    def test_save_change_remove(self):
        devices.save("web1", "tb@10.0.0.4")
        devices.save("web2", "tb@example.org", port=2222, tb="/opt/tb/bin/tb")
        rows = {d["name"]: d for d in devices.all()}
        self.assertEqual({"name": "web1", "target": "tb@10.0.0.4", "port": 22, "tb": "tb"}, rows["web1"])
        self.assertEqual((2222, "/opt/tb/bin/tb"), (rows["web2"]["port"], rows["web2"]["tb"]))
        devices.save("shop", "tb@10.0.0.4", old="web1")
        self.assertEqual(["shop", "web2"], sorted(d["name"] for d in devices.all()))
        devices.remove("shop")
        self.assertEqual(["web2"], [d["name"] for d in devices.all()])

    def test_a_name_exists_once(self):
        devices.save("web1", "tb@a")
        with self.assertRaises(ValueError):
            devices.save("web1", "tb@b")
        devices.save("web2", "tb@b")
        with self.assertRaises(ValueError):
            devices.save("web1", "tb@b", old="web2")
        devices.save("web1", "tb@c", old="web1")
        self.assertEqual({"web1": "tb@c", "web2": "tb@b"}, {d["name"]: d["target"] for d in devices.all()})

    def test_refused(self):
        good = {"name": "web1", "target": "tb@host", "port": 22, "tb": "tb"}
        for bad in ({"name": "-x"}, {"name": ""}, {"name": "Web"}, {"name": "a b"}, {"name": "a/b"}, {"name": "a\n"},
                    {"target": "-oProxyCommand=touch /tmp/x"}, {"target": "tb@-oProxyCommand=x"}, {"target": ""},
                    {"target": "tb@host name"}, {"target": "tb@host\nx"}, {"target": "tb@ho\0st"}, {"target": "@host"},
                    {"port": 0}, {"port": 70000}, {"port": "22x"}, {"port": "-1"},
                    {"tb": ""}, {"tb": "-c"}, {"tb": "tb\nrm"}):
            with self.subTest(bad), self.assertRaises(ValueError) as e:
                devices.save(**{**good, **bad})
            self.assertTrue(str(e.exception))
        self.assertEqual([], devices.all())

    def test_the_call(self):
        d = {"name": "web1", "target": "tb@host", "port": 2222, "tb": "/opt/my tb/tb"}
        argv = devices.command(d, ["logs", "tail", "a b; $(id) 'x'"], tty=False)
        self.assertIsInstance(argv, list)
        self.assertEqual("ssh", os.path.basename(argv[0]).removesuffix(".exe"))
        self.assertIn("2222", argv)
        self.assertLess(argv.index("--"), argv.index("tb@host"))
        self.assertNotIn("StrictHostKeyChecking=no", " ".join(argv).replace(" ", ""))
        self.assertNotIn("-t", argv)
        self.assertIn("-t", devices.command(d, [], tty=True))
        import shlex
        self.assertEqual(["/opt/my tb/tb", "logs", "tail", "a b; $(id) 'x'"], shlex.split(argv[-1])[-4:])

    def test_the_question_for_the_state_never_asks(self):
        argv = devices.command({"name": "a", "target": "tb@host", "port": 22, "tb": "tb"}, ["status", "--json"],
                               tty=False, ask=False)
        text = " ".join(argv)
        self.assertIn("BatchMode=yes", text)
        self.assertIn("ConnectTimeout", text)


if __name__ == "__main__":
    unittest.main()
