"""Owner run on Windows: `tb logs server up` timed out at /healthz with only "see docker logs".
The message now says how the container stands (exited with code, restarts), so the cause is
visible without a second run. Docker logs stay out of the message (they may hold secrets).
"""
import json
import os
import sys
from unittest import mock

from toolboxv2.tb_logger.tests._helpers import free_port
from toolboxv2.tb_logger.tests.test_openobserve import ROOT_PW, _O2Case

_EXITED = r'''
import json, sys
args = sys.argv[1:]
if args and args[0] == "inspect":
    print(json.dumps([{"Name": "/tb-openobserve", "RestartCount": 3,     # shape of real `docker inspect`
                       "State": {"Status": "exited", "Running": False, "ExitCode": 101}}]))
    sys.exit(0)
if args and args[0] == "run":
    print("f" * 64)
sys.exit(0)
'''


class ServerUpStateTest(_O2Case):

    def setUp(self):
        super().setUp()
        bindir = self.tmp / "bin2"
        bindir.mkdir()
        script = bindir / "fake_docker.py"
        script.write_text(_EXITED, encoding="utf-8")
        if os.name == "nt":
            (bindir / "docker.bat").write_text(f'@"{sys.executable}" "{script}" %*\n')
        else:
            exe = bindir / "docker"
            exe.write_text(f"#!{sys.executable}\n" + _EXITED, encoding="utf-8")
            exe.chmod(0o755)
        os.environ["PATH"] = str(bindir) + os.pathsep + os.environ["PATH"]
        (self.home / ".env").write_text(f"OPENOBSERVE_ROOT_PASSWORD='{ROOT_PW}'\n", encoding="utf-8")
        os.environ["OPENOBSERVE_ROOT_PASSWORD"] = ROOT_PW
        self.manifest(free_port())                       # nothing answers on this port

    def test_timeout_message_names_container_state(self):
        with mock.patch.object(self.o2, "HEALTH_TIMEOUT", 0.5), \
             mock.patch.object(self.o2, "server_status", return_value={"running": False, "healthy": False}):
            with self.assertRaises(self.o2.ServerSetupError) as cm:
                self.o2.server_up()
        msg = str(cm.exception)
        self.assertIn("exited (code 101)", msg)
        self.assertIn("restarts 3", msg)
        self.assertNotIn(ROOT_PW, msg)
