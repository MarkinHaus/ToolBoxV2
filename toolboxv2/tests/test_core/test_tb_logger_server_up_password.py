"""F50 (owner run 2026-12-21, real O2 v1.2.0): `tb logs server up` waited 90 s for /healthz while
the container restarted 10 times. docker logs: "ZO_ROOT_USER_PASSWORD is too weak" (O2
src/jobs/src/job/mod.rs:513, rule in config/src/utils/password.rs: 8-128 chars, lower, upper,
digit, special). Now: the password is checked before `docker run`, and a crash loop ends the
wait early with the container state.
"""
import os
import sys
import time
from unittest import mock

from toolboxv2.tb_logger.tests._helpers import free_port
from toolboxv2.tb_logger.tests.test_openobserve import ROOT_PW, _O2Case

_CRASHING = r'''
import json, sys
args = sys.argv[1:]
if args and args[0] == "inspect":
    print(json.dumps([{"Name": "/tb-openobserve", "RestartCount": 4,
                       "State": {"Status": "restarting", "Running": False, "ExitCode": 1}}]))
    sys.exit(0)
if args and args[0] == "run":
    print("f" * 64)
sys.exit(0)
'''


class PasswordRuleTest(_O2Case):

    def _pw(self, pw):
        (self.home / ".env").write_text(f"OPENOBSERVE_ROOT_PASSWORD='{pw}'\n", encoding="utf-8")
        os.environ["OPENOBSERVE_ROOT_PASSWORD"] = pw
        self.manifest(free_port())

    def test_weak_password_refused_before_docker_run(self):
        weak = "Tb1" + "ab12" * 6                       # what o2_check generated before F50
        self._pw(weak)
        with self.assertRaises(self.o2.ServerSetupError) as cm:
            self.o2.server_up()
        msg = str(cm.exception)
        self.assertIn("too weak", msg)
        self.assertIn("a special character", msg)
        self.assertNotIn(weak, msg)
        self.assertEqual([], [c for c in self.docker_calls() if c["argv"][0] == "run"])

    def test_rule_matches_openobserve(self):
        p = self.o2.password_problem
        self.assertEqual("", p(ROOT_PW))
        self.assertEqual("", p("short1A!"))
        self.assertIn("8-128", p("Ab1!"))
        self.assertIn("8-128", p("Ab1!" * 33))
        self.assertIn("an uppercase letter", p("lower1!x"))
        self.assertIn("a lowercase letter", p("UPPER1!X"))
        self.assertIn("a digit", p("NoDigit!x"))
        self.assertIn("an uppercase letter", p("Ünïcode1a"))      # O2 counts ASCII A-Z only


class CrashLoopTest(_O2Case):

    def setUp(self):
        super().setUp()
        bindir = self.tmp / "bin3"
        bindir.mkdir()
        script = bindir / "fake_docker.py"
        script.write_text(_CRASHING, encoding="utf-8")
        if os.name == "nt":
            (bindir / "docker.bat").write_text(f'@"{sys.executable}" "{script}" %*\n', encoding="utf-8")
        else:
            exe = bindir / "docker"
            exe.write_text(f"#!{sys.executable}\n" + _CRASHING, encoding="utf-8")
            exe.chmod(0o755)
        os.environ["PATH"] = str(bindir) + os.pathsep + os.environ["PATH"]
        (self.home / ".env").write_text(f"OPENOBSERVE_ROOT_PASSWORD='{ROOT_PW}'\n", encoding="utf-8")
        os.environ["OPENOBSERVE_ROOT_PASSWORD"] = ROOT_PW
        self.manifest(free_port())                       # nothing answers on this port

    def test_crash_loop_ends_the_wait_early(self):
        t0 = time.monotonic()
        with mock.patch.object(self.o2, "HEALTH_TIMEOUT", 30.0), \
             mock.patch.object(self.o2, "STATE_EVERY", 0.2), \
             mock.patch.object(self.o2, "server_status", return_value={"running": False, "healthy": False}):
            with self.assertRaises(self.o2.ServerSetupError) as cm:
                self.o2.server_up()
        self.assertLess(time.monotonic() - t0, 10.0)
        msg = str(cm.exception)
        self.assertIn("keeps crashing", msg)
        self.assertIn("restarts 4", msg)
        self.assertNotIn(ROOT_PW, msg)
