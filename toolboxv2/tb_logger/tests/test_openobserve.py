"""specs.md §9 (OpenObserve lokal aufsetzen, remote anbinden), E9, E14.

Process boundaries: `docker` is a fake executable on PATH that records its
argv and the content/mode of any --env-file it gets; OpenObserve itself is
FakeO2 (real HTTP server with O2's answer shapes).
"""
import json
import os
import stat
import sys
import textwrap
import unittest
from pathlib import Path
from unittest import mock

from dotenv import dotenv_values

from ._helpers import CA_FILE, FakeO2, LoggerCase, free_port, read_jsonl
from toolboxv2 import tb_manifest as tm

ROOT_PW = "R00t-Pass#1"

_FAKE_DOCKER = r'''
import json, os, sys
from pathlib import Path
log = Path(os.environ["FAKE_DOCKER_LOG"])
args = sys.argv[1:]
entry = {"argv": args}
if "--env-file" in args:
    p = Path(args[args.index("--env-file") + 1])
    entry["env_file"] = {"path": str(p), "text": p.read_text(encoding="utf-8"), "mode": oct(p.stat().st_mode & 0o777)}
with log.open("a", encoding="utf-8") as f:
    f.write(json.dumps(entry) + "\n")
state = log.with_suffix(".running")
cmd = args[0] if args else ""
if cmd == "run":
    state.write_text("1"); print("f" * 64)
elif cmd in ("stop", "rm"):
    state.unlink(missing_ok=True)
elif cmd == "inspect":                 # `docker inspect <name>` -> JSON list, exit 1 if absent
    if not state.exists():
        print("[]"); sys.exit(1)
    print(json.dumps([{"Name": "/tb-openobserve", "State": {"Running": True, "Status": "running"}}]))
sys.exit(0)
'''


class _O2Case(LoggerCase):

    def setUp(self):
        super().setUp()
        bindir = self.tmp / "bin"
        bindir.mkdir()
        script = bindir / "fake_docker.py"
        script.write_text(_FAKE_DOCKER, encoding="utf-8")
        if os.name == "nt":
            (bindir / "docker.bat").write_text(f'@"{sys.executable}" "{script}" %*\n')
        else:
            exe = bindir / "docker"
            exe.write_text(f"#!{sys.executable}\n" + _FAKE_DOCKER, encoding="utf-8")
            exe.chmod(0o755)
        self.docker_log = self.tmp / "docker.jsonl"
        os.environ["FAKE_DOCKER_LOG"] = str(self.docker_log)
        os.environ["PATH"] = str(bindir) + os.pathsep + os.environ.get("PATH", "")
        from toolboxv2.tb_logger import openobserve
        self.o2 = openobserve

    def docker_calls(self):
        return read_jsonl(self.docker_log)

    def manifest(self, port, endpoint=""):
        self.write_manifest(textwrap.dedent(f"""\
            app: {{name: T}}
            observability:
              ingest:
                endpoint: "{endpoint}"
                org: default
                user: "${{OPENOBSERVE_INGEST_USER:}}"
                token: "${{OPENOBSERVE_INGEST_TOKEN:}}"
                ca_file: "{str(CA_FILE).replace(chr(92), '/')}"
              server:
                port: {port}
                root_email: "${{OPENOBSERVE_ROOT_EMAIL:root@example.com}}"
                root_password: "${{OPENOBSERVE_ROOT_PASSWORD:}}"
            """))
        tm.get_manifest(reload=True)


class ServerUpTest(_O2Case):

    def setUp(self):
        super().setUp()
        (self.home / ".env").write_text(f"OPENOBSERVE_ROOT_PASSWORD='{ROOT_PW}'\n", encoding="utf-8")
        os.environ["OPENOBSERVE_ROOT_PASSWORD"] = ROOT_PW
        os.environ.pop("OPENOBSERVE_INGEST_USER")
        os.environ.pop("OPENOBSERVE_INGEST_TOKEN")
        self.port = free_port()
        self.srv = self.server(tls=False, port=self.port)    # the "container" answers here
        self.manifest(self.port)

    def test_docker_run_without_password_in_argv(self):
        self.o2.server_up()
        (run,) = [c for c in self.docker_calls() if c["argv"][0] == "run"]
        argv = run["argv"]
        self.assertNotIn(ROOT_PW, " ".join(argv))
        self.assertIn(f"127.0.0.1:{self.port}:5080", argv)
        image = argv[-1]
        self.assertIn(":", image)
        self.assertNotIn(":latest", image)
        vols = [argv[i + 1] for i, a in enumerate(argv) if a in ("-v", "--volume")]
        data = (self.home / ".data" / "openobserve").resolve()
        self.assertTrue(any(v.startswith(str(data)) for v in vols), vols)

    def test_env_file_0600_and_deleted_afterwards(self):
        self.o2.server_up()
        (run,) = [c for c in self.docker_calls() if c["argv"][0] == "run"]
        ef = run["env_file"]
        self.assertIn(f"ZO_ROOT_USER_PASSWORD={ROOT_PW}", ef["text"].replace("'", "").replace('"', ""))
        self.assertIn("ZO_ROOT_USER_EMAIL=root@example.com", ef["text"])
        if os.name == "posix":
            self.assertEqual(ef["mode"], "0o600")
        self.assertFalse(Path(ef["path"]).exists())

    def test_ingest_token_created_into_env_not_manifest(self):
        res = self.o2.server_up()
        (tok,) = self.srv.created_tokens
        self.assertEqual(tok["created_by"], "root@example.com")
        values = dotenv_values(self.home / ".env")
        self.assertEqual(values["OPENOBSERVE_INGEST_TOKEN"], tok["token"])
        self.assertEqual(values["OPENOBSERVE_INGEST_USER"], tok["name"])
        text = (self.home / "tb-manifest.yaml").read_text(encoding="utf-8")
        self.assertNotIn(tok["token"], text)
        self.assertNotIn(ROOT_PW, text)
        m = tm.get_manifest(reload=True)
        self.assertEqual(m.observability.ingest.endpoint, f"http://127.0.0.1:{self.port}")
        self.assertTrue(res["healthy"])

    def test_status_and_down(self):
        self.o2.server_up()
        self.assertTrue(self.o2.server_status()["running"])
        self.o2.server_down()
        self.assertFalse(self.o2.server_status()["running"])

    def test_missing_root_password_loud_no_docker(self):
        os.environ.pop("OPENOBSERVE_ROOT_PASSWORD")
        (self.home / ".env").write_text("", encoding="utf-8")
        with self.assertRaises(self.o2.ServerSetupError) as cm:
            self.o2.server_up()
        self.assertIn("OPENOBSERVE_ROOT_PASSWORD", str(cm.exception))
        self.assertEqual([c for c in self.docker_calls() if c["argv"][0] == "run"], [])


class ConnectTest(_O2Case):

    def test_remote_token_into_env_admin_never_stored(self):
        srv = self.server(tls=True, root=("admin@corp.example", "Adm1n-Secret!"))
        os.environ.pop("OPENOBSERVE_INGEST_USER")
        os.environ.pop("OPENOBSERVE_INGEST_TOKEN")
        self.manifest(5080)
        self.o2.connect(srv.endpoint, "default", admin_user="admin@corp.example",
                        admin_password="Adm1n-Secret!")
        (tok,) = srv.created_tokens
        values = dotenv_values(self.home / ".env")
        self.assertEqual(values["OPENOBSERVE_INGEST_TOKEN"], tok["token"])
        self.assertEqual(tm.get_manifest(reload=True).observability.ingest.endpoint, srv.endpoint)
        for p in self.home.rglob("*"):
            if p.is_file():
                self.assertNotIn("Adm1n-Secret!", p.read_text(encoding="utf-8", errors="ignore"), p)

    def test_connect_refuses_plain_http_remote(self):
        self.manifest(5080)
        with self.assertRaises(self.o2.ServerSetupError):
            self.o2.connect("http://o2.example.invalid:5080", "default",
                            admin_user="a", admin_password="b")

    def test_wrong_admin_loud(self):
        srv = self.server(tls=True)
        self.manifest(5080)
        with self.assertRaises(self.o2.ServerSetupError) as cm:
            self.o2.connect(srv.endpoint, "default", admin_user="x", admin_password="wrong")
        self.assertIn("401", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
