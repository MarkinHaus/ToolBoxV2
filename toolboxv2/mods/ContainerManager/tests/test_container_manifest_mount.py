"""F17: the container config must be mounted where the container reads it.

Before: create_container, update_container and DockerVFS bind-mounted the
translated manifest at /app/tb-manifest.yaml. The toolboxv2 image sets
TB_HOME=/data (Dockerfile.toolbox), so tb_manifest reads
/data/tb-manifest.yaml and the translated manifest was never used.

Now: all three mount it read-only at /data/tb-manifest.yaml, and the .env next
to it (values for its ${VAR}, written by write_container_manifest) read-only at
/data/.env, handed to the container user CONTAINER_UID:GID with mode 0640
(owner, 2026-12-16: option "mount with chown"). If the host may not chown, the
caller gets a ContainerConfigError, never an unreadable mount.

The flow tests set CONTAINER_UID/GID to the uid/gid running the test, so the
real chown is allowed for every developer; RealContainerIdsTest uses the real
1000:1000.

Checks go through the real code paths with FakeDockerOps (process boundary:
Docker) and a FakeDB. The recorded binds are then materialised under a temp
directory that plays the container's "/" and read with the real tb_manifest
loader, TB_HOME=<root>/data, exactly as the image does.
"""
import json
import os
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import yaml
from dotenv import dotenv_values

from toolboxv2 import tb_manifest as tm
import toolboxv2.mods.ContainerManager as cm
from toolboxv2.mods.ContainerManager import docker_ops
from toolboxv2.mods.ContainerManager.tests.fakes import (
    FakeApp, FakeDB, FakeDockerOps, make_container_spec, seed_container_in_db)

ADMIN_KEY = "test-admin-key-f17"
SECRET = "pw f17#$x"
HOST_MANIFEST = """\
app: {name: Host}
observability:
  dashboard:
    password: "${TBC17_PW:}"
"""
# value tb_manifest uses when no manifest is read (schema default)
DEFAULT_INSTANCE_ID = tm.TBManifest().app.instance_id


async def _ok(*_a, **_kw):
    from toolboxv2 import Result
    return Result.ok()


class _Base(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbcm17_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        self.host = self.tmp / "host"
        self.host.mkdir()
        env = {k: v for k, v in os.environ.items() if k != "TB_HOME"}
        env.update(TB_HOME=str(self.host), CONTAINER_ADMIN_KEY=ADMIN_KEY, TBC17_PW=SECRET)
        for p in (mock.patch.dict(os.environ, env, clear=True),
                  mock.patch.object(cm, "ADMIN_KEY", ADMIN_KEY),
                  mock.patch.object(cm, "CONTAINER_UID", os.getuid()),
                  mock.patch.object(cm, "CONTAINER_GID", os.getgid()),
                  mock.patch.object(cm, "deploy_nginx_config", _ok)):
            p.start()
            self.addCleanup(p.stop)
        tm.manifest_file().write_text(HOST_MANIFEST, encoding="utf-8")
        tm.get_manifest(reload=True)

        self.ops = FakeDockerOps()
        previous = docker_ops.get_docker_ops()
        docker_ops.set_docker_ops(self.ops)
        self.addCleanup(docker_ops.set_docker_ops, previous)
        self.db = FakeDB()
        self.app = FakeApp(self.db)

    def created(self):
        self.assertEqual(len(self.ops._containers), 1, self.ops._containers)
        return next(iter(self.ops._containers.values()))

    def container_reads(self, volumes):
        """Materialise file binds under a fake container root, read the manifest there.

        Like the image: TB_HOME=/data, and toolboxv2/__init__ loads TB_HOME/.env
        into the process environment before the manifest is built.
        """
        root = self.tmp / "container_root"
        for host_path, spec in volumes.items():
            src = Path(host_path)
            if not src.is_file():
                continue                        # named volumes / folders
            dst = root / spec["bind"].lstrip("/")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        (root / "data").mkdir(parents=True, exist_ok=True)
        env = {k: v for k, v in os.environ.items() if k != "TBC17_PW"}   # not on the host
        env["TB_HOME"] = str(root / "data")
        env_file = root / "data" / ".env"
        if env_file.is_file():
            env.update({k: v for k, v in dotenv_values(env_file).items() if v is not None})
        with mock.patch.dict(os.environ, env, clear=True):
            return tm.get_manifest(reload=True)

    def config_binds(self, volumes):
        return {spec["bind"]: (host, spec["mode"]) for host, spec in volumes.items()
                if Path(host).name in ("tb-manifest.yaml", ".env")}

    def assert_config_mounted(self, volumes, name):
        binds = self.config_binds(volumes)
        self.assertEqual(sorted(binds), ["/data/.env", "/data/tb-manifest.yaml"])
        self.assertEqual({m for _, m in binds.values()}, {"ro"})
        cfg = cm.container_config_dir(name)
        self.assertEqual(Path(binds["/data/tb-manifest.yaml"][0]), cfg / "tb-manifest.yaml")
        env_host = Path(binds["/data/.env"][0])
        self.assertEqual(env_host, cfg / ".env")
        st = env_host.stat()
        self.assertEqual((st.st_uid, st.st_gid), (cm.CONTAINER_UID, cm.CONTAINER_GID))
        self.assertEqual(stat.S_IMODE(st.st_mode), 0o640)
        self.assertNotIn(SECRET, (cfg / "tb-manifest.yaml").read_text(encoding="utf-8"))
        m = self.container_reads(volumes)
        self.assertEqual(m.app.instance_id, f"tbv2_{name}")
        self.assertNotEqual(m.app.instance_id, DEFAULT_INSTANCE_ID)
        self.assertEqual(m.observability.dashboard.password, SECRET)


class CreateContainerMountTest(_Base):

    async def asyncSetUp(self):
        self.db.set("AUTH_USER::usr_f17", json.dumps(
            {"user_id": "usr_f17", "username": "f17", "email": "f17@example.invalid"}))
        res = await cm.create_container(app=self.app, container_type="cli_v4",
                                        user_id="usr_f17", container_name="c17",
                                        admin_key=ADMIN_KEY)
        self.assertFalse(res.is_error(), res.info)
        self.volumes = self.created()["volumes"]

    async def test_config_mounted_and_read_by_container(self):
        self.assert_config_mounted(self.volumes, "c17")


class CreateWithoutChownRightTest(_Base):

    async def test_loud_error_and_no_container(self):
        self.db.set("AUTH_USER::usr_f17", json.dumps(
            {"user_id": "usr_f17", "username": "f17", "email": "f17@example.invalid"}))
        # OS boundary: the host process may not chown
        with mock.patch.object(cm, "CONTAINER_UID", os.getuid() + 1), \
             mock.patch.object(cm.os, "chown", side_effect=PermissionError(1, "Operation not permitted")):
            res = await cm.create_container(app=self.app, container_type="cli_v4",
                                            user_id="usr_f17", container_name="c17",
                                            admin_key=ADMIN_KEY)
        self.assertTrue(res.is_error())
        self.assertIn("cannot hand", str(res.info))
        self.assertEqual(self.ops._containers, {})


class UpdateContainerMountTest(_Base):

    async def test_recreate_mounts_manifest_into_tb_home(self):
        spec = make_container_spec(container_id="old17", container_name="c17",
                                   container_type="cli_v4")
        seed_container_in_db(self.db, spec)
        cm.write_container_manifest(
            cm.translate_manifest_for_container(tm.get_manifest(reload=True), {}, "c17"), "c17")
        self.ops.add_container("old17", "c17", "toolboxv2:latest", status="running")

        res = await cm.update_container(app=self.app, container_id="old17",
                                        admin_key=ADMIN_KEY, pull=False)
        self.assertFalse(res.is_error(), res.get())
        new = [c for cid, c in self.ops._containers.items() if cid != "old17"]
        self.assertEqual(len(new), 1)
        self.assert_config_mounted(new[0]["volumes"], "c17")

    async def test_without_chown_right_old_container_survives(self):
        spec = make_container_spec(container_id="old17", container_name="c17",
                                   container_type="cli_v4")
        seed_container_in_db(self.db, spec)
        cm.write_container_manifest(
            cm.translate_manifest_for_container(tm.get_manifest(reload=True), {}, "c17"), "c17")
        os.chmod(cm.container_config_dir("c17") / ".env", 0o600)   # not yet handed over
        self.ops.add_container("old17", "c17", "toolboxv2:latest", status="running")
        with mock.patch.object(cm, "CONTAINER_UID", os.getuid() + 1), \
             mock.patch.object(cm.os, "chown", side_effect=PermissionError(1, "Operation not permitted")):
            res = await cm.update_container(app=self.app, container_id="old17",
                                            admin_key=ADMIN_KEY, pull=False)
        self.assertTrue(res.is_error())
        self.assertIn("cannot hand", str(res.info))
        self.assertEqual(self.ops.get_container_status("old17"), "running")
        self.assertEqual(list(self.ops._containers), ["old17"])


class DockerVFSMountTest(_Base):

    def test_injected_manifest_bound_into_tb_home(self):
        from toolboxv2.mods.isaa.base.Agent.docker_vfs import DockerConfig, DockerVFS
        vfs = DockerVFS(vfs=None, config=DockerConfig(inject_manifest=True))
        vfs._container_name = "vfs17"
        volumes = vfs._prepare_manifest()
        self.assertIsNotNone(volumes)
        self.assert_config_mounted(volumes, "vfs17")


_CHILD = """
import os, sys
from pathlib import Path
import toolboxv2.mods.ContainerManager as cm
if os.geteuid() == 0:
    os.setgid(65534); os.setuid(65534)          # a host user without chown right
cm.CONTAINER_UID = cm.CONTAINER_GID = 12345     # nobody can give a file to it but root
try:
    cm.container_config_volumes(Path(sys.argv[1]))
except cm.ContainerConfigError as e:
    print("LOUD:", e)
else:
    print("MOUNTED")
"""


class HandEnvTest(unittest.TestCase):

    def setUp(self):
        self.tmp = Path(tempfile.mkdtemp(prefix="tbcm17h_")).resolve()
        self.addCleanup(shutil.rmtree, self.tmp, True)
        os.chmod(self.tmp, 0o755)
        self.manifest = self.tmp / "tb-manifest.yaml"
        self.manifest.write_text("app: {name: x}\n", encoding="utf-8")
        self.env = self.tmp / ".env"
        self.env.write_text("TBC17_PW=x\n", encoding="utf-8")
        os.chmod(self.env, 0o600)

    def test_real_process_without_chown_right_gets_loud_error(self):
        env = {k: v for k, v in os.environ.items() if k != "TB_HOME"}
        env["TB_HOME"] = str(self.tmp / "home")
        out = subprocess.run([sys.executable, "-I", "-c", _CHILD, str(self.manifest)],
                             capture_output=True, text=True, timeout=120, env=env)
        lines = [l for l in out.stdout.splitlines() if "LOUD:" in l or "MOUNTED" in l]
        self.assertEqual(len(lines), 1, out.stdout + out.stderr)
        self.assertIn("LOUD:", lines[0])
        self.assertIn(str(self.env), lines[0])
        self.assertIn("12345", lines[0])

    def test_no_env_file_mounts_manifest_only(self):
        self.env.unlink()
        self.assertEqual(cm.container_config_volumes(self.manifest),
                         {str(self.manifest): {"bind": "/data/tb-manifest.yaml", "mode": "ro"}})

    def test_real_container_ids(self):
        """With the real 1000:1000: done (root / uid 1000) or a loud error, never a silent mount."""
        try:
            volumes = cm.container_config_volumes(self.manifest)
        except cm.ContainerConfigError as e:
            self.assertNotEqual(os.geteuid(), 0)
            self.assertIn(str(self.env), str(e))
            return
        st = self.env.stat()
        self.assertEqual((st.st_uid, st.st_gid, stat.S_IMODE(st.st_mode)), (1000, 1000, 0o640))
        self.assertEqual(volumes[str(self.env)], {"bind": "/data/.env", "mode": "ro"})


if __name__ == "__main__":
    unittest.main()
