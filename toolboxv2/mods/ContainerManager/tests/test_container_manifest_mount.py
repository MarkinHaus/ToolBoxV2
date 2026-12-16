"""F17: the translated manifest must be mounted where the container reads it.

Before: create_container, update_container and DockerVFS bind-mounted the
translated manifest at /app/tb-manifest.yaml. The toolboxv2 image sets
TB_HOME=/data (Dockerfile.toolbox), so tb_manifest reads
/data/tb-manifest.yaml and the translated manifest was never used.

Now: all three mount it read-only at /data/tb-manifest.yaml.

Checks go through the real code paths with FakeDockerOps (process boundary:
Docker) and a FakeDB. The recorded binds are then materialised under a temp
directory that plays the container's "/" and read with the real tb_manifest
loader, TB_HOME=<root>/data, exactly as the image does.
"""
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from toolboxv2 import tb_manifest as tm
import toolboxv2.mods.ContainerManager as cm
from toolboxv2.mods.ContainerManager import docker_ops
from toolboxv2.mods.ContainerManager.tests.fakes import (
    FakeApp, FakeDB, FakeDockerOps, make_container_spec, seed_container_in_db)

ADMIN_KEY = "test-admin-key-f17"
HOST_MANIFEST = "app: {name: Host}\n"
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
        env.update(TB_HOME=str(self.host), CONTAINER_ADMIN_KEY=ADMIN_KEY)
        for p in (mock.patch.dict(os.environ, env, clear=True),
                  mock.patch.object(cm, "ADMIN_KEY", ADMIN_KEY),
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
        """Materialise file binds under a fake container root, read the manifest there."""
        root = self.tmp / "container_root"
        for host_path, spec in volumes.items():
            src = Path(host_path)
            if not src.is_file():
                continue                        # named volumes / folders
            dst = root / spec["bind"].lstrip("/")
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(src, dst)
        (root / "data").mkdir(parents=True, exist_ok=True)
        with mock.patch.dict(os.environ, {"TB_HOME": str(root / "data")}):
            return tm.get_manifest(reload=True)

    def manifest_binds(self, volumes):
        return {spec["bind"]: (host, spec["mode"]) for host, spec in volumes.items()
                if Path(host).name == "tb-manifest.yaml"}


class CreateContainerMountTest(_Base):

    async def asyncSetUp(self):
        self.db.set("AUTH_USER::usr_f17", json.dumps(
            {"user_id": "usr_f17", "username": "f17", "email": "f17@example.invalid"}))
        res = await cm.create_container(app=self.app, container_type="cli_v4",
                                        user_id="usr_f17", container_name="c17",
                                        admin_key=ADMIN_KEY)
        self.assertFalse(res.is_error(), res.info)
        self.volumes = self.created()["volumes"]

    async def test_manifest_bound_readonly_into_tb_home(self):
        binds = self.manifest_binds(self.volumes)
        self.assertEqual(list(binds), ["/data/tb-manifest.yaml"])
        host, mode = binds["/data/tb-manifest.yaml"]
        self.assertEqual(mode, "ro")
        self.assertEqual(Path(host), cm.container_config_dir("c17") / "tb-manifest.yaml")

    async def test_container_reads_translated_manifest(self):
        m = self.container_reads(self.volumes)
        self.assertEqual(m.app.instance_id, "tbv2_c17")
        self.assertNotEqual(m.app.instance_id, DEFAULT_INSTANCE_ID)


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
        volumes = self.created()["volumes"]
        binds = self.manifest_binds(volumes)
        self.assertEqual(list(binds), ["/data/tb-manifest.yaml"])
        self.assertEqual(binds["/data/tb-manifest.yaml"][1], "ro")
        self.assertEqual(self.container_reads(volumes).app.instance_id, "tbv2_c17")


class DockerVFSMountTest(_Base):

    def test_injected_manifest_bound_into_tb_home(self):
        from toolboxv2.mods.isaa.base.Agent.docker_vfs import DockerConfig, DockerVFS
        vfs = DockerVFS(vfs=None, config=DockerConfig(inject_manifest=True))
        vfs._container_name = "vfs17"
        volumes = vfs._prepare_manifest()
        self.assertIsNotNone(volumes)
        binds = self.manifest_binds(volumes)
        self.assertEqual(list(binds), ["/data/tb-manifest.yaml"])
        self.assertEqual(binds["/data/tb-manifest.yaml"][1], "ro")
        self.assertEqual(self.container_reads(volumes).app.instance_id, "tbv2_vfs17")


if __name__ == "__main__":
    unittest.main()
