"""Live-UI owner: persisted mounts (C), nginx-gated
HTTP workers (D), loopback-only bind.

Run: python -m unittest toolboxv2.tests.test_core.test_live_ui_owner -v
"""
import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import yaml


class _Owner:
    def __init__(self):
        self._mounted_sources = {}

    def mount_app(self, joiner, prefix, source):
        self._mounted_sources[source] = {"prefix": prefix}
        return []

    def unmount_app(self, source):
        return self._mounted_sources.pop(source, None) is not None


_APP_ID = "owner-test"   # mounts live in tb_data (ns tray_api) of this app id, own TB_HOME


class TestOwnerMounts(unittest.TestCase):
    def setUp(self):
        from toolboxv2.tb_core.localUI import tray_api
        from toolboxv2.utils.system import user_apps
        self.tray = tray_api
        root = Path(tempfile.mkdtemp(prefix="tb_owner_"))
        d = root / "isaa"
        d.mkdir()
        (d / "feature.yaml").write_text(yaml.safe_dump({"name": "isaa", "user_facing": [
            {"name": "isaa", "mount": {"module": "m.ui", "attr": "app", "prefix": "isaa"}}]}))
        (d / ".installed").touch()
        self.home = root / "tb_home"
        self.patches = [
            mock.patch.object(user_apps, "_features_dir", return_value=root),
            mock.patch.dict("os.environ", {"TB_HOME": str(self.home)}),
            # get_app only names the app id; the mounts go to the real tb_data store
            mock.patch("toolboxv2.get_app", return_value=SimpleNamespace(id=_APP_ID)),
        ]
        for p in self.patches:
            p.start()
        self.owner = _Owner()
        tray_api.set_owner_app(self.owner)

    def tearDown(self):
        from toolboxv2 import tb_data
        tb_data.open_store(_APP_ID).close()
        for p in self.patches:
            p.stop()
        self.tray.set_owner_app(None)

    def _joiner(self, ws=True):
        return SimpleNamespace(_ws_routes=["/ws/open_chat"] if ws else [], title="ISAA")

    def test_started_app_is_persisted_and_restored_by_new_owner(self):
        with mock.patch.object(self.tray, "reload_from_src", return_value=self._joiner()):
            self.tray._cmd_start_app("isaa")
            self.assertEqual(self.tray.load_mounted_apps(), ["isaa"])
            # failover: a fresh owner takes over the port
            new_owner = _Owner()
            self.tray.set_owner_app(new_owner)
            restored = self.tray.restore_mounted_apps()
        self.assertTrue(restored["isaa"]["merged"])
        self.assertIn("app:isaa", new_owner._mounted_sources)
        from toolboxv2 import tb_data
        self.assertEqual(tb_data.open_store(_APP_ID).namespace("tray_api")
                         .get_json(self.tray._MOUNTS_KEY), ["isaa"])

    def test_unmount_removes_from_persisted_list(self):
        with mock.patch.object(self.tray, "reload_from_src", return_value=self._joiner()):
            self.tray._cmd_start_app("isaa")
        self.assertTrue(self.tray._cmd_unmount_app("app:isaa")["unmounted"])
        self.assertEqual(self.tray.load_mounted_apps(), [])

    def test_db_failure_never_breaks_start(self):
        # broken device key file: tb_data raises DeviceKeyError (a real storage failure)
        (self.home / ".info").mkdir(parents=True, exist_ok=True)
        key = self.home / ".info" / "tb_data.key"
        key.write_text("kaputt")
        try:
            with mock.patch.object(self.tray, "reload_from_src", return_value=self._joiner()):
                self.assertTrue(self.tray._cmd_start_app("isaa")["merged"])
                self.assertEqual(self.tray.load_mounted_apps(), [])
        finally:
            key.unlink()                         # tearDown opens the store again


class TestWorkerManagerPolicy(unittest.TestCase):
    def test_live_ui_is_loopback_only(self):
        from toolboxv2.utils.clis.cli_worker_manager import live_ui_bind_host
        cfg = lambda h: SimpleNamespace(manager=SimpleNamespace(live_ui_host=h))  # noqa: E731
        self.assertEqual(live_ui_bind_host(cfg("0.0.0.0")), "127.0.0.1")
        self.assertEqual(live_ui_bind_host(cfg("192.168.1.5")), "127.0.0.1")
        self.assertEqual(live_ui_bind_host(cfg("127.0.0.1")), "127.0.0.1")
        self.assertEqual(live_ui_bind_host(cfg("localhost")), "localhost")

    def test_http_workers_only_with_nginx(self):
        from toolboxv2.utils.clis.cli_worker_manager import DEFAULT_APP, WorkerManager
        mgr = WorkerManager.__new__(WorkerManager)
        mgr.app = DEFAULT_APP
        mgr.config = SimpleNamespace(http_worker=SimpleNamespace(workers=4),
                                     nginx=SimpleNamespace(enabled=False))
        self.assertEqual(mgr._web_count(), 0)
        mgr.config.nginx.enabled = True
        self.assertEqual(mgr._web_count(), 4)



if __name__ == "__main__":
    unittest.main()
