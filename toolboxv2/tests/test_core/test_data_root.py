"""State root = TB_HOME (toolboxv2.tb_manifest.paths, specs.md §2).

Migrated from the _state_dir tests: TB_DATA_DIR / TB_INSTALL_DIR are gone,
TB_HOME is the only path env.
"""
import os, tempfile, unittest
from pathlib import Path
from unittest import mock


class _EnvCase(unittest.TestCase):
    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self._tmp.cleanup)
        self.tmp = Path(self._tmp.name)
        env = mock.patch.dict(os.environ)   # restores the whole env afterwards
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("TB_HOME", None)


class DataRootTest(_EnvCase):

    def test_tb_home_is_the_state_root(self):
        """Explicit TB_HOME (e.g. Docker volume): exactly ONE .data level below it."""
        from toolboxv2.tb_manifest import paths
        dd = self.tmp / "dockermount"
        os.environ["TB_HOME"] = str(dd)
        self.assertEqual(dd, paths.home())
        self.assertEqual(dd / ".data", paths.data_root())
        self.assertEqual(dd / ".info", paths.info_dir())

    def test_packaged_state_root_is_install_dir(self):
        from toolboxv2.tb_manifest import paths
        install = self.tmp / "install"
        with mock.patch.object(paths, "is_packaged_install", lambda: True), \
                mock.patch.object(paths, "_installed_root", lambda: install):
            self.assertEqual(install, paths.home())
            self.assertEqual(install / ".data", paths.data_root())
            self.assertEqual(install / ".info", paths.info_dir())

    def test_source_checkout_layout_is_unchanged(self):
        """Source checkout keeps the historic layout: <package dir>/.data, /.info."""
        import toolboxv2
        from toolboxv2.tb_manifest import paths
        pkg = Path(toolboxv2.tb_root_dir).resolve()
        with mock.patch.object(paths, "is_packaged_install", lambda: False):
            self.assertEqual(pkg, paths.home())
            self.assertEqual(pkg / ".data", paths.data_root())
            self.assertEqual(pkg / ".info", paths.info_dir())

    def test_app_dirs_are_one_level_below_state_root(self):
        """The running App uses <state root>/.data/<id> -- never .data/.data."""
        import toolboxv2
        os.environ["TB_HOME"] = str(self.tmp / "home")
        app = toolboxv2.get_app("test_data_root")
        for d in (app.data_dir, app.config_dir, app.info_dir):
            parts = Path(d).parts
            self.assertFalse(
                any(parts[i] == ".data" and parts[i + 1] == ".data" for i in range(len(parts) - 1)),
                f"nested .data in {d}")
        self.assertEqual(".data", Path(app.data_dir).parent.name)
        self.assertEqual(".config", Path(app.config_dir).parent.name)
        self.assertEqual(".info", Path(app.info_dir).parent.name)
        self.assertEqual(self.tmp / "home" / ".data", Path(app.data_dir).parent)


class InstalledRootTest(unittest.TestCase):
    """One rule for installer and core: the core finds the dir the installer used."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.tmp = Path(self._tmp.name)
        env = mock.patch.dict(os.environ)
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop("TB_HOME", None)

    def tearDown(self):
        self._tmp.cleanup()

    def _fake_pkg(self, layout: str, manifest: bool) -> Path:
        install = self.tmp / "custom dir"
        pkg = install / layout / "toolboxv2"
        pkg.mkdir(parents=True)
        if manifest:
            (install / "install.manifest").write_text("install_mode: uv\n", encoding="utf-8")
        (pkg / "tb_manifest").mkdir()
        return pkg / "tb_manifest" / "paths.py"

    def _root_for(self, fake_file: Path):
        from toolboxv2.tb_manifest import paths
        with mock.patch.object(paths, "__file__", str(fake_file)):
            return paths._installed_root(), paths.home()

    def test_uv_layout_unix(self):
        f = self._fake_pkg("uv-tools/toolboxv2/lib/python3.13/site-packages", True)
        root, usd = self._root_for(f)
        self.assertEqual((self.tmp / "custom dir").resolve(), root)
        self.assertEqual(root, usd)

    def test_uv_layout_windows(self):
        f = self._fake_pkg("uv-tools/toolboxv2/Lib/site-packages", True)
        self.assertEqual((self.tmp / "custom dir").resolve(), self._root_for(f)[0])

    def test_venv_layout(self):
        f = self._fake_pkg(".venv/lib/python3.13/site-packages", True)
        self.assertEqual((self.tmp / "custom dir").resolve(), self._root_for(f)[0])

    def test_plain_project_venv_is_not_an_installation(self):
        """No install.manifest -> not ours -> per-user default, never the project dir."""
        from toolboxv2.tb_manifest import paths
        f = self._fake_pkg(".venv/lib/python3.13/site-packages", False)
        root, usd = self._root_for(f)
        self.assertIsNone(root)
        self.assertEqual(paths._default_user_dir(), usd)

    def test_tb_home_wins(self):
        from toolboxv2.tb_manifest import paths
        f = self._fake_pkg("uv-tools/toolboxv2/lib/python3.13/site-packages", True)
        os.environ["TB_HOME"] = str(self.tmp / "forced")
        with mock.patch.object(paths, "__file__", str(f)):
            self.assertEqual(self.tmp / "forced", paths.home())


class PublishedInstallDirTest(unittest.TestCase):
    """The core tells the Tauri shell where it is installed (core update, custom path)."""

    def test_packaged_core_publishes_install_dir(self):
        import json
        from toolboxv2.tb_manifest import paths
        import toolboxv2.tb_manifest as tm
        from toolboxv2.utils.workers.fast import endpoint
        saved = os.environ.get("TB_HOME")
        with tempfile.TemporaryDirectory() as d:
            target = Path(d) / "local_ui.json"
            os.environ["TB_HOME"] = str(Path(d) / "my install")
            try:
                with mock.patch.object(tm, "is_packaged_install", lambda: True), \
                        mock.patch.object(endpoint, "endpoint_file", lambda: target):
                    self.assertEqual(target, endpoint.publish_endpoint("127.0.0.1", 8467))
                data = json.loads(target.read_text(encoding="utf-8"))
                self.assertEqual(str(Path(d) / "my install"), data["install_dir"])
                self.assertEqual(8467, data["port"])
                with mock.patch.object(tm, "is_packaged_install", lambda: False), \
                        mock.patch.object(endpoint, "endpoint_file", lambda: target):
                    endpoint.publish_endpoint("127.0.0.1", 8467)
                self.assertNotIn("install_dir", json.loads(target.read_text(encoding="utf-8")),
                                 "a source checkout is not an installation")
            finally:
                os.environ.pop("TB_HOME", None)
                if saved is not None:
                    os.environ["TB_HOME"] = saved
                for k in ("TB_LOCAL_UI_HOST", "TB_LOCAL_UI_PORT"):
                    os.environ.pop(k, None)


class SitePackagesCleanTest(unittest.TestCase):
    """R2: packaged code must not write .data/.config/.info into site-packages."""

    def setUp(self):
        self._tmp = tempfile.TemporaryDirectory()
        self.install = Path(self._tmp.name)

    def tearDown(self):
        self._tmp.cleanup()

    def test_blob_storage_default_goes_to_data_dir(self):
        import inspect
        import toolboxv2.utils.extras.blobs as bl
        src = inspect.getsource(bl)
        self.assertNotIn("tb_root_dir / \".data\"", src,
                         "R2: blobs must use data_root(), not tb_root_dir")

    def test_login_cli_sessions_not_tb_root(self):
        import inspect
        import toolboxv2.mods.CloudM.LogInSystem as li
        src = inspect.getsource(li)
        self.assertNotIn("tb_root_dir / \".data\"", src)

    def test_session_fallback_no_pkg_relative(self):
        import inspect
        import toolboxv2.utils.system.session as ss
        src = inspect.getsource(ss)
        self.assertNotIn("Path(__file__).parent.parent.parent / \".data\"", src)

    def test_info_family_uses_info_dir(self):
        import inspect
        import toolboxv2.utils.clis.service_manager as sm
        src = inspect.getsource(sm)
        self.assertNotIn("tb_root_dir / \".info\"", src)


class NoStateInPackageDirTest(unittest.TestCase):
    """Writers of local state go through tb_manifest (TB_HOME), not through tb_root_dir."""

    def test_file_handler_has_no_own_base_path(self):
        # P9: FileHandler stores in tb_data (TB_HOME/.data/<app_id>), no own base path
        import inspect
        import toolboxv2.utils.system.file_handler as fh
        src = inspect.getsource(fh)
        self.assertIn("tb_data.open_store", src)
        self.assertNotIn("tb_root_dir", src)


if __name__ == "__main__":
    unittest.main()
