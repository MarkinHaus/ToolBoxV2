"""specs.md §4 get_manifest/save_manifest, §5 loading (local part), §8 errors."""
import os
import unittest

import toolboxv2.tb_manifest as tm

from ._helpers import HomeCase, val


class DefaultManifestTest(HomeCase):

    def test_missing_manifest_is_created_strict(self):
        self.assertFalse(self.manifest_path.exists())
        m = tm.get_manifest()
        self.assertTrue(self.manifest_path.is_file())
        self.assertEqual(self.raw().get("external_key_mode"), "strict")
        self.assertEqual(val(m.external_key_mode), "strict")

    def test_default_manifest_validates(self):
        ok, msgs = tm.validate(tm.get_manifest())
        self.assertTrue(ok, msgs)
        self.assertFalse([x for x in msgs if x.startswith("ERROR:")], msgs)


class RoundTripTest(HomeCase):

    def test_save_and_reload(self):
        m = tm.get_manifest()
        m.app.name = "RoundTrip"
        tm.save_manifest(m)
        self.assertEqual(self.raw()["app"]["name"], "RoundTrip")
        self.assertEqual(tm.get_manifest(reload=True).app.name, "RoundTrip")

    def test_save_leaves_no_temp_files(self):
        tm.save_manifest(tm.get_manifest())
        leftovers = [p.name for p in self.home.iterdir()
                     if ".tmp" in p.name or p.name.endswith("~")]
        self.assertEqual(leftovers, [])


class EnvPlaceholderTest(HomeCase):

    MANIFEST = """
        app:
          name: "${TBM_T_NAME:fallback}"
        mods:
          installed: {CloudM: "*"}
          init_modules: ["${TBM_T_MOD:CloudM}"]
        nginx:
          server_name: "${TBM_T_UNSET}"
    """

    def test_default_used_when_env_missing(self):
        self.write_manifest(self.MANIFEST)
        m = tm.get_manifest(reload=True)
        self.assertEqual(m.app.name, "fallback")
        self.assertEqual(m.mods.init_modules, ["CloudM"])

    def test_env_value_wins(self):
        self.write_manifest(self.MANIFEST)
        os.environ["TBM_T_NAME"] = "from-env"
        self.assertEqual(tm.get_manifest(reload=True).app.name, "from-env")

    def test_missing_without_default_stays_literal(self):
        self.write_manifest(self.MANIFEST)
        self.assertEqual(tm.get_manifest(reload=True).nginx.server_name, "${TBM_T_UNSET}")

    def test_schema_defaults_follow_env_at_load_time(self):
        """F6: no os.getenv() frozen at import - defaults resolve on load."""
        self.write_manifest("""
            isaa:
              enabled: true
        """)
        os.environ["FASTMODEL"] = "model-a"
        self.assertEqual(tm.get_manifest(reload=True).isaa.self_agent.fast_model, "model-a")
        os.environ["FASTMODEL"] = "model-b"
        self.assertEqual(tm.get_manifest(reload=True).isaa.self_agent.fast_model, "model-b")


class ProcessCacheTest(HomeCase):

    def test_unchanged_file_returns_cached_object(self):
        a = tm.get_manifest()
        b = tm.get_manifest()
        self.assertIs(a, b)

    def test_changed_mtime_reloads(self):
        self.write_manifest("app: {name: Start}\n")
        self.assertEqual(tm.get_manifest().app.name, "Start")
        self.write_manifest("app: {name: Edited}\n")
        self.bump_mtime(self.manifest_path)
        self.assertEqual(tm.get_manifest().app.name, "Edited")

    def test_reload_true_rereads_even_with_same_mtime(self):
        self.write_manifest("app: {name: Start}\n")
        self.assertEqual(tm.get_manifest().app.name, "Start")
        st = self.manifest_path.stat()
        self.write_manifest("app: {name: Forced}\n")
        os.utime(self.manifest_path, (st.st_atime, st.st_mtime))
        self.assertEqual(tm.get_manifest(reload=True).app.name, "Forced")

    def test_cache_is_per_home(self):
        home_b = self.tmp / "home_b"
        self.write_manifest("app: {name: A}\n")
        self.write_manifest("app: {name: B}\n", home=home_b)
        self.assertEqual(tm.get_manifest().app.name, "A")
        os.environ["TB_HOME"] = str(home_b)
        self.assertEqual(tm.get_manifest().app.name, "B")
        os.environ["TB_HOME"] = str(self.home)
        self.assertEqual(tm.get_manifest().app.name, "A")


class LoudErrorsTest(HomeCase):
    """E8: broken files raise ManifestError subclasses, never 'no manifest'."""

    def test_broken_yaml_raises_manifest_error(self):
        self.write_manifest("app: [unclosed\n")
        with self.assertRaises(tm.ManifestError):
            tm.get_manifest(reload=True)

    def test_invalid_value_raises_validation_error(self):
        self.write_manifest("app: {log_level: NOPE}\n")
        with self.assertRaises(tm.ManifestValidationError) as ctx:
            tm.get_manifest(reload=True)
        self.assertIn("log_level", str(ctx.exception))

    def test_broken_file_is_not_overwritten_by_default(self):
        self.write_manifest("app: [unclosed\n")
        with self.assertRaises(tm.ManifestError):
            tm.get_manifest(reload=True)
        self.assertEqual(self.raw_text(), "app: [unclosed\n")

    def test_error_hierarchy(self):
        for cls in (tm.ManifestValidationError, tm.RemoteUnavailable, tm.InstanceConflict):
            self.assertTrue(issubclass(cls, tm.ManifestError), cls)
        self.assertTrue(issubclass(tm.ManifestError, Exception))


if __name__ == "__main__":
    unittest.main()
