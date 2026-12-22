"""specs.md §1 E6 (external_key_mode), §3 new schema fields, §4 validate().

Schema sections carried over from utils/manifest keep their behaviour; the
cases below are the ones callers rely on (profiles from Tauri, env overrides,
isaa auto-enable, validate checks).
"""
import unittest

import toolboxv2.tb_manifest as tm
from toolboxv2.tb_manifest.schema import TBManifest

from ._helpers import HomeCase, val

UNKNOWN_KEYS = """
    zmq:
      pub: 1
    app:
      name: Unknown
      foo: bar
"""


class NewFieldsTest(unittest.TestCase):

    def test_defaults(self):
        m = TBManifest()
        self.assertEqual(m.remote.url, "")
        self.assertEqual(m.remote.access_code, "")
        self.assertEqual(m.remote.timeout_s, 5)
        self.assertEqual(m.instances, [])
        self.assertEqual(m.heartbeat_s, 30)
        self.assertEqual(val(m.external_key_mode), "open")


class ExternalKeyModeTest(HomeCase):

    def test_missing_field_means_open(self):
        self.write_manifest("app: {name: X}\n")
        self.assertEqual(val(tm.get_manifest(reload=True).external_key_mode), "open")

    def test_open_keeps_unknown_keys_on_save(self):
        self.write_manifest(UNKNOWN_KEYS)
        m = tm.get_manifest(reload=True)
        tm.save_manifest(m)
        raw = self.raw()
        self.assertEqual(raw["zmq"], {"pub": 1})
        self.assertEqual(raw["app"]["foo"], "bar")
        self.assertEqual(raw["app"]["name"], "Unknown")

    def test_open_reports_unknown_keys_as_warnings(self):
        self.write_manifest(UNKNOWN_KEYS)
        ok, msgs = tm.validate(tm.get_manifest(reload=True))
        self.assertTrue(ok, msgs)
        warns = [x for x in msgs if x.startswith("WARN:")]
        self.assertTrue(any("zmq" in x for x in warns), msgs)
        self.assertTrue(any("app.foo" in x for x in warns), msgs)

    def test_validate_without_argument_uses_current_manifest(self):
        self.write_manifest(UNKNOWN_KEYS)
        tm.get_manifest(reload=True)
        ok, msgs = tm.validate()
        self.assertTrue(ok, msgs)
        self.assertTrue(any("zmq" in x for x in msgs), msgs)

    def test_strict_rejects_unknown_keys_with_path(self):
        self.write_manifest("external_key_mode: strict\n" + UNKNOWN_KEYS.replace("\n    ", "\n"))
        with self.assertRaises(tm.ManifestValidationError) as ctx:
            tm.get_manifest(reload=True)
        self.assertIn("zmq", str(ctx.exception))
        self.assertIn("app.foo", str(ctx.exception))

    def test_strict_accepts_known_keys(self):
        self.write_manifest("""
            external_key_mode: strict
            app:
              name: Clean
        """)
        self.assertEqual(tm.get_manifest(reload=True).app.name, "Clean")

    def test_invalid_mode_value(self):
        self.write_manifest("external_key_mode: loose\n")
        with self.assertRaises(tm.ManifestValidationError):
            tm.get_manifest(reload=True)

    def test_invalid_instance_role(self):
        self.write_manifest("""
            instances:
              - {id: a, com_address: "127.0.0.1:1", role: boss, last_seen: "2026-12-14T16:30:00Z"}
        """)
        with self.assertRaises(tm.ManifestValidationError):
            tm.get_manifest(reload=True)


class ValidateChecksTest(HomeCase):
    """Existing validate() checks stay, reported as ERROR:."""

    def _errors(self, text):
        self.write_manifest(text)
        ok, msgs = tm.validate(tm.get_manifest(reload=True))
        return ok, [x for x in msgs if x.startswith("ERROR:")]

    def test_init_module_not_installed(self):
        ok, errors = self._errors("""
            mods:
              installed: {CloudM: "*"}
              init_modules: [Missing]
        """)
        self.assertFalse(ok)
        self.assertTrue(any("Missing" in x for x in errors), errors)

    def test_missing_mod_dependency(self):
        ok, errors = self._errors("""
            mods:
              installed: {CloudM: "*"}
              init_modules: [CloudM]
              open_modules: []
              dependencies: {CloudM: ["DB>=0.1"]}
        """)
        self.assertFalse(ok)
        self.assertTrue(any("DB" in x for x in errors), errors)

    def test_duplicate_worker_ports(self):
        ok, errors = self._errors("""
            workers:
              http: [{name: a, port: 9000}]
              websocket: [{name: b, port: 9000}]
        """)
        self.assertFalse(ok)
        self.assertTrue(any("9000" in x for x in errors), errors)

    def test_ssl_without_certificate(self):
        ok, errors = self._errors("nginx: {ssl_enabled: true}\n")
        self.assertFalse(ok)
        self.assertTrue(any("ssl_certificate" in x for x in errors), errors)


class CarriedOverBehaviourTest(HomeCase):

    def test_legacy_profile_alias_from_tauri(self):
        self.write_manifest("app: {profile: consumer}\n")
        self.assertEqual(val(tm.get_manifest(reload=True).app.profile), "local")

    def test_isaa_enabled_when_installed(self):
        self.write_manifest("mods: {installed: {isaa: '*'}}\n")
        self.assertIsNotNone(tm.get_manifest(reload=True).isaa)

    def test_environment_overrides(self):
        self.write_manifest("app: {environment: production}\n")
        eff = tm.get_manifest(reload=True).get_effective_config()
        self.assertFalse(eff.app.debug)
        self.assertTrue(eff.nginx.ssl_enabled)      # production preset (was database.mode, removed P9)


if __name__ == "__main__":
    unittest.main()
