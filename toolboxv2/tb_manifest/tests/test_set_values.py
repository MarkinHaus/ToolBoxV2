"""specs.md §12 N6 (Phase 8 tb_data, Owner 2026-12-21): set_values({dotted: value}).

Single keys change in the raw file under the manifest lock; ${VAR} and unknown keys stay as
written; the result is validated first and an invalid result writes nothing.
"""
import subprocess
import sys
import textwrap
import unittest

import toolboxv2.tb_manifest as tm

from ._helpers import SUBPROCESS_TIMEOUT, HomeCase


class SetValuesTest(HomeCase):

    def setUp(self):
        super().setUp()
        tm.get_manifest()                                  # default (strict) manifest

    def test_sets_dotted_keys_returns_old_values(self):
        old = tm.set_values({"app.name": "Neu", "nginx.enabled": True})
        self.assertEqual(set(old), {"app.name", "nginx.enabled"})
        self.assertEqual(self.raw()["app"]["name"], "Neu")
        self.assertIs(self.raw()["nginx"]["enabled"], True)
        self.assertEqual(tm.get_manifest().app.name, "Neu")      # cache dropped
        self.assertEqual(tm.set_values({"app.name": "Zwei"})["app.name"], "Neu")

    def test_env_placeholders_stay_written(self):
        self.write_manifest("""
            external_key_mode: open
            app:
              name: "${TBM_SV_NAME:fallback}"
            nginx:
              server_name: "${TBM_SV_HOST}"
            custom_block: {keep: 1}
        """)
        tm.set_values({"app.debug": True})
        raw = self.raw()
        self.assertEqual(raw["app"]["name"], "${TBM_SV_NAME:fallback}")
        self.assertEqual(raw["nginx"]["server_name"], "${TBM_SV_HOST}")
        self.assertEqual(raw["custom_block"], {"keep": 1})
        self.assertIs(raw["app"]["debug"], True)

    def test_invalid_value_writes_nothing(self):
        before = self.manifest_path.read_bytes()
        with self.assertRaises(tm.ManifestValidationError):
            tm.set_values({"app.name": "ok", "nginx.enabled": {"not": "a bool"}})
        self.assertEqual(self.manifest_path.read_bytes(), before)

    def test_unknown_key_in_strict_writes_nothing(self):
        before = self.manifest_path.read_bytes()
        with self.assertRaises(tm.ManifestValidationError):
            tm.set_values({"app.no_such_field_xyz": 1})
        self.assertEqual(self.manifest_path.read_bytes(), before)

    def test_old_key_refused(self):
        """N2/N4: an old key can not be written back (strict: error, nothing written)."""
        before = self.manifest_path.read_bytes()
        with self.assertRaises(tm.ManifestValidationError) as cm:
            tm.set_values({"database.mode": "LC"})
        self.assertIn("tb data migrate --manifest", str(cm.exception))
        self.assertEqual(self.manifest_path.read_bytes(), before)

    def test_missing_manifest_names_the_fix(self):
        self.manifest_path.unlink()
        with self.assertRaises(tm.ManifestError) as cm:
            tm.set_values({"app.name": "x"})
        self.assertIn("tb manifest init", str(cm.exception))
        self.assertFalse(self.manifest_path.exists())


_WRITER = textwrap.dedent("""
    import sys, time
    from pathlib import Path
    import toolboxv2.tb_manifest as tm
    key, go = sys.argv[1], Path(sys.argv[2])
    end = time.monotonic() + 60
    while not go.exists():
        if time.monotonic() > end:
            raise SystemExit("no go")
        time.sleep(0.005)
    for i in range(40):
        tm.set_values({key: f"v{i}"})
""")


class ConcurrentWritersTest(HomeCase):

    def test_two_processes_different_keys_no_lost_update(self):
        """Lock: two writers on different keys, the last value of both survives."""
        tm.get_manifest()
        go = self.tmp / "go"
        env = self.subprocess_env()
        procs = [subprocess.Popen([sys.executable, "-c", _WRITER, key, str(go)], env=env,
                                  stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
                 for key in ("app.name", "nginx.server_name")]
        go.touch()
        for p in procs:
            out, err = p.communicate(timeout=SUBPROCESS_TIMEOUT)
            self.assertEqual(p.returncode, 0, err)
        raw = self.raw()
        self.assertEqual((raw["app"]["name"], raw["nginx"]["server_name"]), ("v39", "v39"))


if __name__ == "__main__":
    unittest.main()
