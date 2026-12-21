"""specs.md §11 (E32, E39, E40, E42), tb_manifest specs §12 N1–N5: Block `database:`.

P: `toolboxv2.tb_data.settings.load() -> DataSettings` (wie tb_logger.settings.load).
"""
import json
import os
import unittest
from pathlib import Path

import yaml

from ._helpers import DataCase

DEFAULTS = {"inline_max_kb": 1024, "chunk_kb": 4096, "tombstone_days": 30,
            "notify_poll_ms": 250, "busy_timeout_s": 30}
FIX = "tb data migrate --manifest"


class BlockTest(DataCase):

    def load(self):
        from toolboxv2.tb_data import settings
        return settings.load()

    def test_defaults_without_block(self):
        self.write_manifest()
        s = self.load()
        self.assertEqual({k: getattr(s, k) for k in DEFAULTS}, DEFAULTS)

    def test_values_from_manifest(self):
        vals = {"inline_max_kb": 8, "chunk_kb": 16, "tombstone_days": 2, "notify_poll_ms": 50,
                "busy_timeout_s": 3}
        self.write_manifest(vals, strict=True)
        s = self.load()
        self.assertEqual({k: getattr(s, k) for k in vals}, vals)

    def test_new_block_valid_in_strict_mode(self):
        """N1: die fünf Keys sind Teil des Schemas (kein unbekannter Key in strict)."""
        self.write_manifest(DEFAULTS, strict=True)
        from toolboxv2 import tb_manifest as tm
        ok, msgs = tm.validate(tm.get_manifest(reload=True))
        self.assertTrue(ok, msgs)
        self.assertEqual([m for m in msgs if "database" in m], [])

    def test_fresh_home_default_manifest_works(self):
        """N2: das neu erzeugte Default-Manifest hat kein database.mode und lädt in strict."""
        self.open()
        raw = yaml.safe_load((self.home / "tb-manifest.yaml").read_text(encoding="utf-8"))
        self.assertNotIn("mode", raw.get("database") or {})
        from toolboxv2 import tb_manifest as tm
        ok, msgs = tm.validate(tm.get_manifest(reload=True))
        self.assertTrue(ok, msgs)


class OldKeysTest(DataCase):

    OLD = {"database": "database:\n  mode: CB\n",
           "database.local": "database:\n  local: {path: ./x}\n",
           "database.redis": "database:\n  redis: {url: 'redis://x'}\n",
           "database.minio": "database:\n  minio: {endpoint: '127.0.0.1:9000'}\n",
           "observability.sync": "observability:\n  sync: {enabled: true}\n"}

    def _write(self, block: str, mode: str):
        (self.home / "tb-manifest.yaml").write_text(
            f"manifest_version: '1.0.0'\nexternal_key_mode: {mode}\napp: {{name: T}}\n" + block,
            encoding="utf-8")

    def test_strict_old_keys_fail_and_name_the_fix(self):
        """E32/E42: strict → ManifestValidationError, Meldung nennt `tb data migrate --manifest`."""
        from toolboxv2 import tb_manifest as tm
        for name, block in self.OLD.items():
            self._write(block, "strict")
            with self.assertRaises(tm.ManifestValidationError, msg=name) as cm:
                tm.get_manifest(reload=True)
            self.assertIn(FIX, str(cm.exception), name)

    def test_open_old_keys_warn_and_name_the_fix(self):
        from toolboxv2 import tb_manifest as tm
        for name, block in self.OLD.items():
            self._write(block, "open")
            ok, msgs = tm.validate(tm.get_manifest(reload=True))
            warns = [m for m in msgs if m.startswith("WARN") and FIX in m]
            self.assertTrue(warns, (name, msgs))

    def test_open_old_keys_store_still_opens(self):
        self._write(self.OLD["database"], "open")
        self.ns().set("k", b"v")
        self.assertEqual(self.ns().get("k"), b"v")


class EnvTest(DataCase):

    def test_legacy_envs_have_no_effect(self):
        """§11: DB_MODE_KEY, IS_OFFLINE_DB, MINIO_*, DEVICE_KEY_DIR, TB_USER_FILES_DB werden nicht gelesen."""
        self.write_manifest()
        ref = self._observe()
        odd = self.tmp / "odd"
        os.environ.update(DB_MODE_KEY="CB", IS_OFFLINE_DB="true", MINIO_ENDPOINT="127.0.0.1:1",
                          MINIO_ACCESS_KEY="x", MINIO_SECRET_KEY="y", MINIO_SECURE="true",
                          DEVICE_KEY_DIR=str(odd / "keys"), TB_USER_FILES_DB=str(odd / "u.db"))
        self.use_home(self.tmp / "home2")
        self.write_manifest()
        got = self._observe()
        self.assertEqual(got, ref)
        self.assertFalse(odd.exists())

    def _observe(self):
        from toolboxv2.tb_data import settings
        s = settings.load()
        st = self.open().status()
        self.ns().set("k", b"v")
        home = Path(os.environ["TB_HOME"])
        return ({k: getattr(s, k) for k in DEFAULTS},
                Path(st["path"]).resolve().relative_to(home.resolve()).as_posix(),
                self.key_file().exists())


class ConverterTest(DataCase):

    def test_converter_writes_no_db_mode_or_minio(self):
        """N5: kein DB_MODE_KEY, IS_OFFLINE_DB, MINIO_* in den Ausgaben; kein database.mode."""
        self.write_manifest(DEFAULTS)
        from toolboxv2 import tb_manifest as tm
        from toolboxv2.tb_manifest.converter import ConfigConverter
        written = ConfigConverter(tm.get_manifest(reload=True)).apply_all()
        self.assertTrue(written)
        for p in written:
            text = Path(p).read_text(encoding="utf-8")
            for bad in ("DB_MODE_KEY", "IS_OFFLINE_DB", "MINIO_"):
                self.assertNotIn(bad, text, p)
            data = json.loads(text) if str(p).endswith(".json") else (
                yaml.safe_load(text) if str(p).endswith((".yaml", ".yml")) else None)
            if isinstance(data, dict):
                self.assertNotIn("mode", data.get("database") or {}, p)


if __name__ == "__main__":
    unittest.main()
