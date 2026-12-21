"""specs.md §6 (E16–E20, E41, E44): Device-Key-Datei, TB_DATA_KEY, rekey, DEK-Hülle.

P (Verpackung mit TB_DATA_KEY): ct = AES-256-GCM(scrypt(TB_DATA_KEY, salt, n, r, p, 32), nonce,
device_key, aad=None). P: TB_DATA_KEY kommt aus os.environ, sonst aus env_file() (TB_HOME/.env).
"""
import base64
import json
import os
import stat
import sys
import unittest

from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from ._helpers import APP, DataCase

FIX_CMD = "tb data rekey --old-key-env"


def unwrap(doc: dict, secret: str) -> bytes:
    kdf = Scrypt(salt=base64.b64decode(doc["salt"]), length=32, n=doc["n"], r=doc["r"], p=doc["p"])
    k = kdf.derive(secret.encode())
    return AESGCM(k).decrypt(base64.b64decode(doc["nonce"]), base64.b64decode(doc["ct"]), None)


class KeyFileTest(DataCase):

    def doc(self):
        return json.loads(self.key_file().read_text(encoding="utf-8"))

    def test_created_on_first_open_unwrapped_32_bytes(self):
        self.assertFalse(self.key_file().exists())
        self.open()
        d = self.doc()
        self.assertEqual(d["v"], 1)
        self.assertIs(d["wrapped"], False)
        self.assertEqual(len(base64.b64decode(d["key"])), 32)

    @unittest.skipIf(sys.platform == "win32", "POSIX-Rechte; Windows: nur Besitzer (nicht automatisch geprüft)")
    def test_permissions_0600(self):
        self.open()
        self.assertEqual(stat.S_IMODE(self.key_file().stat().st_mode), 0o600)

    def test_wrapped_with_tb_data_key_scrypt(self):
        """E17: mit TB_DATA_KEY verpackt, scrypt n=2**15 r=8 p=1; Klartext-Key nicht in der Datei."""
        os.environ["TB_DATA_KEY"] = "correct horse battery staple"
        self.ns().set("k", b"v")
        d = self.doc()
        self.assertIs(d["wrapped"], True)
        self.assertEqual((d["kdf"], d["n"], d["r"], d["p"]), ("scrypt", 2 ** 15, 8, 1))
        self.assertNotIn("key", d)
        dev = unwrap(d, "correct horse battery staple")
        self.assertEqual(len(dev), 32)
        self.assertNotIn(base64.b64encode(dev).decode(), self.key_file().read_text())
        self.assertIs(self.open().status()["key_wrapped"], True)

    def test_tb_data_key_from_env_file(self):
        """E17: TB_DATA_KEY aus TB_HOME/.env, auch ohne App (Prozess ohne die Env)."""
        (self.home / ".env").write_text("TB_DATA_KEY=from-env-file\n", encoding="utf-8")
        proc = self.child("from toolboxv2 import tb_data\n"
                          "tb_data.open_store(ARGS[0]).namespace('t').set('k', b'v')\nprint('ok')", APP)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(len(unwrap(self.doc(), "from-env-file")), 32)

    def test_one_key_per_tb_home_shared_by_apps(self):
        """E44: ein Key je TB_HOME, alle App-IDs teilen ihn."""
        self.ns(app="a").set("k", b"1")
        before = self.key_file().read_bytes()
        self.ns(app="b").set("k", b"2")
        self.assertEqual(self.key_file().read_bytes(), before)
        self.assertEqual(sorted(p.name for p in self.key_file().parent.iterdir()
                                if p.name.startswith("tb_data")), ["tb_data.key"])

    def test_old_device_enc_untouched(self):
        """E18: .info/device.enc wird weder gelesen-und-geschrieben noch ersetzt."""
        info = self.home / ".info"
        info.mkdir()
        old = info / "device.enc"
        old.write_bytes(b"\x01legacy-device-key-blob")
        os.utime(old, (1_000_000_000, 1_000_000_000))
        self.ns().set("k", b"v")
        self.assertEqual(old.read_bytes(), b"\x01legacy-device-key-blob")
        self.assertEqual(old.stat().st_mtime, 1_000_000_000)
        self.assertNotEqual(self.key_file().read_bytes(), old.read_bytes())

    def test_device_key_dir_env_has_no_effect(self):
        """§11: DEVICE_KEY_DIR wird nicht gelesen; Ort bleibt info_dir()."""
        elsewhere = self.tmp / "elsewhere"
        os.environ["DEVICE_KEY_DIR"] = str(elsewhere)
        self.open()
        self.assertTrue(self.key_file().exists())
        self.assertFalse(elsewhere.exists())


class FailLoudTest(DataCase):

    def setUp(self):
        super().setUp()
        self.ns().set("k", b"v")
        self.open().close()

    def assert_key_error(self, *needles):
        before = self.key_file().read_bytes() if self.key_file().exists() else None
        with self.assertRaises(self.tbd.DeviceKeyError) as cm:
            self.open()
        msg = str(cm.exception)
        for n in needles:
            self.assertIn(n, msg)
        after = self.key_file().read_bytes() if self.key_file().exists() else None
        self.assertEqual(after, before, "key file must never be recreated or rewritten")
        self.assertIsInstance(cm.exception, self.tbd.DataError)
        return msg

    def test_missing_key_with_existing_db(self):
        """§6: Datei fehlt, DB da → DeviceKeyError mit Behebung, kein neuer Key."""
        self.key_file().unlink()
        self.assert_key_error("tb_data.key")
        self.assertFalse(self.key_file().exists())

    def test_corrupt_key_file_never_regenerated(self):
        self.key_file().write_text("not json", encoding="utf-8")
        self.assert_key_error("tb_data.key")

    def test_wrapped_but_tb_data_key_missing(self):
        self._wrap("k1")
        os.environ.pop("TB_DATA_KEY")
        self.assert_key_error("TB_DATA_KEY", FIX_CMD)

    def test_wrapped_but_wrong_tb_data_key(self):
        """E20: Meldung nennt den Fix-Befehl."""
        self._wrap("k1")
        os.environ["TB_DATA_KEY"] = "wrong"
        self.assert_key_error("TB_DATA_KEY", FIX_CMD)

    def test_new_tb_data_key_without_rekey_has_no_effect(self):
        """§6: TB_DATA_KEY neu → wirkt erst nach rekey; Datei bleibt unverpackt, Daten lesbar."""
        before = self.key_file().read_bytes()
        os.environ["TB_DATA_KEY"] = "new"
        self.assertEqual(self.ns().get("k"), b"v")
        self.assertEqual(self.key_file().read_bytes(), before)

    def test_existing_data_unreadable_with_other_device_key_gives_integrity_error(self):
        """Key-Datei einer anderen Instanz eingespielt → Werte nicht lesbar (laut, nicht leer)."""
        other = self.tmp / "other"
        self.use_home(other)
        self.ns().set("k", b"x")
        self.open().close()
        foreign = self.key_file().read_bytes()
        self.use_home(self.home)
        self.key_file().write_bytes(foreign)
        with self.assertRaises(self.tbd.DataError):
            self.ns().get("k")

    def _wrap(self, secret):
        os.environ["TB_DATA_KEY"] = secret
        code, out, err = self.cli("rekey")
        self.assertEqual(code, 0, err)
        self.assertIs(json.loads(self.key_file().read_text())["wrapped"], True)


class RekeyTest(DataCase):

    def setUp(self):
        super().setUp()
        self.ns().set("k", b"v")
        self.ns().set("big", os.urandom(1 << 20) + os.urandom(10))
        self.open().close()
        self.data_before = self.sql("SELECT key, val, blob FROM kv ORDER BY key")
        self.dev = base64.b64decode(json.loads(self.key_file().read_text())["key"])

    def doc(self):
        return json.loads(self.key_file().read_text(encoding="utf-8"))

    def test_rekey_wraps_then_rewraps_then_unwraps_data_untouched(self):
        """E20: nur per Befehl; packt nur die Key-Datei neu, nicht die Daten."""
        os.environ["TB_DATA_KEY"] = "k1"
        code, out, err = self.cli("rekey")
        self.assertEqual(code, 0, err)
        self.assertEqual(unwrap(self.doc(), "k1"), self.dev)
        os.environ.update(OLD_TB_DATA_KEY="k1", TB_DATA_KEY="k2")
        code, out, err = self.cli("rekey", "--old-key-env", "OLD_TB_DATA_KEY")
        self.assertEqual(code, 0, err)
        self.assertEqual(unwrap(self.doc(), "k2"), self.dev)
        self.assertEqual(self.ns().get("k"), b"v")
        self.open().close()
        os.environ.pop("TB_DATA_KEY")
        os.environ["OLD_TB_DATA_KEY"] = "k2"
        code, out, err = self.cli("rekey", "--old-key-env", "OLD_TB_DATA_KEY")
        self.assertEqual(code, 0, err)
        d = self.doc()
        self.assertIs(d["wrapped"], False)
        self.assertEqual(base64.b64decode(d["key"]), self.dev)
        self.assertEqual(self.sql("SELECT key, val, blob FROM kv ORDER BY key"), self.data_before)
        self.assertEqual(self.ns().get("k"), b"v")

    def test_rekey_with_wrong_old_key_fails_and_keeps_file(self):
        os.environ["TB_DATA_KEY"] = "k1"
        self.assertEqual(self.cli("rekey")[0], 0)
        before = self.key_file().read_bytes()
        os.environ.update(OLD_TB_DATA_KEY="nope", TB_DATA_KEY="k2")
        code, out, err = self.cli("rekey", "--old-key-env", "OLD_TB_DATA_KEY")
        self.assertNotEqual(code, 0)
        self.assertIn("OLD_TB_DATA_KEY", err)
        self.assertEqual(self.key_file().read_bytes(), before)

    def test_rekey_is_audited_without_key_material(self):
        """E33: Audit für Rekey, nie Schlüssel loggen."""
        self.start_logger()
        os.environ["TB_DATA_KEY"] = "secret-k1"
        self.assertEqual(self.cli("rekey")[0], 0)
        audit = self.log_text("audit")
        self.assertIn("rekey", audit.lower())
        for s in ("secret-k1", base64.b64encode(self.dev).decode(), self.dev.hex()):
            self.assertNotIn(s, audit + self.log_text("system") + self.log_text("error"))


class ExtraHullTest(DataCase):

    def test_wrap_extra_roundtrip_and_wrong_key(self):
        """E19/E41: DEK zusätzlich mit fremdem Schlüssel verpacken; tb_data speichert nur die Hülle.
        P: unwrap_extra liefert den DEK (32 Byte); falscher Schlüssel → IntegrityError."""
        ns = self.ns("cloudm.auth")
        ns.set("k", b"v")
        account = os.urandom(32)
        ns.wrap_extra("account", account)
        extra = json.loads(self.sql("SELECT extra FROM deks WHERE ns='cloudm.auth'")[0][0])
        self.assertIn("account", extra)
        raw = self.db_path().read_bytes() + b"".join(
            p.read_bytes() for p in self.app_dir().iterdir() if p.name.startswith("tb_data.db-"))
        self.assertNotIn(account, raw)
        dek = ns.unwrap_extra("account", account)
        self.assertEqual(len(dek), 32)
        self.assertNotIn(dek, raw)
        with self.assertRaises(self.tbd.IntegrityError):
            ns.unwrap_extra("account", os.urandom(32))
        self.assertEqual(ns.get("k"), b"v")


if __name__ == "__main__":
    unittest.main()
