"""specs.md §5.1 (E15, E16, E22): Wertformat in SQLite, AAD, kein Klartext auf Platte."""
import os
import unittest

from ._helpers import DataCase

HEADER = 1 + 1 + 8 + 12           # 0x01 | flags | key_id | nonce
TAG = 16


class NoPlaintextTest(DataCase):

    def test_db_and_wal_files_hold_no_plaintext(self):
        """Handprüfung: bekannten Marker schreiben, DB-, WAL- und SHM-Datei durchsuchen.
        Zufallsbytes lassen sich nicht komprimieren, also sähe man Klartext sofort."""
        marker = os.urandom(48)
        text_marker = b"TB-DATA-PLAINTEXT-MARKER-" + os.urandom(8).hex().encode()
        ns = self.ns()
        ns.set("k1", marker)
        ns.set("k2", text_marker)
        ns.set_json("k3", {"secret": text_marker.decode()})
        files = [p for p in self.app_dir().iterdir() if p.name.startswith("tb_data.db")]
        self.assertTrue(any(p.name.endswith("-wal") for p in files), files)   # WAL in use
        for p in files:
            data = p.read_bytes()
            self.assertNotIn(marker, data, p.name)
            self.assertNotIn(text_marker, data, p.name)
        self.open().close()                                   # checkpoint into the main file
        data = self.db_path().read_bytes()
        self.assertNotIn(marker, data)
        self.assertNotIn(text_marker, data)
        self.assertEqual(self.ns().get("k1"), marker)          # still readable

    def test_key_file_and_dek_not_in_db(self):
        """Der Device-Key steht nur in der Key-Datei, nicht in der DB."""
        import base64
        import json
        self.ns().set("k", b"v")
        dev_key = base64.b64decode(json.loads(self.key_file().read_text())["key"])
        self.open().close()
        self.assertNotIn(dev_key, self.db_path().read_bytes())


class FormatTest(DataCase):

    def _val(self, key, ns="t"):
        return self.sql("SELECT val FROM kv WHERE ns=? AND key=?", (ns, key))[0][0]

    def test_inline_format_version_flags_key_id(self):
        """§5.1: 0x01 | flags | key_id (8) | nonce (12) | GCM(data) — key_id = DEK des Namensraums."""
        data = os.urandom(300)
        self.ns().set("k", data)
        val = self._val("k")
        self.assertEqual(val[0], 0x01)
        self.assertEqual(val[1] & 1, 0, "random data must not be compressed")
        self.assertEqual(len(val), HEADER + len(data) + TAG)
        key_id = self.sql("SELECT key_id FROM deks WHERE ns='t'")[0][0]
        self.assertEqual(val[2:10], key_id)

    def test_zlib_only_when_smaller(self):
        """§5.1 flags Bit 0 = zlib, nur wenn kleiner."""
        ns = self.ns()
        ns.set("small", b"a" * 10_000)
        val = self._val("small")
        self.assertEqual(val[1] & 1, 1)
        self.assertLess(len(val), 1000)
        self.assertEqual(ns.get("small"), b"a" * 10_000)
        ns.set("tiny", b"x")
        self.assertEqual(self._val("tiny")[1] & 1, 0)
        self.assertEqual(len(self._val("tiny")), HEADER + 1 + TAG)

    def test_same_value_twice_gives_different_ciphertext(self):
        """Eigene Nonce je Wert."""
        ns = self.ns()
        ns.set("a", b"same")
        ns.set("b", b"same")
        self.assertNotEqual(self._val("a")[10:22], self._val("b")[10:22])


class TamperTest(DataCase):

    def setUp(self):
        super().setUp()
        self.n = self.ns()
        self.n.set("k1", b"value-one")
        self.n.set("k2", b"value-two")
        self.open().close()                        # file is the only truth now

    def _get(self, key, ns="t"):
        return self.ns(ns).get(key)

    def test_value_copied_to_other_key_fails(self):
        """§5.1 AAD enthält den Key: Umkopieren → IntegrityError beim Lesen."""
        v1 = self.sql("SELECT val FROM kv WHERE key='k1'")[0][0]
        self.sql_write("UPDATE kv SET val=? WHERE key='k2'", (v1,))
        with self.assertRaises(self.tbd.IntegrityError):
            self._get("k2")
        self.assertEqual(self._get("k1"), b"value-one")

    def test_value_copied_to_other_namespace_with_same_key_fails(self):
        """AAD enthält den Namensraum."""
        self.ns("u").set("k1", b"other")
        v1 = self.sql("SELECT val FROM kv WHERE ns='t' AND key='k1'")[0][0]
        self.open().close()
        self.sql_write("UPDATE kv SET val=? WHERE ns='u' AND key='k1'", (v1,))
        with self.assertRaises(self.tbd.IntegrityError):
            self._get("k1", ns="u")

    def test_flipped_byte_fails(self):
        for pos in (-1, 25, 1):                    # tag, ciphertext, flags (flags are in the AAD)
            v = bytearray(self.sql("SELECT val FROM kv WHERE key='k1'")[0][0])
            orig = bytes(v)
            v[pos] ^= 0x01
            self.sql_write("UPDATE kv SET val=? WHERE key='k1'", (bytes(v),))
            with self.assertRaises(self.tbd.IntegrityError, msg=f"byte {pos}"):
                self._get("k1")
            self.open().close()
            self.sql_write("UPDATE kv SET val=? WHERE key='k1'", (orig,))
            self.assertEqual(self._get("k1"), b"value-one")
            self.open().close()

    def test_truncated_value_fails(self):
        v = self.sql("SELECT val FROM kv WHERE key='k1'")[0][0]
        self.sql_write("UPDATE kv SET val=? WHERE key='k1'", (v[:-5],))
        with self.assertRaises(self.tbd.IntegrityError):
            self._get("k1")

    def test_integrity_error_is_data_error_and_names_the_key(self):
        """§10: Meldung nennt Ursache; IntegrityError ist ein DataError."""
        v1 = self.sql("SELECT val FROM kv WHERE key='k1'")[0][0]
        self.sql_write("UPDATE kv SET val=? WHERE key='k2'", (v1,))
        with self.assertRaises(self.tbd.DataError) as cm:
            self._get("k2")
        self.assertIsInstance(cm.exception, self.tbd.IntegrityError)
        self.assertIn("k2", str(cm.exception))
        self.assertNotIn("value-one", str(cm.exception))


if __name__ == "__main__":
    unittest.main()
