"""specs.md §9 (E25–E29, E31): Export/Import als tar-Strom, Auswahl, Regeln §9.3, Tombstones.

Zwei „Geräte“ = zwei TB_HOME im selben Prozess. P: ein Store bleibt an die Pfade gebunden,
mit denen er geöffnet wurde (TB_HOME wird nur bei open_store gelesen).
"""
import base64
import io
import json
import os
import tarfile
import threading
import unittest

from ._helpers import APP, PACKAGE_KEY_RE, DataCase, b64url_decode

DAY = 86400.0


class TwoDevices(DataCase):
    manifest_db = {"inline_max_kb": 4, "chunk_kb": 4}

    def setUp(self):
        super().setUp()
        self.fix_clock()
        self.home_b = self.tmp / "home_b"
        self.write_manifest(self.manifest_db, home=self.home_b)
        self.a = self.open()
        self.use_home(self.home_b)
        self.b = self.open()
        self.use_home(self.home)

    def export(self, store=None, **kw):
        buf = io.BytesIO()
        info = (store or self.a).export(buf, **kw)
        return buf.getvalue(), info

    def to_b(self, **kw):
        data, info = self.export(**kw)
        self.b.import_(io.BytesIO(data), info.package_key)
        return data, info

    def members(self, data):
        with tarfile.open(fileobj=io.BytesIO(data), mode="r|") as t:
            out = []
            for m in t:
                f = t.extractfile(m)
                out.append((m.name, f.read() if f else b""))
            return out

    def tick(self, s=1.0):
        self.advance(s)


class RoundTripTest(TwoDevices):

    def test_full_roundtrip_values_blobs_namespaces(self):
        ns = self.a.namespace("t")
        ns.set("k", b"v")
        ns.set_json("USER::u1", {"a": 1})
        big = os.urandom(20 * 1024 + 7)
        ns.set("big", big)
        self.a.namespace("cloudm.auth").set("AUTH_USER::x", b"secret")
        data, info = self.to_b()
        tb = self.b.namespace("t")
        self.assertEqual(tb.get("k"), b"v")
        self.assertEqual(tb.get_json("USER::u1"), {"a": 1})
        self.assertEqual(tb.get("big"), big)
        self.assertEqual(self.b.namespace("cloudm.auth").get("AUTH_USER::x"), b"secret")
        self.assertEqual(info.until_seq, self.a.status()["seq"])
        self.assertEqual(info.count, 4)

    def test_tar_layout_and_no_reencryption(self):
        """§9.1: manifest.json zuerst, r/<seq>.json mit gespeichertem Chiffretext, b/<seq> unverändert."""
        ns = self.a.namespace("t")
        ns.set("k", b"v")
        ns.set("big", os.urandom(20 * 1024))
        data, info = self.export()
        members = self.members(data)
        names = [n for n, _ in members]
        self.assertEqual(names[0], "manifest.json")
        man = json.loads(members[0][1])
        self.assertEqual(man["device_id"], self.a.status()["device_id"])
        self.assertEqual(man["until_seq"], info.until_seq)
        for f in ("v", "created", "since"):
            self.assertIn(f, man)
        rows = {json.loads(b)["key"]: (n, json.loads(b)) for n, b in members if n.startswith("r/")}
        self.assertEqual(sorted(rows), ["big", "k"])
        stored = dict(self.sql("SELECT key, val FROM kv WHERE val IS NOT NULL"))
        n, row = rows["k"]
        self.assertEqual(n, f"r/{row['seq']}.json")
        self.assertEqual(base64.b64decode(row["val"]), stored["k"])
        self.assertNotIn("blob", row)
        _, brow = rows["big"]
        blob_name = self.sql("SELECT blob FROM kv WHERE key='big'")[0][0]
        file_bytes = (self.blobs_dir() / blob_name).read_bytes()
        self.assertIn((f"b/{brow['seq']}", file_bytes), members)

    def test_package_key_format_and_never_in_package(self):
        """E28: tbd1-<base64url>, 32 Byte, steht nie im Paket."""
        self.a.namespace("t").set("k", b"v")
        data, info = self.export()
        self.assertRegex(info.package_key, "^" + PACKAGE_KEY_RE.pattern + "$")
        raw = b64url_decode(info.package_key[5:])
        self.assertEqual(len(raw), 32)
        for needle in (info.package_key.encode(), raw, raw.hex().encode(),
                       base64.b64encode(raw), base64.urlsafe_b64encode(raw).rstrip(b"=")):
            self.assertNotIn(needle, data)
        _, info2 = self.export()
        self.assertNotEqual(info.package_key, info2.package_key)       # new key per export

    def test_wrong_key_package_error_before_any_write(self):
        """§9.1: falscher Key → PackageError vor dem ersten Schreiben."""
        self.a.namespace("t").set("k", b"v")
        self.a.namespace("t").set("big", os.urandom(20 * 1024))
        data, info = self.export()
        before_seq = self.b.status()["seq"]
        blobs_before = sorted(os.listdir(self.blobs_dir(home=self.home_b)))
        wrong = "tbd1-" + base64.urlsafe_b64encode(os.urandom(32)).decode().rstrip("=")
        with self.assertRaises(self.tbd.PackageError) as cm:
            self.b.import_(io.BytesIO(data), wrong)
        self.assertIsInstance(cm.exception, self.tbd.DataError)
        self.assertEqual(self.b.status()["seq"], before_seq)
        self.assertEqual(self.b.namespace("t").list(), [])
        self.assertEqual(sorted(os.listdir(self.blobs_dir(home=self.home_b))), blobs_before)
        for bad in ("not-a-key", "tbd1-!!", ""):
            with self.assertRaises(self.tbd.PackageError):
                self.b.import_(io.BytesIO(data), bad)

    def test_broken_stream_package_error(self):
        self.a.namespace("t").set("k", b"v")
        data, info = self.export()
        with self.assertRaises(self.tbd.PackageError):
            self.b.import_(io.BytesIO(b"no tar at all" * 100), info.package_key)

    def test_stream_over_pipe_not_seekable(self):
        """E25: tar-Strom (`w|`/`r|`): Export in eine Pipe, Import aus einer Pipe (nicht seekbar).
        Der Paket-Key steht erst nach export() fest, darum laufen die zwei Pipes nacheinander."""
        ns = self.a.namespace("t")
        ns.set("k", b"v")
        big = os.urandom(200 * 1024)
        ns.set("big", big)
        data, info = self._through_pipe(lambda out: self.a.export(out))
        self.assertEqual(self.members(data)[0][0], "manifest.json")
        r, w = os.pipe()
        t = threading.Thread(target=self._feed, args=(w, data))
        t.start()
        with os.fdopen(r, "rb") as inp:
            self.assertFalse(inp.seekable())
            self.b.import_(inp, info.package_key)
        t.join(30)
        self.assertEqual(self.b.namespace("t").get("big"), big)
        self.assertEqual(self.b.namespace("t").get("k"), b"v")

    @staticmethod
    def _feed(fd, data):
        with os.fdopen(fd, "wb") as out:
            out.write(data)

    def _through_pipe(self, produce):
        r, w = os.pipe()
        result = {}

        def run():
            with os.fdopen(w, "wb") as out:
                self.assertFalse(out.seekable())
                result["info"] = produce(out)
        t = threading.Thread(target=run)
        t.start()
        with os.fdopen(r, "rb") as inp:
            data = inp.read()
        t.join(30)
        return data, result["info"]

    def test_export_audited_without_key_or_values(self):
        """E33: Audit für Export und Import; nie Werte oder Schlüssel."""
        self.start_logger()
        marker = "VALUE-MARKER-" + os.urandom(6).hex()
        self.a.namespace("t").set("k", marker.encode())
        data, info = self.to_b()
        audit = self.log_text("audit").lower()
        self.assertIn("export", audit)
        self.assertIn("import", audit)
        everything = self.log_text("audit") + self.log_text("system") + self.log_text("error")
        self.assertNotIn(info.package_key, everything)
        self.assertNotIn(info.package_key[5:], everything)
        self.assertNotIn(marker, everything)


class SelectionTest(TwoDevices):

    def setUp(self):
        super().setUp()
        t = self.a.namespace("t")
        t.set("USER::u1::a", b"1")
        t.set("USER::u2::b", b"2")
        t.set("OTHER::c", b"3")
        self.a.namespace("x").set("USER::u1::z", b"4")

    def test_namespaces(self):
        _, info = self.to_b(namespaces=["x"])
        self.assertEqual(self.b.namespace("t").list(), [])
        self.assertEqual(self.b.namespace("x").list(), ["USER::u1::z"])
        self.assertEqual(info.count, 1)

    def test_key_prefix(self):
        self.to_b(key_prefix="USER::u1::")
        self.assertEqual(self.b.namespace("t").list(), ["USER::u1::a"])
        self.assertEqual(self.b.namespace("x").list(), ["USER::u1::z"])

    def test_since_only_newer_including_tombstones_and_peer_since(self):
        """E29: since=n → nur seq > n, inkl. Tombstones; peers[device_id] = until_seq."""
        _, first = self.to_b()
        dev_a = self.a.status()["device_id"]
        self.assertEqual(self.b.peer_since(dev_a), first.until_seq)
        self.tick()
        t = self.a.namespace("t")
        t.set("NEW", b"n")
        t.delete("OTHER::c")
        data, info = self.export(since=self.b.peer_since(dev_a))
        self.assertEqual(info.count, 2)
        rows = [json.loads(b) for n, b in self.members(data) if n.startswith("r/")]
        self.assertEqual(sorted(r["key"] for r in rows), ["NEW", "OTHER::c"])
        self.b.import_(io.BytesIO(data), info.package_key)
        tb = self.b.namespace("t")
        self.assertEqual(tb.get("NEW"), b"n")
        self.assertIsNone(tb.get("OTHER::c"))                # tombstone transferred
        self.assertEqual(self.b.peer_since(dev_a), info.until_seq)

    def test_peer_since_unknown_device_is_zero(self):
        self.assertEqual(self.b.peer_since("unknown-device"), 0)


class ImportRulesTest(TwoDevices):
    """§9.3 je Tabellenzeile."""

    def setUp(self):
        super().setUp()
        self.ta = self.a.namespace("t")
        self.tb = self.b.namespace("t")
        self.dev_a = self.a.status()["device_id"]
        self.dev_b = self.b.status()["device_id"]

    def sync(self):
        data, info = self.export(since=self.b.peer_since(self.dev_a))
        self.b.import_(io.BytesIO(data), info.package_key)

    def row_b(self, key):
        return self.sql("SELECT ts, dev, seq FROM kv WHERE key=?", (key,), home=self.home_b)[0]

    def test_missing_locally_take_it(self):
        self.ta.set("k", b"a1")
        self.sync()
        self.assertEqual(self.tb.get("k"), b"a1")
        ts, dev, _ = self.row_b("k")
        self.assertEqual(dev, self.dev_a)                    # version keeps its origin (ts, dev)
        self.assertEqual(ts, int(self.now * 1000))

    def test_same_version_nothing(self):
        """(ts, dev) gleich → nichts: kein neues seq, kein Konflikt, keine Change."""
        self.ta.set("k", b"a1")
        data, info = self.export()
        self.b.import_(io.BytesIO(data), info.package_key)
        seq = self.b.status()["seq"]
        got = []
        self.tb.watch("", got.append)
        self.b.import_(io.BytesIO(data), info.package_key)
        self.assertEqual(self.b.status()["seq"], seq)
        self.assertEqual(self.b.conflicts(), [])
        self.assertEqual(got, [])

    def test_fast_forward_when_local_is_prev(self):
        """Lokal = prev des Eingehenden, Eingehendes neuer → übernehmen, kein Konflikt."""
        self.ta.set("k", b"a1")
        self.sync()
        self.tick()
        self.ta.set("k", b"a2")
        self.sync()
        self.assertEqual(self.tb.get("k"), b"a2")
        self.assertEqual(self.b.conflicts(), [])
        self.assertEqual(self.tb.list(), ["k"])

    def test_fast_forward_even_if_local_ts_is_larger(self):
        """Vorspulen hängt an prev, nicht an der Uhr: B kennt nur die Vorversion."""
        self.ta.set("k", b"a1")
        self.sync()
        self.advance(-100)                                   # A's clock now behind
        self.ta.set("k", b"a2")
        self.sync()
        self.assertEqual(self.tb.get("k"), b"a2")
        self.assertEqual(self.b.conflicts(), [])

    def _diverge(self, a_later: bool):
        self.ta.set("k", b"base")
        self.sync()
        if a_later:
            self.tick(1)
            self.tb.set("k", b"from-b")
            self.tick(1)
            self.ta.set("k", b"from-a")
        else:
            self.tick(1)
            self.ta.set("k", b"from-a")
            self.tick(1)
            self.tb.set("k", b"from-b")
        self.b_ts_before = self.row_b("k")[0]
        got = []
        self.tb.watch("", got.append)
        self.sync()
        return got

    def _copy_key(self, dev, value):
        keys = [k for k in self.tb.list("k.conflict.")]
        self.assertEqual(len(keys), 1, keys)
        k = keys[0]
        _, dev_part, ts_part = k.rsplit(".", 2)
        self.assertEqual(k, f"k.conflict.{dev}.{ts_part}")
        self.assertEqual(self.tb.get(k), value)
        return k, int(ts_part)

    def test_conflict_incoming_newer_wins_local_becomes_copy(self):
        """Sonst verschieden → größeres (ts, dev) gewinnt; Verlierer als <key>.conflict.<dev>.<ts>."""
        got = self._diverge(a_later=True)
        self.assertEqual(self.tb.get("k"), b"from-a")
        k, ts = self._copy_key(self.dev_b, b"from-b")
        self.assertEqual(ts, self.b_ts_before)            # loser keeps its own ts
        c = self.b.conflicts()
        self.assertEqual(len(c), 1)
        self.assertEqual((c[0]["ns"], c[0]["key"], c[0]["copy_key"], c[0]["dev"]),
                         ("t", "k", k, self.dev_b))
        self.assertEqual(self.b.status()["conflicts"], 1)
        self.assertTrue(any(ch.key == "k" and ch.origin == "import" for ch in got))
        self.assertTrue(any(ch.key == k and ch.origin == "import" for ch in got))

    def test_conflict_local_newer_wins_incoming_becomes_copy(self):
        self._diverge(a_later=False)
        self.assertEqual(self.tb.get("k"), b"from-b")
        k, ts = self._copy_key(self.dev_a, b"from-a")
        (a_ts,), = self.sql("SELECT ts FROM kv WHERE key='k'")
        self.assertEqual(ts, a_ts)

    def test_conflict_same_ts_larger_device_id_wins(self):
        """E31: Gleichstand der Uhr → Geräte-ID entscheidet."""
        self.ta.set("k", b"base")
        self.sync()
        self.tick()
        self.ta.set("k", b"from-a")
        self.tb.set("k", b"from-b")                          # same frozen ms
        self.sync()
        winner = b"from-a" if self.dev_a > self.dev_b else b"from-b"
        loser_dev = self.dev_b if self.dev_a > self.dev_b else self.dev_a
        self.assertEqual(self.tb.get("k"), winner)
        self.assertEqual(self.tb.list("k.conflict.")[0].split(".")[2], loser_dev)

    def test_tombstone_is_a_version(self):
        """Tombstones zählen als Version: neuere Löschung gewinnt, alter Wert bleibt als Kopie."""
        self.ta.set("k", b"base")
        self.sync()
        self.tick()
        self.tb.set("k", b"b-edit")
        self.tick()
        self.ta.delete("k")
        self.sync()
        self.assertIsNone(self.tb.get("k"))
        self._copy_key(self.dev_b, b"b-edit")

    def test_conflict_audited(self):
        self.start_logger()
        self._diverge(a_later=True)
        self.assertIn("conflict", self.log_text("audit").lower())
        self.assertNotIn("from-b", self.log_text("audit"))

    def test_conflicts_list_and_drop(self):
        """E26: tb data conflicts auflisten / löschen; drop_conflicts(ns=…) nur dieser Namensraum."""
        self._diverge(a_later=True)
        self.a.namespace("u").set("k", b"base")
        self.sync()
        self.tick()
        self.b.namespace("u").set("k", b"ub")
        self.tick()
        self.a.namespace("u").set("k", b"ua")
        self.sync()
        self.assertEqual(sorted(c["ns"] for c in self.b.conflicts()), ["t", "u"])
        self.b.drop_conflicts(ns="u")
        self.assertEqual([c["ns"] for c in self.b.conflicts()], ["t"])
        self.assertEqual(self.b.namespace("u").list("k.conflict."), [])
        self.b.drop_conflicts()
        self.assertEqual(self.b.conflicts(), [])
        self.assertEqual(self.tb.list("k.conflict."), [])
        self.assertEqual(self.tb.get("k"), b"from-a")


class TombstoneCleanupTest(TwoDevices):
    manifest_db = {"inline_max_kb": 4, "chunk_kb": 4, "tombstone_days": 30}

    def test_cleanup_after_tombstone_days_sets_horizon_and_since_too_old(self):
        """E27: Aufräumen nach tombstone_days beim Start; danach since < horizon → SinceTooOld."""
        t = self.a.namespace("t")
        t.set("old", b"1")
        t.set("young", b"1")
        t.delete("old")
        self.advance(25 * DAY)
        t.delete("young")
        seq_old_tomb = self.sql("SELECT seq FROM kv WHERE key='old'")[0][0]
        self.a.export(io.BytesIO(), since=0)                   # still fine
        self.a.close()
        self.advance(6 * DAY)                                  # old: 31 days, young: 6 days
        self.a = self.open()
        self.assertEqual(self.sql("SELECT key FROM kv WHERE deleted=1"), [("young",)])
        self.assertEqual(self.a.status()["tombstones"], 1)
        horizon = int(dict(self.sql("SELECT k, v FROM meta"))["tombstone_horizon_seq"])
        self.assertGreaterEqual(horizon, seq_old_tomb)
        with self.assertRaises(self.tbd.SinceTooOld) as cm:
            self.a.export(io.BytesIO(), since=0)
        self.assertIsInstance(cm.exception, self.tbd.DataError)
        self.a.export(io.BytesIO(), since=horizon)             # at the horizon: ok
        data, info = self.export()                             # full export always works
        self.assertGreater(info.count, 0)

    def test_tombstone_days_from_manifest(self):
        self.write_manifest({"tombstone_days": 2})
        t = self.a.namespace("t")
        t.set("k", b"1")
        t.delete("k")
        self.a.close()
        self.advance(3 * DAY)
        self.a = self.open()
        self.assertEqual(self.sql("SELECT key FROM kv WHERE deleted=1"), [])


if __name__ == "__main__":
    unittest.main()
