"""specs.md §3 (API), §4 (SQLite, Schema, Seq), E21 (Pfad), E27 (Tombstones), Threads."""
import json
import os
import threading
import unittest
import uuid

from ._helpers import APP, DataCase


class PathTest(DataCase):

    def test_open_store_creates_app_dir_db_and_blobs(self):
        """E21: data_root()/<app_id>/ und blobs/ werden angelegt, Datei tb_data.db."""
        self.assertFalse(self.app_dir().exists())
        self.open()
        self.assertTrue(self.db_path().is_file())
        self.assertTrue(self.blobs_dir().is_dir())

    def test_open_store_is_idempotent_per_path(self):
        a = self.open()
        b = self.open()
        self.assertIs(a, b)
        other = self.open("app2")
        self.assertIsNot(a, other)
        self.assertTrue(self.db_path("app2").is_file())

    def test_close_then_open_gives_new_store_with_same_data(self):
        """P: nach close() liefert open_store ein neues Objekt (neuer Start)."""
        s = self.open()
        s.namespace("t").set("k", b"v")
        s.close()
        s2 = self.open()
        self.assertIsNot(s, s2)
        self.assertEqual(s2.namespace("t").get("k"), b"v")

    def test_status_reports_path_seq_namespaces_device(self):
        s = self.open()
        s.namespace("a").set("k", b"1")
        s.namespace("b").set("k", b"2")
        st = s.status()
        self.assertEqual(os.path.realpath(st["path"]), os.path.realpath(self.db_path()))
        self.assertEqual(st["seq"], 2)
        self.assertEqual(sorted(st["namespaces"]), ["a", "b"])
        self.assertEqual(st["device_id"], self.sql("SELECT v FROM meta WHERE k='device_id'")[0][0])
        self.assertIs(st["key_wrapped"], False)
        self.assertEqual(st["tombstones"], 0)
        self.assertEqual(st["conflicts"], 0)
        self.assertGreater(st["size"], 0)


class SchemaTest(DataCase):

    def test_wal_and_tables(self):
        """§4: WAL, Tabellen und Spalten wie spezifiziert, schema=1."""
        self.ns().set("k", b"v")
        self.assertEqual(self.sql("PRAGMA journal_mode")[0][0].lower(), "wal")
        cols = {t: {r[1] for r in self.sql(f"PRAGMA table_info({t})")}
                for t in ("meta", "deks", "kv", "peers", "conflicts")}
        self.assertEqual(cols["meta"], {"k", "v"})
        self.assertLessEqual({"ns", "key_id", "wrapped_dev", "extra", "created"}, cols["deks"])
        self.assertLessEqual({"ns", "key", "val", "blob", "size", "ts", "dev", "prev_ts",
                              "prev_dev", "deleted", "seq"}, cols["kv"])
        self.assertLessEqual({"device_id", "last_seq"}, cols["peers"])
        self.assertLessEqual({"ns", "key", "copy_key", "ts", "dev"}, cols["conflicts"])
        meta = dict(self.sql("SELECT k, v FROM meta"))
        self.assertEqual(str(meta["schema"]), "1")
        self.assertIn("tombstone_horizon_seq", meta)

    def test_device_id_random_not_mac_and_differs_per_home(self):
        """F13: device_id zufällig, nie die MAC."""
        s = self.open()
        dev1 = s.status()["device_id"]
        mac = uuid.getnode()
        self.assertNotIn(f"{mac:012x}", dev1.lower().replace(":", "").replace("-", ""))
        self.assertNotIn(str(mac), dev1)
        self.use_home(self.tmp / "home2")
        dev2 = self.open().status()["device_id"]
        self.assertNotEqual(dev1, dev2)

    def test_seq_strictly_increases_for_set_update_delete(self):
        """§4: jede Änderung (auch Tombstone) bekommt meta.seq + 1."""
        ns = self.ns()
        ns.set("a", b"1")
        ns.set("b", b"1")
        ns.update("a", lambda old: old + b"2")
        ns.delete("b")
        seqs = sorted(r[0] for r in self.sql("SELECT seq FROM kv"))
        self.assertEqual(seqs, [3, 4])           # a: 3 (update), b: 4 (tombstone)
        self.assertEqual(int(self.sql("SELECT v FROM meta WHERE k='seq'")[0][0]), 4)

    def test_prev_is_ts_dev_of_replaced_version(self):
        self.fix_clock()
        ns = self.ns()
        ns.set("k", b"1")
        (ts1, dev1), = self.sql("SELECT ts, dev FROM kv WHERE key='k'")
        self.assertEqual(ts1, int(self.now * 1000))           # E31: Wanduhr in ms
        self.advance(1.5)
        ns.set("k", b"2")
        ts2, dev2, pts, pdev = self.sql("SELECT ts, dev, prev_ts, prev_dev FROM kv WHERE key='k'")[0]
        self.assertEqual((pts, pdev), (ts1, dev1))
        self.assertEqual(ts2, ts1 + 1500)

    def test_namespace_gets_own_dek_with_random_key_id(self):
        """E16: ein DEK je Namensraum, erster Zugriff erzeugt ihn, key_id 8 Byte."""
        s = self.open()
        s.namespace("a").set("k", b"1")
        s.namespace("b").set("k", b"1")
        rows = self.sql("SELECT ns, key_id FROM deks ORDER BY ns")
        self.assertEqual([r[0] for r in rows], ["a", "b"])
        self.assertEqual([len(r[1]) for r in rows], [8, 8])
        self.assertNotEqual(rows[0][1], rows[1][1])


class ApiTest(DataCase):

    def test_get_set_roundtrip_bytes(self):
        ns = self.ns()
        self.assertIsNone(ns.get("missing"))
        for v in (b"", b"\x00\xff", "üñí".encode()):
            ns.set("k", v)
            self.assertEqual(ns.get("k"), v)

    def test_values_survive_a_new_process(self):
        self.ns().set("k", b"persist")
        self.open().close()
        proc = self.child("from toolboxv2 import tb_data\n"
                          "print(tb_data.open_store(ARGS[0]).namespace('t').get('k').decode())", APP)
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertEqual(proc.stdout.strip().splitlines()[-1], "persist")

    def test_delete_writes_tombstone_get_none_exists_false(self):
        """E27: delete = Tombstone; False, wenn nicht da."""
        ns = self.ns()
        ns.set("k", b"v")
        self.assertTrue(ns.delete("k"))
        self.assertIsNone(ns.get("k"))
        self.assertFalse(ns.exists("k"))
        self.assertFalse(ns.delete("k"))
        self.assertFalse(ns.delete("never"))
        rows = self.sql("SELECT deleted, val, blob FROM kv WHERE key='k'")
        self.assertEqual(rows, [(1, None, None)])

    def test_set_after_delete_revives(self):
        ns = self.ns()
        ns.set("k", b"1")
        ns.delete("k")
        ns.set("k", b"2")
        self.assertEqual(ns.get("k"), b"2")
        self.assertTrue(ns.exists("k"))

    def test_list_prefix_sorted_without_tombstones(self):
        """Gruppen/Untergruppen = Präfix."""
        ns = self.ns()
        for k in ("USER::u2::b", "USER::u1::a", "USER::u1::c", "OTHER::x", "USER::u1::gone"):
            ns.set(k, b"1")
        ns.delete("USER::u1::gone")
        self.assertEqual(ns.list("USER::u1::"), ["USER::u1::a", "USER::u1::c"])
        self.assertEqual(ns.list("USER::"), ["USER::u1::a", "USER::u1::c", "USER::u2::b"])
        self.assertEqual(ns.list(), ["OTHER::x", "USER::u1::a", "USER::u1::c", "USER::u2::b"])
        self.assertEqual(ns.list("NOPE"), [])

    def test_list_prefix_is_literal_not_like_pattern(self):
        ns = self.ns()
        ns.set("a%b", b"1")
        ns.set("axb", b"1")
        ns.set("a_c", b"1")
        self.assertEqual(ns.list("a%"), ["a%b"])
        self.assertEqual(ns.list("a_"), ["a_c"])

    def test_namespaces_are_separate(self):
        s = self.open()
        s.namespace("a").set("k", b"A")
        s.namespace("b").set("k", b"B")
        self.assertEqual(s.namespace("a").get("k"), b"A")
        self.assertEqual(s.namespace("b").get("k"), b"B")
        self.assertEqual(s.namespace("c").list(), [])

    def test_namespace_name_rule(self):
        """§3: name = [a-z0-9_.-]+. P: sonst ValueError."""
        s = self.open()
        for good in ("cloudm.auth", "fh.mymod-sub.data", "a_1"):
            s.namespace(good)
        for bad in ("", "CloudM", "a b", "a/b", "ä"):
            with self.assertRaises(ValueError, msg=bad):
                s.namespace(bad)

    def test_key_length_limit_1024_bytes(self):
        """§3: Keys ≤ 1024 Byte UTF-8. P: länger → ValueError."""
        ns = self.ns()
        ok = "ä" * 512                       # 1024 Byte
        ns.set(ok, b"1")
        self.assertEqual(ns.get(ok), b"1")
        with self.assertRaises(ValueError):
            ns.set(ok + "x", b"1")

    def test_set_rejects_non_bytes(self):
        """E22: der Kern speichert nur bytes. P: sonst TypeError."""
        with self.assertRaises(TypeError):
            self.ns().set("k", "text")

    def test_update_runs_fn_with_old_value_and_none_deletes(self):
        ns = self.ns()
        seen = []

        def fn(old):
            seen.append(old)
            return (old or b"") + b"x"
        self.assertEqual(ns.update("k", fn), b"x")
        self.assertEqual(ns.update("k", fn), b"xx")
        self.assertEqual(seen, [None, b"x"])
        self.assertIsNone(ns.update("k", lambda old: None))
        self.assertIsNone(ns.get("k"))
        self.assertEqual(self.sql("SELECT deleted FROM kv WHERE key='k'"), [(1,)])

    def test_update_fn_error_leaves_value_unchanged(self):
        ns = self.ns()
        ns.set("k", b"1")
        seq = self.open().status()["seq"]

        def boom(old):
            raise RuntimeError("fn failed")
        with self.assertRaises(RuntimeError):
            ns.update("k", boom)
        self.assertEqual(ns.get("k"), b"1")
        self.assertEqual(self.open().status()["seq"], seq)
        ns.set("k2", b"still writable")              # transaction was rolled back, lock free
        self.assertEqual(ns.get("k2"), b"still writable")

    def test_json_helpers(self):
        """E22: UTF-8-JSON über die Bytes-Aufrufe."""
        ns = self.ns()
        value = {"a": [1, 2], "ü": "✓", "n": None}
        ns.set_json("j", value)
        self.assertEqual(ns.get_json("j"), value)
        self.assertEqual(json.loads(ns.get("j").decode("utf-8")), value)
        self.assertIsNone(ns.get_json("missing"))
        self.assertEqual(ns.update_json("n", lambda v: (v or 0) + 1), 1)
        self.assertEqual(ns.update_json("n", lambda v: v + 1), 2)
        self.assertEqual(ns.get_json("n"), 2)

    def test_get_json_does_not_eval_or_unpickle(self):
        """E22: kein pickle, kein eval: Python-Literal ist kein JSON."""
        ns = self.ns()
        ns.set("j", b"{'a': 1}")
        with self.assertRaises(ValueError):
            ns.get_json("j")


class ThreadTest(DataCase):

    def test_threads_update_without_loss(self):
        """§3: Thread-sicher, eine Verbindung je Thread; 4 × 100 update_json = 400."""
        ns = self.ns()
        errors = []

        def work():
            try:
                for _ in range(100):
                    ns.update_json("n", lambda v: (v or 0) + 1)
            except Exception as e:  # collected, asserted below
                errors.append(e)
        ts = [threading.Thread(target=work) for _ in range(4)]
        for t in ts:
            t.start()
        for t in ts:
            t.join(60)
        self.assertEqual(errors, [])
        self.assertEqual(ns.get_json("n"), 400)

    def test_store_usable_in_thread_it_was_not_opened_in(self):
        ns = self.ns()
        ns.set("k", b"main")
        out = {}
        t = threading.Thread(target=lambda: out.update(v=ns.get("k")))
        t.start()
        t.join(10)
        self.assertEqual(out["v"], b"main")


if __name__ == "__main__":
    unittest.main()
