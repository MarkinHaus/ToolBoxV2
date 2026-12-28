"""Phase 10, Paket A (specs.md §19.4): Grenzen, die erst die Messung im Betrieb gezeigt hat.

L1 Verbindungen beendeter Threads bleiben nicht offen.
L2 Lesen und Export, während ein großer Wert ersetzt wird.
L3 Lesen großer Werte ist linear.
L4 Präfix-Suche läuft über den Index und findet dasselbe wie str.startswith.
L5 Ein großer set hält die Schreibsperre nicht, während er die Datei schreibt.
L6 Eine noch offene alte Datei (Windows) macht einen gelungenen Schreibvorgang nicht zum Fehler.

Doubles: nur Reihenfolge (ein Schreiber genau zwischen zwei Schritten) und das
Windows-Verhalten von unlink (Prozessgrenze, Regel 2).
"""
import io
import os
import sqlite3
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

from ._helpers import DataCase

KB = 1024


class LimitCase(DataCase):
    manifest_db = {"inline_max_kb": 4, "chunk_kb": 4, "busy_timeout_s": 1}

    def files(self):
        return sorted(p.name for p in self.blobs_dir().iterdir())

    def used(self):
        return sorted(r[0] for r in self.sql("SELECT blob FROM kv WHERE blob IS NOT NULL"))

    def before_open(self, action):
        """Run `action` once, after the row was read and before its blob file is opened."""
        from toolboxv2.tb_data import blobs
        real, todo = blobs.BlobReader, [action]

        def reader(*a):
            if todo:
                todo.pop()()
            return real(*a)
        p = mock.patch.object(blobs, "BlobReader", reader)
        p.start()
        self.addCleanup(p.stop)


class ThreadConnectionTest(LimitCase):

    @unittest.skipUnless(os.path.isdir("/proc/self/fd"), "counts open files via /proc")
    def test_ended_threads_leave_no_open_files(self):
        ns = self.ns()
        ns.set("k", b"v")
        before = len(os.listdir("/proc/self/fd"))
        got = []
        for _ in range(50):
            t = threading.Thread(target=lambda: got.append(ns.get("k")))
            t.start()
            t.join(10)
        self.assertEqual(got, [b"v"] * 50)
        self.assertLess(len(os.listdir("/proc/self/fd")) - before, 10)

    def test_close_closes_connections_of_running_threads(self):
        store, ns = self.open(), self.ns()
        ns.set("k", b"v")
        ready, go, err = threading.Event(), threading.Event(), []

        def work():
            ns.get("k")
            ready.set()
            go.wait(10)
            try:
                ns.get("k")
            except sqlite3.ProgrammingError as e:
                err.append(str(e))
        t = threading.Thread(target=work)
        t.start()
        self.assertTrue(ready.wait(10))
        store.close()
        go.set()
        t.join(10)
        self.assertEqual(len(err), 1)


class ReplacedWhileReadingTest(LimitCase):

    def setUp(self):
        super().setUp()
        self.old, self.new = os.urandom(20 * KB), os.urandom(30 * KB)
        self.ns().set("k", self.old)

    def test_get_returns_the_new_value(self):
        self.before_open(lambda: self.ns().set("k", self.new))
        self.assertEqual(self.ns().get("k"), self.new)

    def test_open_reader_returns_the_new_value_and_size(self):
        self.before_open(lambda: self.ns().set("k", self.new))
        with self.ns().open_reader("k") as r:
            self.assertEqual((r.size, r.read()), (len(self.new), self.new))

    def test_replaced_by_small_value(self):
        self.before_open(lambda: self.ns().set("k", b"small"))
        self.assertEqual(self.ns().get("k"), b"small")

    def test_deleted_meanwhile_is_none(self):
        self.before_open(lambda: self.ns().delete("k"))
        self.assertIsNone(self.ns().get("k"))

    def test_lost_file_is_still_an_error(self):
        (self.blobs_dir() / self.used()[0]).unlink()
        with self.assertRaisesRegex(self.tbd.IntegrityError, "missing"):
            self.ns().get("k")
        with self.assertRaisesRegex(self.tbd.IntegrityError, "missing"):
            self.open().export(io.BytesIO())


class ExportWhileWritingTest(LimitCase):

    def export_during(self, change):
        """Export; `change` runs after the snapshot was taken, before the first row."""
        from toolboxv2.tb_data import package
        real, todo = package._open_row, [change]

        def open_row(*a):
            if todo:
                t = threading.Thread(target=todo.pop())    # own connection, like a request
                t.start()
                t.join(10)
            return real(*a)
        out = io.BytesIO()
        with mock.patch.object(package, "_open_row", open_row):
            info = self.open().export(out)
        out.seek(0)
        return out, info

    def imported(self, out, info):
        self.use_home(self.tmp / "b")
        self.write_manifest(self.manifest_db)
        store = self.open()
        store.import_(out, info.package_key)
        return store.namespace("t")

    def test_replaced_blob_is_exported_in_its_current_version(self):
        a, b, new = os.urandom(20 * KB), os.urandom(9 * KB), os.urandom(30 * KB)
        ns = self.ns()
        ns.set("a", a)
        ns.set("b", b)
        out, info = self.export_during(lambda: ns.set("a", new))
        self.assertEqual(info.count, 2)
        delta = io.BytesIO()
        info2 = self.open().export(delta, since=info.until_seq)
        delta.seek(0)
        other = self.imported(out, info)
        self.assertEqual((other.get("a"), other.get("b")), (new, b))
        rep = other.store.import_(delta, info2.package_key)     # the next delta: no conflict
        self.assertEqual((rep.taken, rep.unchanged, rep.conflicts), (0, 1, 0))

    def test_blob_deleted_meanwhile_is_exported_as_deleted(self):
        ns = self.ns()
        ns.set("a", os.urandom(20 * KB))
        ns.set("b", b"x")
        other = self.imported(*self.export_during(lambda: ns.delete("a")))
        self.assertEqual(other.list(), ["b"])


class LinearReadTest(LimitCase):

    def test_any_piece_size_gives_the_value(self):
        data = os.urandom(20 * KB + 1)
        self.ns().set("k", data)
        for n in (1, 100, 4 * KB - 1, 4 * KB, 4 * KB + 1, 9 * KB, 50 * KB):
            with self.ns().open_reader("k") as r:
                parts = list(iter(lambda: r.read(n), b""))      # noqa: B023
            self.assertEqual(b"".join(parts), data, n)
            self.assertTrue(all(len(p) == n for p in parts[:-1]), n)
        with self.ns().open_reader("k") as r:
            self.assertEqual((r.read(0), r.read(5), r.read(), r.read()),
                             (b"", data[:5], data[5:], b""))

    def test_get_does_not_copy_the_rest_for_every_chunk(self):
        """32 MiB in 8192 chunks: linear < 1 s, before (quadratic) 128 GiB of copies."""
        data = os.urandom(32 * KB * KB)
        self.ns().set("k", data)
        t = time.perf_counter()
        self.assertEqual(self.ns().get("k"), data)
        self.assertLess(time.perf_counter() - t, 8)


class PrefixTest(LimitCase):
    KEYS = ["", "a", "A::1", "A::2", "A:", "A;", "AB", "a%b", "a_b", "é1", "ê", "x\ud7ff1", "x\ue000",
            "x\U0010ffff", "x\U0010ffffy", "y", "\U0010ffff", "\U0010ffff2", "😀a", "😁"]

    def test_same_result_as_startswith(self):
        ns = self.ns()
        for k in self.KEYS:
            ns.set(k, b"v")
        self.ns("t2").set("A::9", b"other namespace")
        for prefix in self.KEYS + ["x", "A::", "é", "😀", "nothing"]:
            want = sorted((k for k in self.KEYS if k.startswith(prefix)), key=str.encode)
            self.assertEqual(ns.list(prefix), want, ascii(prefix))

    def test_uses_the_key_index(self):
        from toolboxv2.tb_data.store import key_range
        self.ns().set("k", b"v")
        where, args = key_range("USER::")
        plan = self.sql(f"EXPLAIN QUERY PLAN SELECT key FROM kv WHERE ns=? AND deleted=0 AND "
                        f"{where} ORDER BY key", ["t", *args])
        self.assertEqual(len(plan), 1, plan)                     # no extra sort step
        self.assertIn("(ns=? AND key>? AND key<?)", plan[0][3])


class LargeWriteTest(LimitCase):

    def test_set_does_not_hold_the_lock_while_writing_the_file(self):
        from toolboxv2.tb_data import blobs
        ns, real, free = self.ns(), blobs.BlobWriter.finish, []
        ns.set("k", b"v")

        def finish(w):
            con = sqlite3.connect(str(self.db_path()), timeout=0, isolation_level=None)
            try:
                con.execute("BEGIN IMMEDIATE")                   # "database is locked" before
                con.execute("ROLLBACK")
                free.append(True)
            finally:
                con.close()
            return real(w)
        data = os.urandom(20 * KB)
        with mock.patch.object(blobs.BlobWriter, "finish", finish):
            ns.set("big", data)
        self.assertEqual(free, [True])
        self.assertEqual(ns.get("big"), data)

    def test_store_busy_leaves_no_file(self):
        ns = self.ns()
        ns.set("k", b"v")
        w = ns.open_writer("big")
        w.write(os.urandom(20 * KB))
        con = sqlite3.connect(str(self.db_path()), isolation_level=None)
        self.addCleanup(con.close)
        con.execute("BEGIN IMMEDIATE")
        with self.assertRaises(self.tbd.StoreBusy):
            w.close()
        con.execute("ROLLBACK")
        self.assertEqual(self.files(), [])
        self.assertIsNone(ns.get("big"))

    def test_error_after_commit_keeps_the_saved_file(self):
        ns, data, store = self.ns(), os.urandom(20 * KB), self.open()
        ns.set("k", b"v")
        w = ns.open_writer("big")
        w.write(data)
        store._cleaned -= 90_000                                  # the daily clean-up is due
        with mock.patch.object(store, "cleanup_tombstones", side_effect=self.tbd.StoreBusy("x")):
            with self.assertRaises(self.tbd.StoreBusy):
                w.close()
        self.assertEqual(ns.get("big"), data)

    def test_status_fix_keeps_a_running_writer(self):
        ns, data = self.ns(), os.urandom(20 * KB)
        with ns.open_writer("big") as w:
            w.write(data)
            self.assertEqual(self.open().status(fix=True)["removed"], [])
        self.assertEqual(ns.get("big"), data)

    def test_status_fix_removes_an_old_tmp(self):
        self.ns().set("k", b"v")
        p = self.blobs_dir() / "left-over.tmp"
        p.write_bytes(b"x")
        os.utime(p, (time.time() - 7200,) * 2)
        self.assertEqual(self.open().status(fix=True)["removed"], [p.name])


class FileStillOpenTest(LimitCase):
    """Windows: a file that is open somewhere cannot be deleted (PermissionError)."""

    def test_replace_succeeds_and_file_goes_with_a_later_write(self):
        ns, new = self.ns(), os.urandom(30 * KB)
        ns.set("k", os.urandom(20 * KB))
        old = self.used()[0]
        real, locked = Path.unlink, [True]

        def unlink(p, *a, **kw):
            if locked and p.name == old:
                raise PermissionError(13, "used by another process", str(p))
            return real(p, *a, **kw)
        with mock.patch.object(Path, "unlink", unlink):
            ns.set("k", new)                                      # raised after COMMIT before
            self.assertEqual(ns.get("k"), new)
            self.assertEqual(self.open().status(fix=True)["removed"], [])
            self.assertIn(old, self.files())
            locked.clear()
            ns.set("other", b"v")
        self.assertEqual(self.files(), self.used())
