"""specs.md §5.2 (E14, E23, E24): große Werte als verschlüsselte Datei in Stücken, Streaming.

P (Stückformat, Byte-Reihenfolge big-endian): Kopf `0x02 | flags | key_id (8) | chunk_size (4)`,
dann je Stück `len (4) | nonce (12) | GCM(stück)`, `len` = Länge des GCM-Chiffrats inkl. Tag.
"""
import hashlib
import os
import re
import struct
import tracemalloc
import unittest

from ._helpers import DataCase

KB = 1024
UUID4 = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$")


def parse_blob(data: bytes):
    """-> (header dict, [(len, nonce, ct)]) following §5.2."""
    head = {"version": data[0], "flags": data[1], "key_id": data[2:10],
            "chunk_size": struct.unpack(">I", data[10:14])[0]}
    pos, chunks = 14, []
    while pos < len(data):
        n = struct.unpack(">I", data[pos:pos + 4])[0]
        chunks.append((n, data[pos + 4:pos + 16], data[pos + 16:pos + 16 + n]))
        pos += 16 + n
    return head, chunks


def build_blob(data: bytes, chunks) -> bytes:
    out = data[:14]
    for n, nonce, ct in chunks:
        out += struct.pack(">I", n) + nonce + ct
    return out


class BlobCase(DataCase):
    manifest_db = {"inline_max_kb": 4, "chunk_kb": 4}

    def blob_files(self):
        return sorted(p for p in self.blobs_dir().iterdir() if p.is_file())

    def row(self, key):
        return self.sql("SELECT val, blob, size FROM kv WHERE key=?", (key,))[0]


class LargeValueTest(BlobCase):

    def test_small_stays_inline_large_goes_to_random_file(self):
        """E23: ≤ inline_max in der Zeile, darüber Datei blobs/<uuid4> (verrät keinen Key)."""
        ns = self.ns()
        ns.set("small", os.urandom(4 * KB))
        val, blob, size = self.row("small")
        self.assertIsNotNone(val)
        self.assertIsNone(blob)
        self.assertEqual(self.blob_files(), [])
        big = os.urandom(20 * KB + 1)
        ns.set("USER::alice::video", big)
        val, blob, size = self.row("USER::alice::video")
        self.assertIsNone(val)
        self.assertRegex(blob, UUID4)
        self.assertEqual(size, len(big))
        self.assertEqual([p.name for p in self.blob_files()], [blob])
        self.assertEqual(ns.get("USER::alice::video"), big)

    def test_file_format_and_chunk_count(self):
        """§5.2 Kopf + Stücke zu chunk_kb; kein Klartext in der Datei."""
        big = os.urandom(20 * KB + 1)
        self.ns().set("k", big)
        data = self.blob_files()[0].read_bytes()
        self.assertNotIn(big[:64], data)
        head, chunks = parse_blob(data)
        self.assertEqual(head["version"], 0x02)
        self.assertEqual(head["chunk_size"], 4 * KB)
        self.assertEqual(head["key_id"], self.sql("SELECT key_id FROM deks WHERE ns='t'")[0][0])
        self.assertEqual(len(chunks), 6)                         # 5 × 4 KiB + 1 Byte
        self.assertEqual([c[0] for c in chunks], [4 * KB + 16] * 5 + [1 + 16])
        self.assertEqual(len({c[1] for c in chunks}), 6)         # own nonce per chunk

    def test_manifest_values_are_used(self):
        """§11: inline_max_kb und chunk_kb kommen aus dem Manifest."""
        self.write_manifest({"inline_max_kb": 8, "chunk_kb": 2})
        ns = self.ns("m")
        ns.set("a", os.urandom(8 * KB))
        self.assertEqual(self.blob_files(), [])
        ns.set("b", os.urandom(8 * KB + 1))
        head, chunks = parse_blob(self.blob_files()[0].read_bytes())
        self.assertEqual(head["chunk_size"], 2 * KB)
        self.assertEqual(len(chunks), 5)


class TamperBlobTest(BlobCase):

    def setUp(self):
        super().setUp()
        self.big = os.urandom(20 * KB + 1)
        self.ns().set("k", self.big)
        self.open().close()
        self.path = self.blob_files()[0]
        self.data = self.path.read_bytes()
        self.head, self.chunks = parse_blob(self.data)

    def assert_broken(self, data: bytes):
        self.path.write_bytes(data)
        with self.assertRaises(self.tbd.IntegrityError):
            self.ns().get("k")
        with self.assertRaises(self.tbd.IntegrityError):
            with self.ns().open_reader("k") as r:
                while r.read(64 * KB):
                    pass

    def test_parser_matches_file(self):
        self.assertEqual(build_blob(self.data, self.chunks), self.data)
        self.assertEqual(self.ns().get("k"), self.big)

    def test_swapped_chunks_fail(self):
        c = list(self.chunks)
        c[1], c[2] = c[2], c[1]
        self.assert_broken(build_blob(self.data, c))

    def test_dropped_chunk_fails(self):
        self.assert_broken(build_blob(self.data, self.chunks[:2] + self.chunks[3:]))

    def test_cut_off_end_fails(self):
        """Abschneiden nach einem ganzen Stück: das Bit `last` fehlt."""
        self.assert_broken(build_blob(self.data, self.chunks[:-1]))

    def test_flipped_byte_fails(self):
        d = bytearray(self.data)
        d[len(d) // 2] ^= 0x01
        self.assert_broken(bytes(d))

    def test_blob_file_of_other_key_fails(self):
        """Datei auf einen anderen Key umgehängt → IntegrityError (AAD enthält den Key)."""
        ns = self.ns()
        ns.set("other", os.urandom(20 * KB + 1))
        self.open().close()
        mine = self.sql("SELECT blob FROM kv WHERE key='k'")[0][0]
        self.sql_write("UPDATE kv SET blob=? WHERE key='other'", (mine,))
        with self.assertRaises(self.tbd.IntegrityError):
            self.ns().get("other")


class CleanupTest(BlobCase):

    def test_old_file_removed_after_overwrite_delete_and_shrink(self):
        ns = self.ns()
        ns.set("k", os.urandom(20 * KB))
        f1 = self.blob_files()
        ns.set("k", os.urandom(30 * KB))
        f2 = self.blob_files()
        self.assertEqual(len(f2), 1)
        self.assertNotEqual(f1, f2)
        ns.set("k", b"small now")
        self.assertEqual(self.blob_files(), [])
        ns.set("k", os.urandom(20 * KB))
        ns.delete("k")
        self.assertEqual(self.blob_files(), [])
        self.assertEqual([p for p in self.blobs_dir().iterdir()], [], "no .tmp left over")

    def test_update_to_large_value(self):
        ns = self.ns()
        ns.set("k", b"a")
        ns.update("k", lambda old: old * (30 * KB))
        self.assertEqual(ns.get("k"), b"a" * (30 * KB))


class StreamTest(BlobCase):
    manifest_db = {"inline_max_kb": 64, "chunk_kb": 256}

    def test_writer_and_reader_do_not_hold_the_value_in_ram(self):
        """E24: 32 MiB in 64-KiB-Stücken schreiben und lesen; Python-RAM-Spitze < 4 MiB."""
        ns = self.ns()
        piece = 64 * KB
        total = 32 * 1024 * KB
        h_in = hashlib.sha256()
        tracemalloc.start()
        try:
            tracemalloc.reset_peak()
            with ns.open_writer("big", size=total) as w:
                seed = os.urandom(piece)
                for i in range(total // piece):
                    chunk = bytes([i % 256]) + seed[1:]
                    h_in.update(chunk)
                    w.write(chunk)
            _, peak_write = tracemalloc.get_traced_memory()
            tracemalloc.reset_peak()
            h_out = hashlib.sha256()
            n = 0
            with ns.open_reader("big") as r:
                while True:
                    b = r.read(piece)
                    if not b:
                        break
                    n += len(b)
                    h_out.update(b)
            _, peak_read = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        self.assertEqual(n, total)
        self.assertEqual(h_out.hexdigest(), h_in.hexdigest())
        self.assertLess(peak_write, 4 * 1024 * KB, f"write peak {peak_write}")
        self.assertLess(peak_read, 4 * 1024 * KB, f"read peak {peak_read}")
        self.assertEqual(self.row("big")[2], total)

    def test_writer_commits_only_on_close(self):
        """P: der Wert wird erst beim Schließen des Writers sichtbar (eine Transaktion)."""
        ns = self.ns()
        ns.set("k", b"old")
        w = ns.open_writer("k")
        w.write(os.urandom(200 * KB))
        self.assertEqual(ns.get("k"), b"old")
        w.close()
        self.assertEqual(len(ns.get("k")), 200 * KB)

    def test_reader_on_inline_value_and_missing_key(self):
        ns = self.ns()
        ns.set("s", b"short")
        with ns.open_reader("s") as r:
            self.assertEqual(r.read(), b"short")
        with self.assertRaises(KeyError):
            ns.open_reader("missing")


if __name__ == "__main__":
    unittest.main()
