"""Tests for toolboxv2.utils.extras.blobs — BlobFile, thin adapter on tb_data (P9, E34).

BlobStorage, CryptoLayer, WatchManager, the MinIO/offline modes and read/write_pickle are gone
with tb_data Phase 9; their tests went with them. BlobFile keeps its file-like API.
"""

import unittest
import uuid

from toolboxv2.utils.extras.blobs import BlobFile


# ===========================================================================
# 5) BlobFile._path_splitter
# ===========================================================================

class TestPathSplitter(unittest.TestCase):
    def test_simple(self):
        bid, folder, datei = BlobFile._path_splitter("abc123/file.txt")
        self.assertEqual(bid, "abc123")
        self.assertEqual(folder, "")
        self.assertEqual(datei, "file.txt")

    def test_with_folder(self):
        bid, folder, datei = BlobFile._path_splitter("abc123/sub/file.txt")
        self.assertEqual(bid, "abc123")
        self.assertEqual(folder, "sub")
        self.assertEqual(datei, "file.txt")

    def test_nested_folders(self):
        bid, folder, datei = BlobFile._path_splitter("abc123/a/b/c/file.txt")
        self.assertEqual(bid, "abc123")
        self.assertEqual(folder, "a|b|c")
        self.assertEqual(datei, "file.txt")

    def test_no_file_raises(self):
        with self.assertRaises(ValueError):
            BlobFile._path_splitter("abc123")

    def test_empty_raises(self):
        with self.assertRaises(ValueError):
            BlobFile._path_splitter("")


# ===========================================================================
# BlobFile read/write on tb_data (real store in this worker's TB_HOME)
# ===========================================================================

class TestBlobFile(unittest.TestCase):
    def setUp(self):
        self.blob = f"t{uuid.uuid4().hex[:12]}"   # own blob (namespace) per test

    def p(self, path):
        return f"{self.blob}/{path}"

    def test_write_and_read_text(self):
        with BlobFile(self.p("file.txt"), "w") as f:
            f.write("hello world")
        with BlobFile(self.p("file.txt"), "r") as f:
            self.assertEqual(f.read(), b"hello world")

    def test_write_and_read_json(self):
        payload = {"key": "value", "num": 42}
        with BlobFile(self.p("data.json"), "w") as f:
            f.write_json(payload)
        with BlobFile(self.p("data.json"), "r") as f:
            self.assertEqual(f.read_json(), payload)

    def test_subfolder(self):
        with BlobFile(self.p("sub/deep.txt"), "w") as f:
            f.write("nested")
        with BlobFile(self.p("sub/deep.txt"), "r") as f:
            self.assertEqual(f.read(), b"nested")

    def test_exists(self):
        self.assertFalse(BlobFile(self.p("check.txt"), "r").exists())
        with BlobFile(self.p("check.txt"), "w") as f:
            f.write("exists now")
        self.assertTrue(BlobFile(self.p("check.txt"), "r").exists())

    def test_write_mode_required(self):
        with BlobFile(self.p("ro.txt"), "r") as f:
            with self.assertRaises(OSError):
                f.write("nope")

    def test_read_mode_required(self):
        with BlobFile(self.p("wo.txt"), "w") as f:
            with self.assertRaises(OSError):
                f.read()

    def test_read_empty_json_returns_dict(self):
        with BlobFile(self.p("empty.json"), "r") as f:
            self.assertEqual(f.read_json(), {})

    def test_custom_key(self):
        from toolboxv2.utils.security.cryp import Code
        key = Code.generate_symmetric_key()
        with BlobFile(self.p("secret.txt"), "w", key=key) as f:
            f.write("top secret")
        with BlobFile(self.p("secret.txt"), "r", key=key) as f:
            self.assertEqual(f.read(), b"top secret")
        with self.assertRaises(ValueError):
            with BlobFile(self.p("secret.txt"), "r", key=Code.generate_symmetric_key()):
                pass


if __name__ == "__main__":
    unittest.main()
