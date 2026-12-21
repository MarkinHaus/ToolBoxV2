"""Phase 8 (eigene Validierung, Owner 2026-12-21): Security-Funde S1-S4, specs.md §18.

S1  Paket: Manifest und jede Zeile r/<seq>.json tragen einen HMAC (`mac`) mit dem Paket-Key,
    Blobs ihr sha256 in der Zeile, das Manifest die Zeilenzahl. Wer das Paket unterwegs
    ändert, ohne den Key zu kennen, bekommt PackageError und schreibt nichts Falsches.
S2  Eingehende DEK mit vorhandener key_id, aber anderem Inhalt -> PackageError.
S3  Zeile ohne ihren Blob (oder Blob ohne Zeile) -> PackageError statt stillem Verlust.
S4  tb_data.key mit fehlenden Feldern -> DeviceKeyError mit Behebung, kein roher KeyError.

Die eingefrorenen Tests (§17) bleiben unverändert; diese Datei ergänzt sie.
"""
import base64
import hashlib
import hmac
import io
import json
import os
import tarfile

from ._helpers import DataCase
from .test_package import TwoDevices


def canon(d: dict) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


def read_members(data: bytes):
    with tarfile.open(fileobj=io.BytesIO(data), mode="r|") as t:
        return [(m.name, t.extractfile(m).read()) for m in t]


def write_members(members) -> bytes:
    out = io.BytesIO()
    with tarfile.open(fileobj=out, mode="w|") as t:
        for name, body in members:
            info = tarfile.TarInfo(name)
            info.size = len(body)
            t.addfile(info, io.BytesIO(body))
    return out.getvalue()


def reseal(members, package_key: str):
    """What a peer WITH the package key can do (specs §18 S1 format)."""
    raw = base64.urlsafe_b64decode(package_key[5:] + "=")
    mk = hmac.new(raw, b"tbd1-mac", hashlib.sha256).digest()
    out = []
    man_digest = None
    for name, body in members:
        d = json.loads(body) if name.endswith(".json") else None
        if name == "manifest.json":
            d.pop("mac", None)
            man_digest = hashlib.sha256(canon(d)).digest()
            d["mac"] = hmac.new(mk, b"tbd1-man\0" + canon(d), hashlib.sha256).hexdigest()
            body = json.dumps(d).encode()
        elif name.startswith("r/"):
            d.pop("mac", None)
            d["mac"] = hmac.new(mk, b"tbd1-row\0" + name.encode() + b"\0" + man_digest + b"\0"
                                + canon(d), hashlib.sha256).hexdigest()
            body = json.dumps(d).encode()
        out.append((name, body))
    return out


class SealTest(TwoDevices):
    """S1: tampering without the key is detected before anything wrong is written."""

    def setUp(self):
        super().setUp()
        self.a.namespace("x").set("k", b"wichtig")
        self.data, self.info = self.to_b()
        self.assertEqual(self.b.namespace("x").get("k"), b"wichtig")
        self.tick()
        self.a.namespace("x").set("k", b"neu")
        self.data, self.info = self.export(since=self.b.peer_since(self.a.status()["device_id"]))

    def import_b(self, data):
        return self.b.import_(io.BytesIO(data), self.info.package_key)

    def edit(self, fn):
        return write_members([fn(n, b) for n, b in read_members(self.data)])

    def test_untouched_repack_imports(self):
        """Gegenprobe: neu verpackt, aber unverändert -> wird übernommen."""
        self.import_b(write_members(read_members(self.data)))
        self.assertEqual(self.b.namespace("x").get("k"), b"neu")

    def test_row_turned_into_tombstone_rejected(self):
        def f(n, b):
            if n.startswith("r/"):
                d = json.loads(b)
                d.update(val=None, deleted=1)
                b = json.dumps(d).encode()
            return n, b
        with self.assertRaises(self.tbd.PackageError):
            self.import_b(self.edit(f))
        self.assertEqual(self.b.namespace("x").get("k"), b"wichtig")

    def test_row_ts_raised_rejected(self):
        def f(n, b):
            if n.startswith("r/"):
                d = json.loads(b)
                d["ts"] += 10 ** 9
                b = json.dumps(d).encode()
            return n, b
        with self.assertRaises(self.tbd.PackageError):
            self.import_b(self.edit(f))
        self.assertEqual(self.b.namespace("x").get("k"), b"wichtig")

    def test_manifest_changed_rejected_peers_untouched(self):
        dev_a = self.a.status()["device_id"]
        before = self.b.peer_since(dev_a)

        def f(n, b):
            if n == "manifest.json":
                d = json.loads(b)
                d["until_seq"] += 1000
                b = json.dumps(d).encode()
            return n, b
        with self.assertRaises(self.tbd.PackageError):
            self.import_b(self.edit(f))
        self.assertEqual(self.b.peer_since(dev_a), before)
        self.assertEqual(self.b.namespace("x").get("k"), b"wichtig")

    def test_row_dropped_rejected(self):
        self.tick()
        self.a.namespace("x").set("k2", b"zwei")
        self.data, self.info = self.export(since=self.b.peer_since(self.a.status()["device_id"]))
        rows = [n for n, _ in read_members(self.data) if n.startswith("r/")]
        self.assertEqual(len(rows), 2)
        with self.assertRaises(self.tbd.PackageError):
            self.import_b(write_members([(n, b) for n, b in read_members(self.data)
                                         if n != rows[-1]]))

    def test_rows_of_other_package_rejected(self):
        """A row moved from another package (same key known to nobody else) does not fit."""
        other = read_members(self.export()[0])
        mine = read_members(self.data)
        mixed = [mine[0]] + [m for m in other if m[0].startswith("r/")]
        with self.assertRaises(self.tbd.PackageError):
            self.import_b(write_members(mixed))
        self.assertEqual(self.b.namespace("x").get("k"), b"wichtig")


class BlobSealTest(TwoDevices):

    def test_blob_swapped_for_older_version_rejected(self):
        ns = self.a.namespace("t")
        ns.set("big", b"A" * (64 * 1024) + os.urandom(64 * 1024))
        old = dict(read_members(self.export()[0]))
        self.tick()
        ns.set("big", b"B" * (64 * 1024) + os.urandom(64 * 1024))
        data, info = self.export()
        members = read_members(data)
        old_blob = next(b for n, b in old.items() if n.startswith("b/"))
        swapped = [(n, old_blob if n.startswith("b/") else b) for n, b in members]
        with self.assertRaises(self.tbd.PackageError):
            self.b.import_(io.BytesIO(write_members(swapped)), info.package_key)
        self.assertIsNone(self.b.namespace("t").get("big"))
        self.assertEqual([p for p in self.blobs_dir(home=self.home_b).iterdir()
                          if not p.name.endswith(".tmp")], [])


class DekCollisionTest(TwoDevices):
    """S2: a package (even with a valid key) may not bring a different DEK under a known key_id."""

    def test_other_dek_same_key_id_rejected(self):
        self.a.namespace("x").set("k", b"wichtig")
        self.to_b()
        self.tick()
        self.a.namespace("x").set("k", b"neu")
        data, info = self.export(since=self.b.peer_since(self.a.status()["device_id"]))
        raw = base64.urlsafe_b64decode(info.package_key[5:] + "=")
        from cryptography.hazmat.primitives.ciphers.aead import AESGCM

        def evil(n, b):
            if n == "manifest.json":
                d = json.loads(b)
                for e in d["deks"]:
                    kid = base64.b64decode(e["key_id"])
                    nonce = os.urandom(12)
                    aad = b"tbd1-pkg\0" + e["ns"].encode() + b"\0" + kid
                    e["dek"] = base64.b64encode(nonce + AESGCM(raw).encrypt(
                        nonce, os.urandom(32), aad)).decode()
                b = json.dumps(d).encode()
            return n, b
        members = reseal([evil(n, b) for n, b in read_members(data)], info.package_key)
        with self.assertRaises(self.tbd.PackageError) as cm:
            self.b.import_(io.BytesIO(write_members(members)), info.package_key)
        self.assertIn("data key", str(cm.exception))
        self.assertEqual(self.b.namespace("x").get("k"), b"wichtig")

    def test_reseal_helper_matches_format(self):
        """Gegenprobe für den Helfer: unverändert neu versiegelt -> wird übernommen."""
        self.a.namespace("x").set("k", b"v")
        data, info = self.export()
        self.b.import_(io.BytesIO(write_members(reseal(read_members(data), info.package_key))),
                       info.package_key)
        self.assertEqual(self.b.namespace("x").get("k"), b"v")


class MissingBlobTest(TwoDevices):
    """S3: a row that needs a blob but is followed by another row -> PackageError."""

    def test_row_without_its_blob_rejected(self):
        ns = self.a.namespace("t")
        ns.set("big", os.urandom(20 * 1024))
        ns.set("big2", os.urandom(20 * 1024))            # its blob follows the next row
        data, info = self.export()
        first_blob = next(n for n, _ in read_members(data) if n.startswith("b/"))
        members = [(n, b) for n, b in read_members(data) if n != first_blob]
        members = reseal(members, info.package_key)
        manifest = json.loads(members[0][1])
        self.assertEqual(manifest["count"], 2)
        with self.assertRaises(self.tbd.PackageError) as cm:
            self.b.import_(io.BytesIO(write_members(members)), info.package_key)
        self.assertIn(first_blob, str(cm.exception))
        self.assertIsNone(self.b.namespace("t").get("big"))


class KeyFileFieldsTest(DataCase):
    """S4: missing fields in tb_data.key -> DeviceKeyError naming the file, never KeyError."""

    def test_missing_fields(self):
        self.ns().set("k", b"v")
        for store in list(self._stores):
            store.close()
        self._stores.clear()
        for doc in ({"v": 1, "wrapped": False}, {"v": 1, "wrapped": True}):
            self.key_file().write_text(json.dumps(doc))
            os.environ["TB_DATA_KEY"] = "x"
            with self.assertRaises(self.tbd.DeviceKeyError) as cm:
                self.open()
            self.assertIn("tb_data.key", str(cm.exception))


class OldManifestCliTest(DataCase):
    """U1 (Upgrade-Test Phase 8): altes strict-Manifest -> klare Meldung mit Fix, kein Traceback."""

    def test_status_with_old_strict_manifest_names_the_fix(self):
        (self.home / "tb-manifest.yaml").write_text(        # old default, as the old code wrote it
            "manifest_version: '1.0.0'\nexternal_key_mode: strict\n"
            "app: {name: T, instance_id: tbv2_test}\ndatabase:\n  mode: LC\n", encoding="utf-8")
        p = self.tb("status", "--app-id", "app1")
        err = p.stderr.decode()
        self.assertEqual(p.returncode, 1, err)
        self.assertIn("tb data migrate --manifest", err)
        self.assertNotIn("Traceback", err)
        p = self.tb("migrate", "--manifest")
        self.assertEqual(p.returncode, 0, p.stderr.decode())
        self.assertEqual(self.tb("status", "--app-id", "app1").returncode, 0)
