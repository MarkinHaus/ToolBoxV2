"""Export/import as tar stream (specs.md §9, E25-E29, E31): manifest.json, r/<seq>.json, b/<seq>.

Rows travel as stored ciphertext; only the namespace DEKs are re-wrapped with a random
package key `tbd1-<base64url>` that is never part of the package (E28).
"""
from __future__ import annotations

import base64
import contextlib
import hashlib
import hmac
import io
import json
import os
import re
import tarfile
import uuid
from dataclasses import dataclass

from . import blobs, crypto, keys
from .errors import DataError, IntegrityError, PackageError, SinceTooOld
from .store import Store, _check_key, key_range, now_ms

COLS = ("ns", "key", "val", "blob", "size", "ts", "dev", "prev_ts", "prev_dev", "deleted", "seq")
KEY_RE = re.compile(r"tbd1-([A-Za-z0-9_-]{43})=?\Z")
CHECK = b"tbd1-package"


@dataclass
class ExportInfo:
    package_key: str
    until_seq: int
    count: int


@dataclass
class ImportReport:
    device_id: str
    until_seq: int
    taken: int = 0
    unchanged: int = 0
    conflicts: int = 0


def _pkg_aad(ns: str, key_id: bytes) -> bytes:
    return b"tbd1-pkg\0" + ns.encode() + b"\0" + key_id


def _canon(d: dict) -> bytes:
    return json.dumps(d, sort_keys=True, separators=(",", ":")).encode()


class _Seal:
    """HMAC over manifest and every row with the package key (specs §18 S1)."""

    def __init__(self, raw: bytes):
        self.k = hmac.new(raw, b"tbd1-mac", hashlib.sha256).digest()
        self.man = b""

    def _mac(self, data: bytes) -> str:
        return hmac.new(self.k, data, hashlib.sha256).hexdigest()

    def seal_manifest(self, man: dict) -> bytes:
        self.man = hashlib.sha256(_canon(man)).digest()
        return json.dumps({**man, "mac": self._mac(b"tbd1-man\0" + _canon(man))}).encode()

    def seal_row(self, name: str, row: dict) -> bytes:
        return json.dumps({**row, "mac": self._mac(self._row(name, row))}).encode()

    def _row(self, name: str, row: dict) -> bytes:
        return b"tbd1-row\0" + name.encode() + b"\0" + self.man + b"\0" + _canon(row)

    def check(self, what: str, mac, data: bytes) -> None:
        if not isinstance(mac, str) or not hmac.compare_digest(mac, self._mac(data)):
            raise PackageError(f"{what} was changed after export (seal does not match): "
                               f"do not import it, export it again")

    def open_manifest(self, man: dict) -> dict:
        mac = man.pop("mac", None)
        self.check("package manifest", mac, b"tbd1-man\0" + _canon(man))
        self.man = hashlib.sha256(_canon(man)).digest()
        return man

    def open_row(self, name: str, row: dict) -> dict:
        mac = row.pop("mac", None)
        self.check(name, mac, self._row(name, row))
        return row


def _audit(action: str, details: dict) -> None:
    from toolboxv2.tb_logger import AuditLogger
    AuditLogger().log_action("local", action, "tb_data", details=details)


def _add(tar, name: str, data: bytes) -> None:
    info = tarfile.TarInfo(name)
    info.size = len(data)
    tar.addfile(info, io.BytesIO(data))


def export(store: Store, out, *, namespaces=None, key_prefix: str = "", since=None) -> ExportInfo:
    con = store._con()
    con.execute("BEGIN")                                  # one read snapshot for the whole export
    try:
        horizon = int(store.meta("tombstone_horizon_seq", con))
        if since is not None and since < horizon:
            raise SinceTooOld(f"since={since} is older than the tombstone horizon {horizon} "
                              f"(deleted keys were cleaned up): make a full export without since")
        until = int(store.meta("seq", con))
        where, args = "seq > ? AND seq <= ?", [since or 0, until]
        if namespaces:
            where += f" AND ns IN ({','.join('?' * len(namespaces))})"
            args += list(namespaces)
        if key_prefix:
            cond, more = key_range(key_prefix)
            where, args = f"{where} AND {cond}", args + more
        raw = os.urandom(32)
        seal = _Seal(raw)
        count = con.execute(f"SELECT count(*) FROM kv WHERE {where}", args).fetchone()[0]
        deks = [{"ns": ns, "key_id": keys.b64(kid),
                 "dek": keys.b64(keys.wrap(raw, store.dek(con, ns, kid), _pkg_aad(ns, kid)))}
                for ns, kid in con.execute(
                    f"SELECT ns, key_id FROM deks WHERE ns IN (SELECT DISTINCT ns FROM kv "
                    f"WHERE {where})", args).fetchall()]
        known = {(d["ns"], keys.unb64(d["key_id"])) for d in deks}
        man = {"v": 1, "device_id": store.device_id, "created": now_ms(), "since": since,
               "until_seq": until, "selection": {"namespaces": namespaces, "key_prefix": key_prefix},
               "check": keys.b64(keys.wrap(raw, CHECK, CHECK)), "deks": deks, "count": count}
        with tarfile.open(fileobj=out, mode="w|") as tar:
            _add(tar, "manifest.json", seal.seal_manifest(man))
            for r in con.execute(f"SELECT {', '.join(COLS)} FROM kv WHERE {where} ORDER BY seq", args):
                row, f = _open_row(store, dict(zip(COLS, r)), known)
                with f or contextlib.nullcontext():
                    row["val"] = keys.b64(row["val"]) if row["val"] is not None else None
                    if f:
                        row["blob_sha256"] = _sha256(f)
                    _add(tar, f"r/{row['seq']}.json", seal.seal_row(f"r/{row['seq']}.json", row))
                    if f:
                        info = tarfile.TarInfo(f"b/{row['seq']}")
                        info.size = f.tell()
                        f.seek(0)
                        tar.addfile(info, f)
    finally:
        if con.in_transaction:
            con.execute("COMMIT")
    _audit("export", {"rows": count, "since": since, "until_seq": until})
    return ExportInfo("tbd1-" + base64.urlsafe_b64encode(raw).decode().rstrip("="), until, count)


def _package_key(text: str) -> bytes:
    m = KEY_RE.match(text or "")
    if not m:
        raise PackageError("package key must look like tbd1-<43 base64url chars> "
                           "(printed by `tb data export`)")
    return base64.urlsafe_b64decode(m.group(1) + "=")


def import_(store: Store, inp, package_key: str) -> ImportReport:
    raw = _package_key(package_key)
    try:
        tar = tarfile.open(fileobj=inp, mode="r|")
        members = iter(tar)
        first = next(members, None)
        if first is None or first.name != "manifest.json":
            raise PackageError("not a tb_data package: manifest.json must come first")
        man = json.loads(tar.extractfile(first).read())
        keys.unwrap(raw, keys.unb64(man["check"]), CHECK, "package")
        seal = _Seal(raw)
        man = seal.open_manifest(man)
        deks = [(d["ns"], keys.unb64(d["key_id"]),
                 keys.unwrap(raw, keys.unb64(d["dek"]), _pkg_aad(d["ns"], keys.unb64(d["key_id"])),
                             "package data key")) for d in man["deks"]]
        for ns, kid, dek in deks:
            store.namespace(ns)
            if store.has_dek(ns, kid) and store.dek(store._con(), ns, kid) != dek:
                raise PackageError(f"package brings another data key for {ns} under a known key "
                                   f"id {kid.hex()}: refused, local data stays readable")
    except IntegrityError:
        raise PackageError("wrong package key: use the key `tb data export` printed for "
                           "exactly this package") from None
    except (tarfile.TarError, OSError, ValueError, KeyError, TypeError) as e:
        raise PackageError(f"package is unreadable ({type(e).__name__}: {e}); "
                           f"export it again") from None
    with store._tx() as tx:
        for ns, kid, dek in deks:
            store.add_dek(tx, ns, kid, dek)
    rep = ImportReport(man["device_id"], int(man["until_seq"]))
    seen = 0
    try:
        pending = None
        for m in members:
            if pending is not None and m.name != f"b/{pending['seq']}":
                raise PackageError(f"blob b/{pending['seq']} is missing in the package")
            if m.name.startswith("r/"):
                row = seal.open_row(m.name, json.loads(tar.extractfile(m).read()))
                seen += 1
                store.namespace(row["ns"])
                _check_key(row["key"])
                if row["val"] is None and not row["deleted"]:
                    pending = row                               # its b/<seq> follows
                else:
                    _apply(store, row, None, rep)
            elif m.name.startswith("b/"):
                if pending is None:
                    raise PackageError(f"{m.name} has no row in the package")
                _apply(store, pending, _receive_blob(store, tar.extractfile(m),
                                                     pending.get("blob_sha256")), rep)
                pending = None
        if pending is not None:
            raise PackageError(f"blob b/{pending['seq']} is missing in the package")
        if seen != man["count"]:
            raise PackageError(f"package holds {seen} of {man['count']} rows (cut off or "
                               f"changed); rows before were imported, import a complete package")
    except (tarfile.TarError, ValueError, KeyError, TypeError) as e:
        raise PackageError(f"package is cut off or broken ({type(e).__name__}: {e}); rows before "
                           f"this point were imported, import a complete package again") from None
    with store._tx() as tx:
        tx.con.execute("INSERT INTO peers (device_id, last_seq) VALUES (?, ?) ON CONFLICT "
                       "(device_id) DO UPDATE SET last_seq = max(last_seq, excluded.last_seq)",
                       (rep.device_id, rep.until_seq))
    _audit("import", {"taken": rep.taken, "unchanged": rep.unchanged, "conflicts": rep.conflicts,
                      "until_seq": rep.until_seq})
    return rep


def _sha256(f) -> str:
    h = hashlib.sha256()
    for chunk in iter(lambda: f.read(1 << 20), b""):
        h.update(chunk)
    return h.hexdigest()


def _open_row(store: Store, row: dict, known: set):
    """-> (row without "blob", open blob file or None). If a writer replaced the blob since the
    snapshot, its file is gone: the current version of the key is exported instead. Its seq is
    larger than until_seq, so the next delta brings it again (unchanged there)."""
    snap, gone = row, None
    while True:
        blob = row.pop("blob")
        f = None
        if blob:
            try:
                f = open(store.blob_dir / blob, "rb")
            except FileNotFoundError:
                if blob == gone:
                    raise blobs.BlobMissing(f"value {row['ns']}/{row['key']}: blob file "
                                            f"{store.blob_dir / blob} is missing") from None
                gone = blob
                con = store.connect()                 # our own one still reads the snapshot
                try:
                    row = dict(zip(COLS, con.execute(
                        f"SELECT {', '.join(COLS)} FROM kv WHERE ns=? AND key=?",
                        (row["ns"], row["key"])).fetchone()))
                finally:
                    con.close()
                continue
        if row is not snap and not row["deleted"]:
            kid = f.read(crypto.BLOB_HEAD)[2:10] if f else crypto.key_id_of(row["val"])
            if f:
                f.seek(0)
            if (row["ns"], kid) not in known:         # an import ran meanwhile
                if f:
                    f.close()
                raise DataError(f"{row['ns']}/{row['key']} got a new data key during the export: "
                                f"run the export again")
        return row, f


def _receive_blob(store: Store, src, sha256) -> str:
    name = str(uuid.uuid4())
    tmp = store.blob_dir / f"{name}.tmp"
    h = hashlib.sha256()
    try:
        with open(tmp, "wb") as f:
            for chunk in iter(lambda: src.read(1 << 20), b""):
                h.update(chunk)
                f.write(chunk)
            f.flush()
            os.fsync(f.fileno())
        if not isinstance(sha256, str) or not hmac.compare_digest(h.hexdigest(), sha256):
            raise PackageError("a blob in the package does not match its row (changed after "
                               "export): export it again")
    except BaseException:
        tmp.unlink(missing_ok=True)
        raise
    os.replace(tmp, store.blob_dir / name)
    return name


def _apply(store: Store, row: dict, blob, rep: ImportReport) -> None:
    """§9.3 for one row, one transaction."""
    ns, key = row["ns"], row["key"]
    val = keys.unb64(row["val"]) if row["val"] is not None else None
    inc, inc_prev = (row["ts"], row["dev"]), (row["prev_ts"], row["prev_dev"])
    with store._tx(*([blob] if blob else [])) as tx:
        local = tx.con.execute("SELECT val, blob, deleted, ts, dev FROM kv WHERE ns=? AND key=?",
                               (ns, key)).fetchone()

        def take():
            store.put(tx, ns, key, val=val, blob=blob, size=row["size"], deleted=row["deleted"],
                      ts=row["ts"], dev=row["dev"], prev=inc_prev, origin="import")
            rep.taken += 1

        if local is None or (local[3], local[4]) == inc_prev:
            return take()                              # new, or fast-forward
        if (local[3], local[4]) == inc:
            rep.unchanged += 1
            if blob:
                tx.drop.append(blob)
            return None
        if inc > (local[3], local[4]):                 # E31: larger (ts, dev) wins
            loser = None if local[2] else store.read(tx.con, ns, key, local[0], local[1])
            loser_ts, loser_dev = local[3], local[4]
            take()
        else:
            loser = None if row["deleted"] else (
                store.read(tx.con, ns, key, None, blob) if blob else
                crypto.open_value(store.dek(tx.con, ns, crypto.key_id_of(val)), ns, key, val))
            loser_ts, loser_dev = inc
            if blob:
                tx.drop.append(blob)
        if loser is None:                              # a tombstone lost: nothing to keep
            return None
        copy_key = f"{key}.conflict.{loser_dev}.{loser_ts}"
        store.set_value(tx, ns, copy_key, loser, ts=loser_ts, dev=loser_dev, prev=(None, None),
                        origin="import")
        tx.con.execute("INSERT INTO conflicts (ns, key, copy_key, ts, dev) VALUES (?, ?, ?, ?, ?)",
                       (ns, key, copy_key, loser_ts, loser_dev))
        rep.conflicts += 1
    _audit("conflict", {"ns": ns, "winner_dev": max(inc, (local[3], local[4]))[1],
                        "loser_dev": loser_dev})
