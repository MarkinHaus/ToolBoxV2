"""Export/import as tar stream (specs.md §9, E25-E29, E31): manifest.json, r/<seq>.json, b/<seq>.

Rows travel as stored ciphertext; only the namespace DEKs are re-wrapped with a random
package key `tbd1-<base64url>` that is never part of the package (E28).
"""
from __future__ import annotations

import base64
import io
import json
import os
import re
import shutil
import tarfile
import uuid
from dataclasses import dataclass

from . import crypto, keys
from .errors import IntegrityError, PackageError, SinceTooOld
from .store import Store, _check_key, now_ms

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
            where += " AND substr(key, 1, ?) = ?"
            args += [len(key_prefix), key_prefix]
        raw = os.urandom(32)
        deks = [{"ns": ns, "key_id": keys.b64(kid),
                 "dek": keys.b64(keys.wrap(raw, store.dek(con, ns, kid), _pkg_aad(ns, kid)))}
                for ns, kid in con.execute(
                    f"SELECT ns, key_id FROM deks WHERE ns IN (SELECT DISTINCT ns FROM kv "
                    f"WHERE {where})", args).fetchall()]
        man = {"v": 1, "device_id": store.device_id, "created": now_ms(), "since": since,
               "until_seq": until, "selection": {"namespaces": namespaces, "key_prefix": key_prefix},
               "check": keys.b64(keys.wrap(raw, CHECK, CHECK)), "deks": deks}
        count = 0
        with tarfile.open(fileobj=out, mode="w|") as tar:
            _add(tar, "manifest.json", json.dumps(man).encode())
            for r in con.execute(f"SELECT {', '.join(COLS)} FROM kv WHERE {where} ORDER BY seq", args):
                row = dict(zip(COLS, r))
                blob = row.pop("blob")
                row["val"] = keys.b64(row["val"]) if row["val"] is not None else None
                _add(tar, f"r/{row['seq']}.json", json.dumps(row).encode())
                if blob:
                    path = store.blob_dir / blob
                    info = tarfile.TarInfo(f"b/{row['seq']}")
                    info.size = path.stat().st_size
                    with open(path, "rb") as f:
                        tar.addfile(info, f)
                count += 1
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
        deks = [(d["ns"], keys.unb64(d["key_id"]),
                 keys.unwrap(raw, keys.unb64(d["dek"]), _pkg_aad(d["ns"], keys.unb64(d["key_id"])),
                             "package data key")) for d in man["deks"]]
        for ns, _, _ in deks:
            store.namespace(ns)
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
    try:
        pending = None
        for m in members:
            if m.name.startswith("r/"):
                row = json.loads(tar.extractfile(m).read())
                store.namespace(row["ns"])
                _check_key(row["key"])
                if row["val"] is None and not row["deleted"]:
                    pending = row                               # its b/<seq> follows
                else:
                    _apply(store, row, None, rep)
            elif m.name.startswith("b/") and pending is not None:
                _apply(store, pending, _receive_blob(store, tar.extractfile(m)), rep)
                pending = None
        if pending is not None:
            raise PackageError(f"blob b/{pending['seq']} is missing in the package")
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


def _receive_blob(store: Store, src) -> str:
    name = str(uuid.uuid4())
    tmp = store.blob_dir / f"{name}.tmp"
    with open(tmp, "wb") as f:
        shutil.copyfileobj(src, f, 1 << 20)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, store.blob_dir / name)
    return name


def _apply(store: Store, row: dict, blob, rep: ImportReport) -> None:
    """§9.3 for one row, one transaction."""
    ns, key = row["ns"], row["key"]
    val = keys.unb64(row["val"]) if row["val"] is not None else None
    inc, inc_prev = (row["ts"], row["dev"]), (row["prev_ts"], row["prev_dev"])
    with store._tx() as tx:
        if blob:
            tx.new_files.append(blob)                   # removed on rollback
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
