"""SQLite store (specs.md §3, §4, E9, E16, E21, E27): Store, Namespace, write transactions.

Every write runs in BEGIN IMMEDIATE ... COMMIT; no own lock, no queue. One connection per
thread. Each change gets seq = meta.seq + 1 in the same transaction.
"""
from __future__ import annotations

import atexit
import io
import json
import os
import re
import sqlite3
import threading
import time
import uuid
import weakref
from contextlib import contextmanager
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from toolboxv2 import tb_manifest as tm

from . import blobs, crypto, keys
from . import settings as _settings
from .errors import IntegrityError, StoreBusy
from .notify import Change, Notifier

NS_RE = re.compile(r"[a-z0-9_.-]+\Z")
MAX_KEY = 1024
DAY_MS = 86_400_000
SCHEMA = (
    "CREATE TABLE IF NOT EXISTS meta (k TEXT PRIMARY KEY, v)",
    "CREATE TABLE IF NOT EXISTS deks (ns TEXT, key_id BLOB, wrapped_dev BLOB, extra TEXT, "
    "created INTEGER, PRIMARY KEY (ns, key_id))",
    "CREATE TABLE IF NOT EXISTS kv (ns TEXT, key TEXT, val BLOB, blob TEXT, size INTEGER, "
    "ts INTEGER, dev TEXT, prev_ts INTEGER, prev_dev TEXT, deleted INTEGER, seq INTEGER UNIQUE, "
    "PRIMARY KEY (ns, key))",
    "CREATE TABLE IF NOT EXISTS peers (device_id TEXT PRIMARY KEY, last_seq INTEGER)",
    "CREATE TABLE IF NOT EXISTS conflicts (ns TEXT, key TEXT, copy_key TEXT, ts INTEGER, dev TEXT)",
)

_stores: dict = {}
_lock = threading.Lock()


def now_ms() -> int:
    return int(time.time() * 1000)


def dek_aad(ns: str, key_id: bytes) -> bytes:
    return b"tbd1-dek\0" + ns.encode() + b"\0" + key_id


def open_store(app_id: str) -> "Store":
    """Idempotent per process and path; data_root()/<app_id>/tb_data.db (E21)."""
    if not app_id or any(c in app_id for c in "/\\") or app_id in (".", ".."):
        raise ValueError(f"invalid app_id {app_id!r}")
    folder = Path(os.path.abspath(tm.data_root() / app_id))
    with _lock:
        store = _stores.get(str(folder))
        if store is None:
            store = _stores[str(folder)] = Store(folder, app_id)
        return store


def _check_key(key: str) -> None:
    if not isinstance(key, str):
        raise TypeError(f"key must be str, not {type(key).__name__}")
    if len(key.encode("utf-8")) > MAX_KEY:
        raise ValueError(f"key longer than {MAX_KEY} bytes UTF-8")


def _check_value(value) -> bytes:
    if not isinstance(value, (bytes, bytearray)):
        raise TypeError(f"value must be bytes, not {type(value).__name__} (use set_json for data)")
    return bytes(value)


def key_range(prefix: str) -> Tuple[str, list]:
    """SQL condition for "key starts with prefix" that the (ns, key) index can answer."""
    head = prefix.rstrip("\U0010ffff")
    if not head:                                       # no upper bound: "" or only U+10FFFF
        return "key >= ?", [prefix]
    nxt = ord(head[-1]) + 1
    end = head[:-1] + chr(0xE000 if 0xD800 <= nxt <= 0xDFFF else nxt)
    return "key >= ? AND key < ?", [prefix, end]


class _Con:
    """Connection of one thread. Only the thread holds it, so it closes when the thread ends."""

    def __init__(self, con: sqlite3.Connection):
        self.con = con

    def __del__(self):
        self.con.close()


class _Tx:
    def __init__(self, con):
        self.con, self.changes, self.seqs, self.drop, self.new_files = con, [], [], [], []


class Store:
    def __init__(self, folder: Path, app_id: str):
        self.folder, self.app_id = folder, app_id
        self.blob_dir = folder / "blobs"
        self.path = str(folder / "tb_data.db")
        self.s = _settings.load()
        self.blob_dir.mkdir(parents=True, exist_ok=True)
        self._dev_key, self.key_wrapped = keys.load_device_key(os.path.exists(self.path))
        self._local, self._cons, self._mu = threading.local(), weakref.WeakSet(), threading.Lock()
        self._stale: set = set()                 # replaced blob files that were still open
        self._deks: dict = {}
        self.closed, self._cleaned = False, time.monotonic()
        self.notify = Notifier(self.path, self.s.notify_poll_ms / 1000)
        self._to_wal()
        with self._tx() as tx:
            for stmt in SCHEMA:
                tx.con.execute(stmt)
            for k, v in (("schema", 1), ("device_id", uuid.uuid4().hex), ("seq", 0),
                         ("tombstone_horizon_seq", 0)):
                tx.con.execute("INSERT OR IGNORE INTO meta (k, v) VALUES (?, ?)", (k, v))
        self.device_id = self.meta("device_id")
        self.cleanup_tombstones()
        from . import migrate
        migrate.notice(self)

    # -- connections / transactions ------------------------------------------------
    def _con(self) -> sqlite3.Connection:
        own = getattr(self._local, "own", None)
        if own is None:
            own = self._local.own = _Con(self.connect())
            with self._mu:
                self._cons.add(own)
        return own.con

    def _to_wal(self) -> None:
        """The first switch needs the file alone, and sqlite does not wait for it: several processes
        that start together on a new TB_HOME would fail with "database is locked"."""
        end = time.monotonic() + self.s.busy_timeout_s
        while True:
            try:
                self._con().execute("PRAGMA journal_mode=WAL")
                return
            except sqlite3.OperationalError as e:
                if "locked" not in str(e) or time.monotonic() > end:
                    raise
                time.sleep(0.02)

    def connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=self.s.busy_timeout_s, isolation_level=None,
                               check_same_thread=False)

    def meta(self, k: str, con=None):
        row = (con or self._con()).execute("SELECT v FROM meta WHERE k=?", (k,)).fetchone()
        return row[0] if row else None

    def _remove_blobs(self, names) -> None:
        """Delete replaced files. One that is still open elsewhere is tried again with the
        next write; what is left when the process ends goes with `tb data status --fix`."""
        with self._mu:
            names, self._stale = self._stale.union(names), set()
        left = {n for n in names if not blobs.remove(self.blob_dir, n)}
        if left:
            with self._mu:
                self._stale |= left

    @contextmanager
    def _tx(self, *new_files: str):
        """new_files: finished blob files this transaction refers to; removed if it fails."""
        con = self._con()
        try:
            con.execute("BEGIN IMMEDIATE")
        except sqlite3.OperationalError as e:
            self._remove_blobs(new_files)
            if "locked" not in str(e) and "busy" not in str(e):
                raise
            raise StoreBusy(f"{self.path} is busy: another writer held the lock longer than "
                            f"database.busy_timeout_s={self.s.busy_timeout_s}. Retry, or raise "
                            f"busy_timeout_s in tb-manifest.yaml") from None
        tx = _Tx(con)
        tx.new_files += new_files
        try:
            for name in new_files:                 # `status --fix` ran before this commit
                if not (self.blob_dir / name).is_file():
                    raise blobs.BlobMissing(f"blob file {name} was removed before its value was "
                                            f"saved: write the value again")
            yield tx
            self.notify.mark_own(tx.seqs)
            con.execute("COMMIT")
        except BaseException:
            if con.in_transaction:
                con.execute("ROLLBACK")
            self.notify.mark_own(tx.seqs, own=False)
            self._remove_blobs(tx.new_files)
            raise
        if tx.drop or self._stale:
            self._remove_blobs(tx.drop)
        self.notify.emit(tx.changes)
        if time.monotonic() - self._cleaned > 86400:          # daily (T3)
            self.cleanup_tombstones()

    def _seq(self, tx: _Tx) -> int:
        tx.con.execute("UPDATE meta SET v = v + 1 WHERE k='seq'")
        seq = int(self.meta("seq", tx.con))
        tx.seqs.append(seq)
        return seq

    # -- keys ----------------------------------------------------------------------
    def has_dek(self, ns: str, key_id: bytes) -> bool:
        return self._con().execute("SELECT 1 FROM deks WHERE ns=? AND key_id=?",
                                   (ns, key_id)).fetchone() is not None

    def dek(self, con, ns: str, key_id: bytes) -> bytes:
        d = self._deks.get((ns, key_id))
        if d is None:
            row = con.execute("SELECT wrapped_dev FROM deks WHERE ns=? AND key_id=?",
                              (ns, key_id)).fetchone()
            if row is None:
                raise IntegrityError(f"namespace {ns} has no data key {key_id.hex()} "
                                     f"(tampered value or incomplete import)")
            d = keys.unwrap(self._dev_key, row[0], dek_aad(ns, key_id), f"data key of {ns}")
            self._deks[(ns, key_id)] = d
        return d

    def write_dek(self, tx: _Tx, ns: str):
        """(key_id, dek) used for new values of ns; created on first write (E16)."""
        row = tx.con.execute("SELECT key_id FROM deks WHERE ns=? ORDER BY rowid LIMIT 1",
                             (ns,)).fetchone()
        if row:
            return row[0], self.dek(tx.con, ns, row[0])
        key_id, dek = os.urandom(8), os.urandom(32)
        self.add_dek(tx, ns, key_id, dek)
        return key_id, dek

    def add_dek(self, tx: _Tx, ns: str, key_id: bytes, dek: bytes) -> None:
        tx.con.execute("INSERT OR IGNORE INTO deks (ns, key_id, wrapped_dev, extra, created) "
                       "VALUES (?, ?, ?, '{}', ?)",
                       (ns, key_id, keys.wrap(self._dev_key, dek, dek_aad(ns, key_id)), now_ms()))

    # -- rows ----------------------------------------------------------------------
    def put(self, tx: _Tx, ns: str, key: str, *, val=None, blob=None, size=0, deleted=0,
            ts=None, dev=None, prev=None, origin="local") -> None:
        old = tx.con.execute("SELECT ts, dev, blob FROM kv WHERE ns=? AND key=?",
                             (ns, key)).fetchone()
        if prev is None:
            prev = (old[0], old[1]) if old else (None, None)
        if old and old[2] and old[2] != blob:
            tx.drop.append(old[2])
        seq = self._seq(tx)
        tx.con.execute(
            "INSERT OR REPLACE INTO kv (ns, key, val, blob, size, ts, dev, prev_ts, prev_dev, "
            "deleted, seq) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
            (ns, key, val, blob, size, now_ms() if ts is None else ts, dev or self.device_id,
             prev[0], prev[1], deleted, seq))
        tx.changes.append(Change(ns, key, "delete" if deleted else "set", seq, origin))

    def set_value(self, tx: _Tx, ns: str, key: str, value: bytes, **row) -> None:
        key_id, dek = self.write_dek(tx, ns)
        if len(value) <= self.s.inline_max:
            self.put(tx, ns, key, val=crypto.seal(dek, key_id, ns, key, value), size=len(value), **row)
            return
        w = blobs.BlobWriter(self.blob_dir, dek, key_id, ns, key, self.s.chunk_size)
        try:
            w.write(value)
            tx.new_files.append(w.finish())
        except BaseException:
            w.abort()
            raise
        self.put(tx, ns, key, blob=w.name, size=len(value), **row)

    def read(self, con, ns: str, key: str, val, blob) -> bytes:
        if blob:
            with self.reader(con, ns, key, blob) as r:
                return r.read()
        return crypto.open_value(self.dek(con, ns, crypto.key_id_of(val)), ns, key, val)

    def reader(self, con, ns: str, key: str, blob: str):
        return blobs.BlobReader(self.blob_dir / blob, lambda kid: self.dek(con, ns, kid), ns, key)

    # -- public --------------------------------------------------------------------
    def namespace(self, name: str) -> "Namespace":
        if not isinstance(name, str) or not NS_RE.match(name):
            raise ValueError(f"namespace {name!r} must match [a-z0-9_.-]+")
        return Namespace(self, name)

    def status(self, fix: bool = False) -> dict:
        con = self._con()
        one = lambda q: con.execute(q).fetchone()[0]
        out = {"path": self.path,
               "size": sum(os.path.getsize(p) for p in (self.path, self.path + "-wal",
                                                        self.path + "-shm") if os.path.exists(p)),
               "seq": int(self.meta("seq")),
               "namespaces": [r[0] for r in con.execute(
                   "SELECT DISTINCT ns FROM kv WHERE deleted=0 ORDER BY ns")],
               "device_id": self.device_id, "key_wrapped": self.key_wrapped,
               "tombstones": one("SELECT count(*) FROM kv WHERE deleted=1"),
               "conflicts": one("SELECT count(*) FROM conflicts")}
        if fix:                                   # §5.2: orphaned blob files
            with self._tx() as tx:                # locked: no commit between query and delete
                used = {r[0] for r in tx.con.execute("SELECT blob FROM kv WHERE blob IS NOT NULL")}
                out["removed"] = [p.name for p in blobs.orphans(self.blob_dir, used)
                                  if blobs.remove(self.blob_dir, p.name)]
        return out

    def cleanup_tombstones(self) -> None:
        """E27: drop tombstones older than tombstone_days, raise tombstone_horizon_seq."""
        self._cleaned = time.monotonic()
        cutoff = now_ms() - self.s.tombstone_days * DAY_MS
        q = "FROM kv WHERE deleted=1 AND ts < ?"
        if self._con().execute(f"SELECT 1 {q} LIMIT 1", (cutoff,)).fetchone() is None:
            return
        with self._tx() as tx:
            top = tx.con.execute(f"SELECT max(seq) {q}", (cutoff,)).fetchone()[0]
            if top is not None:
                tx.con.execute(f"DELETE {q}", (cutoff,))
                tx.con.execute("UPDATE meta SET v = max(v, ?) WHERE k='tombstone_horizon_seq'", (top,))

    def peer_since(self, device_id: str) -> int:
        row = self._con().execute("SELECT last_seq FROM peers WHERE device_id=?",
                                  (device_id,)).fetchone()
        return row[0] if row else 0

    def conflicts(self) -> List[dict]:
        return [dict(zip(("ns", "key", "copy_key", "ts", "dev"), r)) for r in self._con().execute(
            "SELECT ns, key, copy_key, ts, dev FROM conflicts ORDER BY rowid")]

    def drop_conflicts(self, ns: Optional[str] = None) -> int:
        """E26: delete the conflict copies (tombstones) and their entries."""
        found = [c for c in self.conflicts() if ns is None or c["ns"] == ns]
        for c in found:
            self.namespace(c["ns"]).delete(c["copy_key"])
        with self._tx() as tx:
            for c in found:
                tx.con.execute("DELETE FROM conflicts WHERE ns=? AND copy_key=?",
                               (c["ns"], c["copy_key"]))
        return len(found)

    def export(self, out, *, namespaces=None, key_prefix: str = "", since=None):
        from . import package
        return package.export(self, out, namespaces=namespaces, key_prefix=key_prefix, since=since)

    def import_(self, inp, package_key: str):
        from . import package
        return package.import_(self, inp, package_key)

    def close(self) -> None:
        with _lock:
            if _stores.get(str(self.folder)) is self:
                del _stores[str(self.folder)]
        if self.closed:
            return
        self.closed = True
        self.notify.close()
        with self._mu:
            cons, self._cons = list(self._cons), weakref.WeakSet()
        for own in cons:
            own.con.close()


class Namespace:
    def __init__(self, store: Store, name: str):
        self.store, self.name = store, name

    def _row(self, key: str, con=None):
        _check_key(key)
        row = (con or self.store._con()).execute(
            "SELECT val, blob, deleted, size FROM kv WHERE ns=? AND key=?",
            (self.name, key)).fetchone()
        return None if row is None or row[2] else row

    def _load(self, key: str, fn):
        """fn(con, row), or None without a value. A writer may replace a blob between our row
        and opening its file: then the row names another file, so read it again (§5.2)."""
        con, gone = self.store._con(), None
        while True:
            row = self._row(key, con)
            if row is None:
                return None
            try:
                return fn(con, row)
            except blobs.BlobMissing:
                if row[1] == gone:                     # same row twice: the file is really lost
                    raise
                gone = row[1]

    def get(self, key: str) -> Optional[bytes]:
        return self._load(key, lambda con, row: self.store.read(con, self.name, key, row[0], row[1]))

    def set(self, key: str, value: bytes) -> None:
        _check_key(key)
        value = _check_value(value)
        if len(value) > self.store.s.inline_max:       # file first, lock only for the row
            with self.open_writer(key) as w:
                w.write(value)
            return
        with self.store._tx() as tx:
            self.store.set_value(tx, self.name, key, value)

    def update(self, key: str, fn: Callable[[Optional[bytes]], Optional[bytes]]) -> Optional[bytes]:
        """fn(old) runs inside BEGIN IMMEDIATE (E9); None deletes. fn must not write."""
        st = self.store
        with st._tx() as tx:
            row = self._row(key, tx.con)
            new = fn(None if row is None else st.read(tx.con, self.name, key, row[0], row[1]))
            if new is None:
                if row is not None:
                    st.put(tx, self.name, key, deleted=1)
                return None
            new = _check_value(new)
            st.set_value(tx, self.name, key, new)
            return new

    def delete(self, key: str) -> bool:
        with self.store._tx() as tx:
            if self._row(key, tx.con) is None:
                return False
            self.store.put(tx, self.name, key, deleted=1)
            return True

    def exists(self, key: str) -> bool:
        return self._row(key) is not None

    def list(self, prefix: str = "") -> List[str]:
        where, args = key_range(prefix)
        return [r[0] for r in self.store._con().execute(
            f"SELECT key FROM kv WHERE ns=? AND deleted=0 AND {where} ORDER BY key",
            [self.name, *args])]

    def get_json(self, key: str):
        raw = self.get(key)
        return None if raw is None else json.loads(raw.decode("utf-8"))

    def set_json(self, key: str, value) -> None:
        self.set(key, json.dumps(value, ensure_ascii=False).encode("utf-8"))

    def update_json(self, key: str, fn):
        def wrap(old):
            new = fn(None if old is None else json.loads(old.decode("utf-8")))
            return None if new is None else json.dumps(new, ensure_ascii=False).encode("utf-8")
        new = self.update(key, wrap)
        return None if new is None else json.loads(new.decode("utf-8"))

    def open_reader(self, key: str):
        """File-like; .size = length of the value."""
        def open_(con, row):
            r = (self.store.reader(con, self.name, key, row[1]) if row[1] else
                 _Inline(self.store.read(con, self.name, key, row[0], None)))
            r.size = row[3]
            return r
        r = self._load(key, open_)
        if r is None:
            raise KeyError(key)
        return r

    def open_writer(self, key: str, size: Optional[int] = None) -> "_Writer":
        _check_key(key)
        return _Writer(self, key)

    def watch(self, prefix: str, cb):
        return self.store.notify.add(self.name, prefix, cb)

    def wrap_extra(self, name: str, key: bytes) -> None:
        """E19/E41: also wrap this namespace's DEK with a foreign key; only the hull is stored."""
        with self.store._tx() as tx:
            key_id, dek = self.store.write_dek(tx, self.name)
            extra = json.loads(tx.con.execute("SELECT extra FROM deks WHERE ns=? AND key_id=?",
                                              (self.name, key_id)).fetchone()[0] or "{}")
            extra[name] = keys.b64(keys.wrap(key, dek, self._extra_aad(name, key_id)))
            tx.con.execute("UPDATE deks SET extra=? WHERE ns=? AND key_id=?",
                           (json.dumps(extra), self.name, key_id))

    def unwrap_extra(self, name: str, key: bytes) -> bytes:
        row = self.store._con().execute("SELECT key_id, extra FROM deks WHERE ns=? ORDER BY rowid "
                                        "LIMIT 1", (self.name,)).fetchone()
        hull = json.loads(row[1] or "{}").get(name) if row else None
        if hull is None:
            raise KeyError(f"no extra hull {name!r} in namespace {self.name}")
        return keys.unwrap(key, keys.unb64(hull), self._extra_aad(name, row[0]), f"hull {name}")

    def _extra_aad(self, name: str, key_id: bytes) -> bytes:
        return b"tbd1-extra\0" + self.name.encode() + b"\0" + name.encode() + b"\0" + key_id


class _Inline(io.BytesIO):
    size: int


class _Writer:
    """open_writer: inline until inline_max, then a streamed blob; visible after close (P11)."""

    def __init__(self, ns: Namespace, key: str):
        self.ns, self.key, self.buf, self.w, self.done = ns, key, bytearray(), None, False

    def write(self, data) -> int:
        st = self.ns.store
        if self.w is not None:
            return self.w.write(data)
        if len(self.buf) + len(data) <= st.s.inline_max:
            self.buf += data
        else:
            with st._tx() as tx:
                key_id, dek = st.write_dek(tx, self.ns.name)
            self.w = blobs.BlobWriter(st.blob_dir, dek, key_id, self.ns.name, self.key,
                                      st.s.chunk_size)
            self.w.write(self.buf)
            self.buf = bytearray()
            self.w.write(data)
        return len(data)

    def close(self) -> None:
        if self.done:
            return
        self.done = True
        if self.w is None:
            self.ns.set(self.key, bytes(self.buf))
            return
        st = self.ns.store
        try:
            name = self.w.finish()
        except BaseException:
            self.w.abort()
            raise
        with st._tx(name) as tx:
            st.put(tx, self.ns.name, self.key, blob=name, size=self.w.size)

    def abort(self) -> None:
        self.done = True
        if self.w is not None:
            self.w.abort()

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.close() if exc_type is None else self.abort()


def _close_all() -> None:
    for store in list(_stores.values()):
        store.close()


def _after_fork() -> None:
    """Child: forget the parent's connections and poll thread (§3)."""
    global _lock
    _lock = threading.Lock()
    for store in _stores.values():
        store._local, store._cons, store._mu = threading.local(), weakref.WeakSet(), threading.Lock()
        store.notify = Notifier(store.path, store.notify.poll_s)


atexit.register(_close_all)
if hasattr(os, "register_at_fork"):
    os.register_at_fork(after_in_child=_after_fork)
