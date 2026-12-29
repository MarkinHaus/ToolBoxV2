"""`tb data migrate` (specs.md §12, E36, E38, E42, §17 P1-P3, P7). Only on command.

Own read-only decoders for the old formats; the old code is never imported (E34):
  device.enc  = nonce | AES-GCM(sha256(TB_R_KEY), fernet key)      (utils/security/cryp.py)
  cryp.Code   = Fernet(device key)
  MiniDictDB  = {"data": Code(str(dict))}, read with ast.literal_eval, never eval
  blobs.db    = Code(pickle(dict)); pickle only with an Unpickler that rejects every class
  offline.db  = plain JSON per key, keys from the `manifest` table / <srv>/_manifest.json
Old files stay untouched. A source that fails is reported; the others still run.
"""
from __future__ import annotations

import ast
import hashlib
import io
import json
import os
import pickle
import sqlite3
import sys
from pathlib import Path

from toolboxv2 import tb_manifest as tm

from .errors import DataError
from .router import PREFIX_NS, target_ns  # noqa: F401  (§17 P1, one table: router.py)
from .store import NS_RE as _NS

SOURCES = ("minidictdb", "filehandler", "blobstorage", "cb_offline")
BUCKET = "tb-servers"
_noticed: set = set()


def _json(value) -> bytes:
    return json.dumps(value, ensure_ascii=False).encode("utf-8")


def _cb_path(key: str) -> str:
    return key.replace("::", "/").replace("\\", "/").strip("/")


class _NoClasses(pickle.Unpickler):
    def find_class(self, module, name):
        raise pickle.UnpicklingError(f"refused class {module}.{name} (only plain data is read)")


class _OldKey:
    """Fernet of the old device key, opened once with TB_R_KEY (env, else TB_HOME/.env)."""

    def __init__(self):
        self.fernet = None

    def decrypt(self, token: bytes) -> bytes:
        from cryptography.fernet import Fernet, InvalidToken
        if self.fernet is None:
            from cryptography.exceptions import InvalidTag
            from cryptography.hazmat.primitives.ciphers.aead import AESGCM

            from .keys import env_secret
            path = tm.info_dir() / "device.enc"
            if not path.is_file():
                raise DataError(f"old device key {path} is missing; copy device.enc of the old "
                                f"installation to {path.parent}")
            data = path.read_bytes()
            aes = AESGCM(hashlib.sha256((env_secret("TB_R_KEY") or "randomstring").encode()).digest())
            try:
                self.fernet = Fernet(aes.decrypt(data[:12], data[12:], None))
            except InvalidTag:
                raise DataError(f"old device key {path} does not open with TB_R_KEY: set the "
                                f"TB_R_KEY of the old installation (env or TB_HOME/.env)") from None
        try:
            return self.fernet.decrypt(token)
        except InvalidToken:
            raise DataError("cannot decrypt with the old device key (written with another "
                            "TB_R_KEY / device.enc, or the file is broken)") from None


_ERRORS = (OSError, ValueError, KeyError, TypeError, SyntaxError, EOFError, sqlite3.Error,
           pickle.UnpicklingError, DataError)


# --- sources: paths(app_id) -> [Path]; load(paths, old_key) -> (items, errors) ---------

def _paths_minidictdb(app_id):
    p = tm.data_root() / app_id / "MiniDictDB.json"
    return [p] if p.is_file() else []


def _load_minidictdb(paths, old):
    items, errors = [], []
    for p in paths:
        try:
            data = ast.literal_eval(old.decrypt(json.loads(p.read_text("utf-8"))["data"].encode())
                                    .decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("content is not a dict")
            items += [(target_ns(k), k, _json(v)) for k, v in data.items()]
        except _ERRORS as e:
            errors.append(f"{p}: {e}")
    return items, errors


def _paths_filehandler(app_id):
    return sorted(tm.config_dir().glob("*/_main.json")) + sorted(tm.data_root().glob("*/_main.json"))


def _load_filehandler(paths, old):
    items, errors = [], []
    for p in paths:
        kind = "config" if p.parent.parent == tm.config_dir() else "data"
        ns = f"fh.{p.parent.name.lower()}.{kind}"
        try:
            text = p.read_text("utf-8")
            try:
                data = json.loads(text)
            except ValueError:                                  # encrypted (.config, private)
                data = json.loads(old.decrypt(text.strip().encode()))
            if not isinstance(data, dict) or not _NS.match(ns):
                raise ValueError(f"content is not a dict or bad namespace {ns}")
            items += [(ns, k, _json(v)) for k, v in data.items()]
        except _ERRORS as e:
            errors.append(f"{p}: {e}")
    return items, errors


def _paths_blobstorage(app_id):
    p = tm.data_root() / "blob_cache" / "blobs.db"
    return [p] if p.is_file() else []


def _load_blobstorage(paths, old):
    items, errors = [], []
    for p in paths:
        try:
            con = sqlite3.connect(str(p))
            try:
                rows = con.execute("SELECT path, data FROM blobs").fetchall()
            finally:
                con.close()
        except sqlite3.Error as e:
            errors.append(f"{p}: {e}")
            continue
        for blob_id, data in rows:
            ns = f"blob.{blob_id.lower()}"
            try:
                data = old.decrypt(bytes(data)) if bytes(data[:6]) == b"gAAAAA" else bytes(data)
                content = _NoClasses(io.BytesIO(data)).load()
                if not isinstance(content, dict) or not _NS.match(ns):
                    raise ValueError(f"not a blob dict or bad namespace {ns}")
                for name, v in content.items():
                    for f, value in (v.items() if isinstance(v, dict) else [(None, v)]):
                        if not isinstance(value, bytes):
                            raise ValueError(f"{name}/{f} is not bytes")
                        items.append((ns, name.replace("|", "/") + (f"/{f}" if f else ""), value))
            except _ERRORS as e:
                errors.append(f"{p} blob {blob_id}: {e}")
    return items, errors


def _paths_cb_offline(app_id):
    return sorted((Path.home() / ".tb_server_cache").glob("*/offline.db"))


def _cb_get(con, path: str):
    row = con.execute("SELECT data FROM blobs WHERE path=?", (path,)).fetchone()
    return row[0] if row else None


def _load_cb_offline(paths, old):
    items, errors = [], []
    for p in paths:
        srv = p.parent.name
        try:
            con = sqlite3.connect(str(p))
            try:
                keys = {r[0] for r in con.execute("SELECT key FROM manifest")}
                keys |= set(json.loads(_cb_get(con, f"{srv}/_manifest.json") or "[]"))
                for k in sorted(keys):
                    data = _cb_get(con, f"{srv}/{_cb_path(k)}.json")
                    if data is None:
                        errors.append(f"{p}: key {k} listed but has no data")
                        continue
                    items.append((target_ns(k), k, _json(json.loads(data))))
            finally:
                con.close()
        except _ERRORS as e:
            errors.append(f"{p}: {e}")
    return items, errors


def _load_minio(_paths, old):
    """--from-minio: the old CB bucket with the old MINIO_* envs (lazy import of minio)."""
    endpoint = os.environ.get("MINIO_ENDPOINT", "")
    if not endpoint:
        return [], ["MINIO_ENDPOINT is not set: set MINIO_ENDPOINT, MINIO_ACCESS_KEY, "
                    "MINIO_SECRET_KEY (and MINIO_SECURE) of the old installation"]
    items, errors = [], []
    try:
        from minio import Minio
        client = Minio(endpoint, access_key=os.environ.get("MINIO_ACCESS_KEY", ""),
                       secret_key=os.environ.get("MINIO_SECRET_KEY", ""),
                       secure=os.environ.get("MINIO_SECURE", "").lower() in ("1", "true", "yes"))

        def get(name):
            r = client.get_object(BUCKET, name)
            try:
                return r.read()
            finally:
                r.close()
                r.release_conn()
        for obj in client.list_objects(BUCKET, recursive=True):
            if obj.object_name.endswith("/_manifest.json"):
                srv = obj.object_name[:-len("/_manifest.json")]
                for k in sorted(json.loads(get(obj.object_name))):
                    items.append((target_ns(k), k, _json(json.loads(get(f"{srv}/{_cb_path(k)}.json")))))
    except Exception as e:                # minio/urllib3 raise many types: reported, not hidden
        errors.append(f"minio {endpoint}/{BUCKET}: {type(e).__name__}: {e}")
    return items, errors


_SRC = {"minidictdb": (_paths_minidictdb, _load_minidictdb),
        "filehandler": (_paths_filehandler, _load_filehandler),
        "blobstorage": (_paths_blobstorage, _load_blobstorage),
        "cb_offline": (_paths_cb_offline, _load_cb_offline),
        "minio": (lambda app_id: [f"minio:{os.environ.get('MINIO_ENDPOINT', '?')}/{BUCKET}"],
                  _load_minio)}


def _tried(store) -> set:
    """Sources an earlier run already imported from, completely or in part (specs §19.5 M1).
    One run goes over all SOURCES, so one marker speaks for all of them; minio is separate."""
    if store is None:
        return set()
    done = {n for n in (*SOURCES, "minio")
            if store.meta(f"migrated_{n}") is not None or store.meta(f"partial_{n}") is not None}
    return done | set(SOURCES) if done & set(SOURCES) else done


def run(app_id: str, dry_run: bool = False, from_minio: bool = False) -> int:
    """-> exit code: 1 if a source failed (P5). --dry-run creates nothing (P7)."""
    from .store import now_ms, open_store
    has_db = (tm.data_root() / app_id / "tb_data.db").exists()
    store = open_store(app_id) if (has_db or not dry_run) else None
    old, rc, tried = _OldKey(), 0, _tried(store)
    for name in SOURCES + (("minio",) if from_minio else ()):
        if store is not None and store.meta(f"migrated_{name}") is not None:
            print(f"{name}: already migrated")
            continue
        paths = _SRC[name][0](app_id)
        if not paths:
            print(f"{name}: nothing found")
            continue
        items, errors = _SRC[name][1](paths, old)
        print(f"{name}: {', '.join(map(str, paths))} -> {len(items)} values"
              + (" (dry run)" if dry_run else ""))
        for e in errors:
            print(f"tb data migrate {name}: {e}", file=sys.stderr)
        rc = 1 if errors else rc
        if dry_run:
            continue
        kept, again = 0, name in tried
        with store._tx() as tx:
            for ns, key, value in items:
                if again and tx.con.execute("SELECT 1 FROM kv WHERE ns=? AND key=?",
                                            (ns, key)).fetchone():
                    kept += 1                     # imported before; may be newer or deleted by now
                    continue
                store.set_value(tx, ns, key, value)
            tx.con.execute("INSERT OR REPLACE INTO meta (k, v) VALUES (?, ?)",
                           (f"{'partial' if errors else 'migrated'}_{name}", now_ms()))
        if kept:
            print(f"{name}: {kept} values were already here and stay as they are")
    if rc:
        print("tb data migrate: fix the sources above and run it again, or move them away if you "
              "do not need them; values already in tb_data are not overwritten", file=sys.stderr)
    return rc


def notice(store) -> None:
    """E38: old data without marker -> say once per start which command imports it."""
    if store.path in _noticed:
        return
    found = [n for n in SOURCES if store.meta(f"migrated_{n}") is None and _SRC[n][0](store.app_id)]
    if found:
        _noticed.add(store.path)
        msg = (f"tb_data: old data found ({', '.join(found)}); import it with: "
               f"tb data migrate --app-id {store.app_id}   (preview: --dry-run)")
        print(msg, file=sys.stderr)
        from toolboxv2.tb_logger import get_logger
        get_logger().info(msg)


def manifest(dry_run: bool = False) -> int:
    """E42: remove old keys from tb-manifest.yaml (raw YAML; works without a valid manifest)."""
    from toolboxv2.tb_manifest._fileio import file_lock
    from toolboxv2.tb_manifest.loader import old_keys, read_raw, write_raw
    path = tm.manifest_file()
    raw = read_raw(path) if path.is_file() else {}
    found = old_keys(raw)
    if not found:
        print(f"{path}: no old keys")
        return 0
    print(f"{path}: remove {', '.join(found)}" + (" (dry run)" if dry_run else ""))
    if dry_run:
        return 0
    with file_lock(path):
        bak = path.with_name(path.name + ".bak")
        bak.write_bytes(path.read_bytes())
        for k in found:
            top, key = k.split(".")
            del raw[top][key]
            if not raw[top]:
                del raw[top]
        write_raw(path, raw)
    print(f"written {path}, backup {bak}")
    return 0
