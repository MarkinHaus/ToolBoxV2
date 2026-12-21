"""Device key file info_dir()/tb_data.key, DEK wrapping, rekey (specs.md §6, E16-E20, P12)."""
from __future__ import annotations

import base64
import json
import os
from pathlib import Path
from typing import Optional, Tuple

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

from toolboxv2 import tb_manifest as tm

from .errors import DeviceKeyError, IntegrityError

ENV = "TB_DATA_KEY"
FIX = "tb data rekey --old-key-env OLD_TB_DATA_KEY"
SCRYPT = {"n": 2 ** 15, "r": 8, "p": 1}

b64 = lambda b: base64.b64encode(b).decode()
unb64 = base64.b64decode


def key_path() -> Path:
    return tm.info_dir() / "tb_data.key"


def env_secret(name: str = ENV) -> str:
    """os.environ, else TB_HOME/.env (P12)."""
    if os.environ.get(name):
        return os.environ[name]
    from toolboxv2.tb_logger.settings import read_env_file
    return read_env_file(tm.env_file()).get(name, "")


def _kek(secret: str, salt: bytes, n: int, r: int, p: int) -> AESGCM:
    return AESGCM(Scrypt(salt=salt, length=32, n=n, r=r, p=p).derive(secret.encode()))


def _doc(device_key: bytes, secret: str) -> dict:
    if not secret:
        return {"v": 1, "wrapped": False, "key": b64(device_key)}
    salt, nonce = os.urandom(16), os.urandom(12)
    ct = _kek(secret, salt, **SCRYPT).encrypt(nonce, device_key, None)
    return {"v": 1, "wrapped": True, "kdf": "scrypt", **SCRYPT, "salt": b64(salt),
            "nonce": b64(nonce), "ct": b64(ct)}


def _write(path: Path, doc: dict, replace: bool) -> None:
    """Owner-only file via tmp + fsync. Without replace an existing file wins (racing creator)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.{os.getpid()}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(doc, f)
        f.flush()
        os.fsync(f.fileno())
    if replace:
        os.replace(tmp, path)
        return
    try:
        os.link(tmp, path)
    except FileExistsError:
        pass
    finally:
        tmp.unlink()


def _read(path: Path) -> dict:
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
        if doc.get("v") != 1 or not isinstance(doc.get("wrapped"), bool):
            raise ValueError("unknown format")
        need = ("salt", "nonce", "ct", "n", "r", "p") if doc["wrapped"] else ("key",)
        missing = [k for k in need if k not in doc]
        if missing:
            raise ValueError(f"fields missing: {', '.join(missing)}")
        return doc
    except (ValueError, AttributeError) as e:
        raise DeviceKeyError(f"device key file {path} (tb_data.key) is broken ({e}); "
                             f"restore tb_data.key from a backup. It is never recreated "
                             f"while data exists.") from e


def _unlock(doc: dict, secret: str, env_name: str, path: Path) -> bytes:
    if not doc["wrapped"]:
        key = unb64(doc["key"])
    elif not secret:
        raise DeviceKeyError(f"{path} (tb_data.key) is wrapped with {ENV}, but {env_name} is not "
                             f"set (env or TB_HOME/.env). Set it, or if it was changed: {FIX}")
    else:
        try:
            key = _kek(secret, unb64(doc["salt"]), doc["n"], doc["r"], doc["p"]).decrypt(
                unb64(doc["nonce"]), unb64(doc["ct"]), None)
        except InvalidTag:
            raise DeviceKeyError(f"{env_name} does not unlock {path} (tb_data.key). If "
                                 f"{ENV} was changed, unlock with the old one: {FIX}") from None
    if len(key) != 32:
        raise DeviceKeyError(f"device key in {path} (tb_data.key) has the wrong length; "
                             f"restore tb_data.key from a backup")
    return key


def load_device_key(db_exists: bool) -> Tuple[bytes, bool]:
    """(device key, wrapped). Created only when no data exists yet (§6)."""
    path = key_path()
    if not path.exists():
        if db_exists:
            raise DeviceKeyError(f"device key {path} (tb_data.key) is missing, but data exists. "
                                 f"Restore tb_data.key from a backup; it is never recreated.")
        _write(path, _doc(os.urandom(32), env_secret()), replace=False)
    doc = _read(path)
    return _unlock(doc, env_secret() if doc["wrapped"] else "", ENV, path), doc["wrapped"]


def rekey(old_key_env: Optional[str] = None) -> bool:
    """Re-wrap only the key file: unlock with old_key_env (or TB_DATA_KEY), wrap with the
    current TB_DATA_KEY (none = unwrapped). Data stays untouched (E20). -> wrapped now."""
    path = key_path()
    if not path.exists():
        raise DeviceKeyError(f"device key {path} (tb_data.key) does not exist; nothing to rekey")
    doc = _read(path)
    name = old_key_env or ENV
    secret = (os.environ.get(old_key_env, "") if old_key_env else env_secret()) if doc["wrapped"] else ""
    key = _unlock(doc, secret, name, path)
    new = _doc(key, env_secret())
    _write(path, new, replace=True)
    from toolboxv2.tb_logger import AuditLogger
    AuditLogger().log_action("local", "rekey", "tb_data.key", details={"wrapped": new["wrapped"]})
    return new["wrapped"]


# --- DEK wrapping (key ids are part of the AAD) -------------------------------------

def wrap(kek: bytes, dek: bytes, aad: bytes) -> bytes:
    nonce = os.urandom(12)
    return nonce + AESGCM(kek).encrypt(nonce, dek, aad)


def unwrap(kek: bytes, blob: bytes, aad: bytes, what: str) -> bytes:
    try:
        return AESGCM(kek).decrypt(blob[:12], blob[12:], aad)
    except (InvalidTag, ValueError):
        raise IntegrityError(f"{what} cannot be opened with this key (wrong key or tampered); "
                             f"if tb_data.key was replaced, restore the original") from None
