"""Node key, invitations and small hub state (specs.md §7)."""
from __future__ import annotations

import base64
import hashlib
import json
import os
import secrets
import time
from pathlib import Path

import zmq
from zmq.utils import z85

from .errors import ComKeyError, InviteError

INVITE_S = 600
SCHEME = "tb://"


def b64(raw: bytes) -> str:
    return base64.urlsafe_b64encode(raw).decode().rstrip("=")


def unb64(text: str) -> bytes:
    return base64.urlsafe_b64decode(text + "=" * (-len(text) % 4))


def node_id(z85_public: bytes) -> str:
    return b64(z85.decode(z85_public))


def curve(node: str) -> bytes:
    return z85.encode(unb64(node))


def split(address: str):
    """tb://<node>/<process> -> (node, process or '')"""
    node, _, proc = address.removeprefix(SCHEME).partition("/")
    return node, proc


def patient(write) -> None:
    """Windows refuses to replace a file while somebody reads it: try again for a second."""
    end = time.monotonic() + 1
    while True:
        try:
            return write()
        except PermissionError:
            if os.name != "nt" or time.monotonic() > end:
                raise
            time.sleep(0.01)


def write_private(path: Path, text: str) -> None:
    """Atomic write, readable by the owner only."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{secrets.token_hex(4)}.tmp")
    fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        f.write(text)
    patient(lambda: os.replace(tmp, path))


class Keys:
    """CURVE key pair of this TB_HOME. Created once, never silently replaced."""

    def __init__(self, path: Path, paired: bool):
        from toolboxv2.tb_manifest._fileio import file_lock
        with file_lock(path):
            if not path.exists():
                if paired:
                    raise ComKeyError(
                        f"{path} is missing, but the manifest lists paired nodes that know the old "
                        "key. Restore the file, or remove com.nodes and pair again (tb com invite)")
                pub, sec = zmq.curve_keypair()
                write_private(path, f"{pub.decode()}\n{sec.decode()}\n")
        if os.name != "nt" and path.stat().st_mode & 0o077:
            raise ComKeyError(f"{path} is readable by other users. Fix: chmod 600 {path}")
        try:
            pub, sec = path.read_text(encoding="utf-8").split()
            if zmq.curve_public(sec.encode()).decode() != pub:
                raise ValueError("public and secret key do not match")
        except (ValueError, zmq.ZMQError, UnicodeDecodeError) as e:
            raise ComKeyError(f"{path} is damaged ({e}). Restore it from a backup, or delete it and "
                              "com.nodes and pair again (tb com invite)") from e
        self.public, self.secret = pub.encode(), sec.encode()
        self.id = node_id(self.public)


class State:
    """info_dir()/tb_com.json: invitations, last addresses, time table. Only the hub writes."""

    def __init__(self, path: Path):
        self.path = path
        self.d = {"invites": {}, "addrs": {}, "times": {}}
        self.dirty = False
        if path.exists():
            self.d.update(json.loads(path.read_text(encoding="utf-8")))

    def save(self) -> None:
        if self.dirty:
            write_private(self.path, json.dumps(self.d))
            self.dirty = False

    def add_invite(self, rights: dict) -> tuple:
        secret, until = secrets.token_bytes(32), time.time() + INVITE_S
        self.d["invites"][hashlib.sha256(secret).hexdigest()] = {"until": until, "rights": rights}
        self.dirty = True
        self.save()
        return secret, until

    def invite_open(self) -> bool:
        return any(i["until"] > time.time() for i in list(self.d["invites"].values()))

    def use_invite(self, secret: str) -> dict:
        """-> rights. One use only; expired and unknown look the same from outside."""
        inv = self.d["invites"].pop(hashlib.sha256(unb64(secret)).hexdigest(), None)
        self.dirty = True
        self.save()
        if inv is None or inv["until"] <= time.time():
            raise InviteError("Invitation is unknown, expired or already used. "
                              "Ask for a new one: tb com invite")
        return inv["rights"]

    def add_time(self, func: str, node: str, seconds: float) -> None:
        runs = self.d["times"].setdefault(f"{node}/{func}", [])
        runs.append(round(seconds, 4))
        del runs[:-20]
        self.dirty = True

    def standard(self, func: str, node: str):
        runs = sorted(self.d["times"].get(f"{node}/{func}", []))
        return runs[len(runs) // 2] if runs else None


def encode_invite(data: dict) -> str:
    return "tbc1-" + b64(json.dumps(data, separators=(",", ":")).encode())


def decode_invite(text: str) -> dict:
    try:
        if not text.startswith("tbc1-"):
            raise ValueError("wrong prefix")
        d = json.loads(unb64(text.strip()[5:]))
        curve(d["key"]), unb64(d["secret"]), list(d["addrs"]), d["name"], d["relay"]
        return d
    except (ValueError, KeyError, TypeError) as e:
        raise InviteError(f"This is not a complete invitation ({e}). Copy the whole tbc1-… text") from e
