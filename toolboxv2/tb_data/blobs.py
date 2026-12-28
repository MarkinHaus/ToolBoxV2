"""Large values as encrypted files blobs/<uuid4> in chunks (specs.md §5.2, E14, E23, E24)."""
from __future__ import annotations

import io
import os
import struct
import time
import uuid
from pathlib import Path
from typing import Callable

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import crypto
from .errors import IntegrityError


TMP_AGE_S = 3600


class BlobMissing(IntegrityError):
    """Blob file is gone: replaced since the row was read (read the row again), or lost."""


class BlobWriter:
    """Encrypts into blobs/<uuid4>.tmp; finish() -> fsync, rename, file name."""

    def __init__(self, folder: Path, dek: bytes, key_id: bytes, ns: str, key: str, chunk_size: int):
        self.name = str(uuid.uuid4())
        self.folder = Path(folder)
        self.tmp = self.folder / f"{self.name}.tmp"
        self.aes, self.size, self.index, self.chunk = AESGCM(dek), 0, 0, chunk_size
        self.aad = crypto.aad(ns, key, key_id, 0)
        self.buf = bytearray()
        self.f = open(self.tmp, "wb")
        self.f.write(crypto.blob_head(key_id, chunk_size))

    def write(self, data) -> int:
        mv = memoryview(data).cast("B")
        self.size += len(mv)
        while len(mv):                              # a full chunk waits for more data (`last` bit)
            if len(self.buf) == self.chunk:
                self._emit(bytes(self.buf), False)
                self.buf = bytearray()
            take = min(self.chunk - len(self.buf), len(mv))
            self.buf += mv[:take]
            mv = mv[take:]
        return len(data)

    def _emit(self, data: bytes, last: bool):
        self.f.write(crypto.seal_chunk(self.aes, self.aad, self.index, last, data))
        self.index += 1

    def finish(self) -> str:
        self._emit(bytes(self.buf), True)
        self.buf = bytearray()
        self.f.flush()
        os.fsync(self.f.fileno())
        self.f.close()
        os.replace(self.tmp, self.folder / self.name)
        return self.name

    def abort(self):
        self.f.close()
        self.tmp.unlink(missing_ok=True)


class BlobReader(io.RawIOBase):
    """File-like reader; every chunk is checked (order, completeness, last bit)."""

    def __init__(self, path: Path, dek_for: Callable[[bytes], bytes], ns: str, key: str):
        self.f = None
        try:
            self.f = open(path, "rb")
        except FileNotFoundError:
            raise BlobMissing(f"value {ns}/{key}: blob file {path} is missing") from None
        self.ns, self.key, self.size = ns, key, None       # size: set by Namespace.open_reader
        try:
            flags, key_id, _ = crypto.parse_blob_head(self.f.read(crypto.BLOB_HEAD), ns, key)
            self.aes, self.aad = AESGCM(dek_for(key_id)), crypto.aad(ns, key, key_id, flags)
            self.index, self.buf, self.pos = 0, b"", 0
            self.cur = self._raw()
            if self.cur is None:
                raise crypto._broken(ns, key, "blob has no chunks")
        except BaseException:
            self.close()
            raise

    def _raw(self):
        head = self.f.read(16)
        if not head:
            return None
        n = struct.unpack(">I", head[:4])[0] if len(head) == 16 else -1
        ct = self.f.read(n) if n >= 0 else b""
        if n < 16 or len(ct) != n:
            raise crypto._broken(self.ns, self.key, "blob file is cut off")
        return head[4:], ct

    def _next(self) -> bytes:
        if self.cur is None:
            return b""
        nxt = self._raw()
        plain = crypto.open_chunk(self.aes, self.aad, self.index, nxt is None, *self.cur,
                                  self.ns, self.key)
        self.index, self.cur = self.index + 1, nxt
        return plain

    def readable(self):
        return True

    def read(self, n: int = -1) -> bytes:
        """n bytes (less only at the end); linear in the size, whatever n is."""
        left = float("inf") if n is None or n < 0 else n
        parts = []
        while left > 0:
            if self.pos == len(self.buf):
                if self.cur is None:
                    break
                self.buf, self.pos = self._next(), 0
            end = min(len(self.buf), self.pos + left)
            parts.append(self.buf[self.pos:end])
            left -= end - self.pos
            self.pos = end
        return parts[0] if len(parts) == 1 else b"".join(parts)

    def close(self):
        if self.f is not None:
            self.f.close()
        super().close()


def remove(folder: Path, name: str) -> bool:
    """False: still open in a reader (Windows refuses to delete it); try again later."""
    try:
        (Path(folder) / name).unlink(missing_ok=True)
        return True
    except PermissionError:
        return False


def orphans(folder: Path, referenced: set) -> list:
    """Files in blobs/ that no row references, for `status --fix`. A .tmp counts once nobody
    wrote to it for TMP_AGE_S: before that a writer may still be at work."""
    def stale(p):
        return p.suffix != ".tmp" or time.time() - p.stat().st_mtime > TMP_AGE_S
    return sorted(p for p in Path(folder).iterdir()
                  if p.name not in referenced and p.is_file() and stale(p))

