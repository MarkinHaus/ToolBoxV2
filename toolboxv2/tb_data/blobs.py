"""Large values as encrypted files blobs/<uuid4> in chunks (specs.md §5.2, E14, E23, E24)."""
from __future__ import annotations

import io
import os
import struct
import uuid
from pathlib import Path
from typing import Callable

from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from . import crypto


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
        self.ns, self.key, self.f = ns, key, open(path, "rb")
        flags, key_id, _ = crypto.parse_blob_head(self.f.read(crypto.BLOB_HEAD), ns, key)
        self.aes, self.aad = AESGCM(dek_for(key_id)), crypto.aad(ns, key, key_id, flags)
        self.index, self.buf = 0, b""
        self.cur = self._raw()
        if self.cur is None:
            raise crypto._broken(ns, key, "blob has no chunks")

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
        while (n is None or n < 0 or len(self.buf) < n) and self.cur is not None:
            self.buf += self._next()
        if n is None or n < 0:
            out, self.buf = self.buf, b""
        else:
            out, self.buf = self.buf[:n], self.buf[n:]
        return out

    def close(self):
        self.f.close()
        super().close()


def remove(folder: Path, name: str) -> None:
    (Path(folder) / name).unlink(missing_ok=True)


def orphans(folder: Path, referenced: set) -> list:
    """Files in blobs/ that no row references (incl. left-over .tmp), for `status --fix`."""
    return sorted(p for p in Path(folder).iterdir() if p.is_file() and p.name not in referenced)

