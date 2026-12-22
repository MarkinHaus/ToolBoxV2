"""Value and chunk format (specs.md §5, E15, E22-E24, P13). AES-256-GCM, AAD binds ns + key.

inline: 0x01 | flags | key_id (8) | nonce (12) | GCM(data)          flags bit 0 = zlib
blob:   0x02 | flags | key_id (8) | chunk_size (4), then per chunk len (4) | nonce | GCM
        chunk AAD = aad + index (8) + last (1); big-endian
"""
from __future__ import annotations

import os
import struct
import zlib

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM

from .errors import IntegrityError

INLINE, BLOB, ZLIB = 0x01, 0x02, 0x01
BLOB_HEAD = 14


def aad(ns: str, key: str, key_id: bytes, flags: int) -> bytes:
    return b"tbd1\0" + ns.encode() + b"\0" + key.encode() + b"\0" + key_id + bytes([flags])


def _broken(ns: str, key: str, why: str) -> IntegrityError:
    return IntegrityError(f"value {ns}/{key} failed the integrity check ({why}): tampered, "
                          f"moved to another key or written with another device key")


def key_id_of(data: bytes) -> bytes:
    return bytes(data[2:10])


def seal(dek: bytes, key_id: bytes, ns: str, key: str, data: bytes) -> bytes:
    flags = 0
    packed = zlib.compress(data)
    if len(packed) < len(data):
        data, flags = packed, ZLIB
    nonce = os.urandom(12)
    head = bytes([INLINE, flags]) + key_id + nonce
    return head + AESGCM(dek).encrypt(nonce, data, aad(ns, key, key_id, flags))


def open_value(dek: bytes, ns: str, key: str, blob: bytes) -> bytes:
    if len(blob) < 22 + 16 or blob[0] != INLINE:
        raise _broken(ns, key, "bad header")
    flags = blob[1]
    try:
        data = AESGCM(dek).decrypt(blob[10:22], blob[22:], aad(ns, key, blob[2:10], flags))
    except InvalidTag:
        raise _broken(ns, key, "authentication failed") from None
    return zlib.decompress(data) if flags & ZLIB else data


def blob_head(key_id: bytes, chunk_size: int) -> bytes:
    return bytes([BLOB, 0]) + key_id + struct.pack(">I", chunk_size)


def parse_blob_head(head: bytes, ns: str, key: str):
    """-> (flags, key_id, chunk_size)"""
    if len(head) != BLOB_HEAD or head[0] != BLOB:
        raise _broken(ns, key, "bad blob header")
    return head[1], head[2:10], struct.unpack(">I", head[10:14])[0]


def seal_chunk(aes: AESGCM, base_aad: bytes, index: int, last: bool, data: bytes) -> bytes:
    nonce = os.urandom(12)
    ct = aes.encrypt(nonce, data, base_aad + struct.pack(">QB", index, last))
    return struct.pack(">I", len(ct)) + nonce + ct


def open_chunk(aes: AESGCM, base_aad: bytes, index: int, last: bool, nonce: bytes, ct: bytes,
               ns: str, key: str) -> bytes:
    try:
        return aes.decrypt(nonce, ct, base_aad + struct.pack(">QB", index, last))
    except InvalidTag:
        raise _broken(ns, key, f"chunk {index} failed authentication") from None
