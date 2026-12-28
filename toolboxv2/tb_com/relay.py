"""The relay: brings two nodes together and forwards what they cannot send directly (specs.md §8).

It sees who talks to whom and how much, never the content (CURVE runs between the nodes).
Protocol: one JSON line each way, then either a raw pipe or the peer's public address.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import secrets
import socket
import threading
import time
from pathlib import Path

from .errors import NotReachable
from .nodes import Keys, b64, unb64, write_private

HANDSHAKE_S = 10
PING_S = 20
DEFAULT_PORT = 9010


def _proof(secret_z85: bytes, other: str, nonce: str) -> str:
    """Shows possession of the node key: HMAC with the X25519 secret both sides share."""
    from cryptography.hazmat.primitives.asymmetric.x25519 import X25519PrivateKey, X25519PublicKey
    from zmq.utils import z85
    shared = X25519PrivateKey.from_private_bytes(z85.decode(secret_z85)).exchange(
        X25519PublicKey.from_public_bytes(unb64(other)))
    return hmac.new(shared, b"tb-relay-1" + nonce.encode(), hashlib.sha256).hexdigest()


def read_line(sock) -> dict:
    buf = b""
    while not buf.endswith(b"\n"):
        one = sock.recv(1)                  # byte by byte: what follows belongs to the pipe
        if not one or len(buf) > 4096:
            raise ConnectionError("relay connection closed")
        buf += one
    return json.loads(buf)


def write_line(sock, data: dict) -> None:
    sock.sendall(json.dumps(data).encode() + b"\n")


def splice(a, b) -> None:
    """Copy both ways until one side ends."""
    def copy(src, dst):
        try:
            while data := src.recv(1 << 18):
                dst.sendall(data)
        except OSError:
            pass                            # the other direction broke; end both below
        for s in (src, dst):
            try:
                s.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass                        # already closed
    t = threading.Thread(target=copy, args=(a, b), daemon=True)
    t.start()
    copy(b, a)
    t.join()
    a.close()
    b.close()


def ask(keys: Keys, relay: str, op: str, sock=None, **fields):
    """Node side: log in and send one request -> (socket, first answer)."""
    host, _, port = relay.rpartition(":")
    sock = sock or socket.socket()
    try:
        sock.settimeout(HANDSHAKE_S)
        sock.connect((host, int(port)))
        hello = read_line(sock)
        write_line(sock, {"key": keys.id, "mac": _proof(keys.secret, hello["key"], hello["nonce"]),
                          "op": op, **fields})
        answer = read_line(sock)
    except (OSError, ValueError, KeyError) as e:
        sock.close()
        raise NotReachable(f"Relay {relay} does not answer ({e}). Is `tb com relay` running, and "
                           "is com.relay right?") from e
    if not answer.get("ok"):
        sock.close()
        raise NotReachable(f"Relay {relay}: {answer.get('why', 'refused')}")
    sock.settimeout(None)
    return sock, answer


def allowed(info: Path) -> list:
    file = info / "tb_com_relay.json"
    return json.loads(file.read_text(encoding="utf-8")) if file.exists() else []


def allow(info: Path, node: str) -> None:
    """Also called by `tb com relay allow` while the relay runs: hence the file lock."""
    from toolboxv2.tb_manifest._fileio import file_lock
    file = info / "tb_com_relay.json"
    with file_lock(file):
        write_private(file, json.dumps(sorted({*allowed(info), node})))


class Relay:
    """`tb com relay`. Keeps one file: the keys that may use it."""

    def __init__(self, info: Path, port: int = DEFAULT_PORT, host: str = "0.0.0.0"):
        self.keys = Keys(info / "tb_com_relay.key", paired=False)
        self.info = info
        self.waiting, self.pending, self.tickets = {}, {}, {}
        self.lock = threading.Lock()
        self.server = socket.create_server((host, port))
        self.server.settimeout(1)           # else Ctrl+C is not seen on Windows
        self.port = self.server.getsockname()[1]

    def serve(self) -> None:
        threading.Thread(target=self._ping, daemon=True).start()
        while True:
            try:
                conn, addr = self.server.accept()
            except TimeoutError:
                continue
            except OSError:
                return                      # closed
            threading.Thread(target=self._client, args=(conn, addr), daemon=True).start()

    def close(self) -> None:
        self.server.close()

    def _ping(self) -> None:
        while self.server.fileno() != -1:
            time.sleep(PING_S)
            with self.lock:
                for node, conn in list(self.waiting.items()):
                    self._tell(node, conn, {"op": "ping"})

    def _tell(self, node: str, conn, msg: dict) -> bool:
        try:
            write_line(conn, msg)
            return True
        except OSError:
            self.waiting.pop(node, None)
            return False

    def _client(self, conn, addr) -> None:
        keep = False
        try:
            conn.settimeout(HANDSHAKE_S)
            nonce = b64(secrets.token_bytes(24))
            write_line(conn, {"key": self.keys.id, "nonce": nonce})
            q = read_line(conn)
            if not hmac.compare_digest(q["mac"], _proof(self.keys.secret, q["key"], nonce)):
                return write_line(conn, {"ok": False, "why": "wrong key"})
            keep = self._serve_one(conn, addr, q)
        except (OSError, ValueError, KeyError, TypeError):
            pass                            # broken or foreign client: just hang up
        finally:
            if not keep:
                conn.close()

    def _serve_one(self, conn, addr, q: dict) -> bool:
        """-> True if somebody else owns the connection from now on."""
        node, op = q["key"], q["op"]
        member = node in allowed(self.info)
        if op == "accept":
            with self.lock:
                other = self.pending.pop(q["token"], None)
            if other is None or other["to"] != node:
                write_line(conn, {"ok": False, "why": "call is over"})
                return False
            other.update(conn2=conn, addr2=addr)
            other["event"].set()
            return True
        if op == "call":
            with self.lock:
                ticket = self.tickets.get(q.get("ticket"))
                guest = ticket and ticket[0] == q["to"] and ticket[1] > time.time()
                if guest:
                    del self.tickets[q["ticket"]]
            if member or guest:
                return self._call(conn, addr, node, q)
        if not member:
            write_line(conn, {"ok": False, "why": "this node is not allowed here. "
                                                  f"On the relay: tb com relay allow {node}"})
            return False
        if op == "wait":
            write_line(conn, {"ok": True})
            conn.settimeout(HANDSHAKE_S)
            with self.lock:
                old = self.waiting.pop(node, None)
                self.waiting[node] = conn
            if old:
                old.close()
            return True
        answer = {"ok": True}
        if op == "allow":
            allow(self.info, q["node"])
        elif op == "ticket":
            with self.lock:
                self.tickets = {k: v for k, v in self.tickets.items() if v[1] > time.time()}
                self.tickets[q["ticket"]] = (node, q["until"])
                answer["waiting"] = node in self.waiting
        write_line(conn, answer)
        return False

    def _call(self, conn, addr, node: str, q: dict) -> bool:
        token = b64(secrets.token_bytes(18))
        call = {"to": q["to"], "event": threading.Event()}
        with self.lock:
            target = self.waiting.get(q["to"])
            self.pending[token] = call
            told = target and self._tell(q["to"], target, {
                "op": "call", "from": node, "token": token, "mode": q["mode"]})
        if not told or not call["event"].wait(HANDSHAKE_S):
            with self.lock:
                self.pending.pop(token, None)
            write_line(conn, {"ok": False, "why": "the other node is not connected to this relay"})
            return False
        other = call["conn2"]
        write_line(conn, {"ok": True, "addr": call["addr2"]})
        write_line(other, {"ok": True, "addr": addr})
        if q["mode"] == "pipe":
            for s in (conn, other):
                s.settimeout(None)
            splice(conn, other)
        else:
            time.sleep(6)                   # keep both NAT entries while they connect directly
            other.close()
            return False
        return True
