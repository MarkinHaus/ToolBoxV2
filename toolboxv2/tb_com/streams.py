"""Large data in chunks: window, checksum, continue after a break (specs.md §5)."""
from __future__ import annotations

import hashlib
import io
import queue
import secrets
import threading

from toolboxv2.tb_logger import get_logger

from .errors import NotReachable, NoWorker, StreamBroken

CHUNK = 1024 * 1024
WINDOW = 8
_LOG = get_logger().getChild("com")


class _Out:
    def __init__(self, peer: str):
        self.peer, self.events = peer, queue.SimpleQueue()


class Stream(io.RawIOBase):
    """What an on_stream callback reads from; `offset` says where the data starts."""

    def __init__(self, owner, head: dict):
        super().__init__()
        self._o, self.id, self.sender = owner, head["i"], head["f"]
        self.stream_name, self.offset = head["n"], head["o"]
        self._q, self._early, self._next = queue.SimpleQueue(), {}, 0
        self._hash, self._buf, self._taken, self.finished = hashlib.sha256(), memoryview(b""), 0, False
        self.why = None

    def readable(self) -> bool:
        return True

    def _put(self, h: dict, body) -> None:
        """I/O thread. Chunks may overtake each other while the way to the node changes."""
        self._early[h["n"]] = (h, body)
        while self._next in self._early:
            self._q.put(self._early.pop(self._next))
            self._next += 1

    def readinto(self, b) -> int:
        if self.finished:
            return 0
        while not self._buf:
            if self._taken:                         # consumed completely: only now confirm it
                self._o.com._post({"k": "dir", "x": "ack", "t": self.sender, "i": self.id,
                                   "n": self._taken})
                self._taken = 0
            h, body = self._q.get()
            if h is None:
                raise StreamBroken(f"Stream {self.stream_name!r} ended early: {body}", self.offset)
            if "sha" in h:
                if h["sha"] != self._hash.hexdigest():
                    self.why = "checksum differs"
                    raise StreamBroken(f"Stream {self.stream_name!r}: checksum differs", self.offset)
                self.finished = True
                return 0
            self._hash.update(body)
            self._buf, self._taken = memoryview(body), len(body)
        n = min(len(b), len(self._buf))
        b[:n] = self._buf[:n]
        self._buf = self._buf[n:]
        self.offset += n
        return n


class Streams:

    def __init__(self, com):
        self.com, self.out, self.inc = com, {}, {}

    # ------------------------------------------------------------ sending

    def send(self, to: str, name: str, reader, offset: int) -> int:
        """-> offset after the last byte, once the receiver has everything and it matches."""
        if offset:
            reader.seek(offset)
        sid, out = secrets.token_hex(16), None
        try:
            to = self.com._direct("open", to, name, b"", s=sid, o=offset)
        except NoWorker as e:
            raise NotReachable(str(e)) from None
        self.out[sid] = out = _Out(to)
        digest, n, flying, done = hashlib.sha256(), 0, 0, offset

        def event(block: bool) -> bool:
            nonlocal flying, done
            try:
                kind, value = out.events.get(block)
            except queue.Empty:
                return False
            if kind == "broken":
                raise StreamBroken(f"Stream {name!r} to {to} broke: {value}. "
                                   f"Continue with offset={done}", done)
            if kind == "fin":
                return True
            flying, done = flying - 1, done + value
            return False
        try:
            while data := _read_full(reader):
                while event(False) or not out.events.empty():
                    pass
                while flying >= WINDOW:
                    event(True)
                digest.update(data)
                self.com._post({"k": "dir", "x": "chunk", "t": to, "i": sid, "n": n}, data)
                n, flying = n + 1, flying + 1
                self.com._alive()
            self.com._post({"k": "dir", "x": "chunk", "t": to, "i": sid, "n": n,
                            "sha": digest.hexdigest()})
            while not event(True):
                pass
            return done
        except BaseException as e:
            if not isinstance(e, StreamBroken) and not self.com.closed:
                self.com._post({"k": "dir", "x": "stop", "t": to, "i": sid, "w": "sender failed"})
            raise
        finally:
            del self.out[sid]

    # ------------------------------------------------------------ receiving

    def receive(self, h: dict, body) -> None:
        """I/O thread."""
        x, i = h["x"], h["i"]
        if x == "open":
            handler = self.com.handlers.get(("stream", h["n"]))
            if handler is None:
                self.com._send({"k": "dir", "x": "undeliv", "t": h["f"], "i": i, "w": "no_name"})
                return
            st = Stream(self, {**h, "i": h["s"]})
            self.inc[(h["f"], h["s"])] = st
            threading.Thread(target=self._serve, args=(st, handler), name="tb-com-stream",
                             daemon=True).start()
            self.com._send({"k": "dir", "x": "ok", "t": h["f"], "i": i, "v": self.com.address})
        elif x == "chunk":
            st = self.inc.get((h["f"], i))
            if st:
                st._put(h, body)
            else:
                self.com._send({"k": "dir", "x": "stop", "t": h["f"], "i": i,
                                "w": "the receiver has stopped reading"})
        elif x in ("ack", "fin", "stop"):
            out = self.out.get(i)
            if out and out.peer == h["f"]:
                out.events.put({"ack": ("ack", h.get("n")), "fin": ("fin", None),
                                "stop": ("broken", h.get("w"))}[x])
            elif x == "stop" and (h["f"], i) in self.inc:
                self.inc[(h["f"], i)]._q.put((None, h["w"]))

    def _serve(self, st: Stream, handler) -> None:
        from .client import run_callback
        why = "the receiver has stopped reading"
        try:
            run_callback(*handler, st)
            if not st.finished and not st._buf and st.why is None:
                st.read(1)                          # reader took all bytes but not the end mark
        except StreamBroken as e:
            why = st.why or str(e)
            _LOG.warning("tb_com: %s", e)
        except Exception as e:
            why = f"the receiver failed ({type(e).__name__})"
            _LOG.exception("tb_com: stream callback failed")
        finally:
            self.inc.pop((st.sender, st.id), None)
        done = {"x": "fin"} if st.finished else {"x": "stop", "w": why}
        self.com._post({"k": "dir", "t": st.sender, "i": st.id, **done})

    # ------------------------------------------------------------ breaks

    def undelivered(self, h: dict) -> None:
        out = self.out.get(h["i"])
        if out:
            out.events.put(("broken", h["w"]))

    def broken(self, why: str, peer: str = "") -> None:
        """Streams with this process or node (prefix) end; "" = everything not in-process."""
        for out in list(self.out.values()):
            if out.peer.startswith(peer) and out.peer != self.com.address:
                out.events.put(("broken", why))
        for (sender, _), st in list(self.inc.items()):
            if sender.startswith(peer) and sender != self.com.address:
                st._q.put((None, why))


def _read_full(reader) -> bytes:
    """One full chunk even from pipes and sockets."""
    data = reader.read(CHUNK)
    while data and len(data) < CHUNK and (more := reader.read(CHUNK - len(data))):
        data += more
    return data
