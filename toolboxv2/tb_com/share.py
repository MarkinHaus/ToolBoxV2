"""Shared state: wires a tb_data namespace to channels and streams (specs.md §9).

tb_com carries packages; which version wins is decided by tb_data alone (E11).
"""
from __future__ import annotations

import io
import json
import tempfile
import threading

from toolboxv2.tb_logger import get_logger

from .errors import ComError, NotAllowed

GATHER_S = 0.05
SPOOL = 4 * 1024 * 1024         # packages up to this size stay in RAM
HEAD = 512                      # bytes of the first line: JSON, filled up with blanks
_LOG = get_logger().getChild("com")


class Share:
    """Keeps one namespace equal on this and the given nodes until close()."""

    def __init__(self, com, store, namespace: str, nodes: list):
        self.com, self.store, self.ns = com, store, namespace
        self.name = f"share.{namespace}"                # channel, stream and right have one name
        self.nodes = {com._name(n): None for n in nodes}
        self._ids = {n.id: n.name for n in _known().values() if n.name in self.nodes}
        self._marks = store.namespace("tb_com.share")   # how far we have each device's changes
        self._timer, self._lock, self._pull = None, threading.Lock(), threading.Lock()
        self.closed = False
        com.openchannel(self.name, self._message, reach="global", hidden=True)
        com.on_stream(self.name, self._package, reach="global")
        com.on_node(self._node)
        self._watch = store.namespace(namespace).watch("", self._changed)
        self._tell("ask")
        self._tell("changed")                           # what we already hold: the others may be waiting

    def close(self) -> None:
        self.closed = True
        self._watch.close()
        self.com.closechannel(self.name)
        self.com._unregister("stream", self.name)

    # this side changed ------------------------------------------------

    def _changed(self, change) -> None:
        if change.origin == "import":
            return                                      # came from a node: no echo
        with self._lock:
            if self._timer is None:                     # gather a burst into one package
                self._timer = threading.Timer(GATHER_S, self._flush)
                self._timer.daemon = True
                self._timer.start()

    def _flush(self) -> None:
        with self._lock:
            self._timer = None
        self._tell("changed")

    def _tell(self, what: str, to=None) -> None:
        if self.closed or self.com.closed:
            return
        for address in ([to] if to else [f"tb://{i}" for i in self._ids]):
            try:
                self.com.send(self.name, {"what": what, "device": self.store.device_id}, to=address)
            except NotAllowed as e:
                _LOG.warning("tb_com: share %s: %s", self.ns, e)
            except ComError as e:
                _LOG.info("tb_com: share %s: %s", self.ns, e)   # offline: _node catches up

    # the other side ---------------------------------------------------

    def _node(self, address: str, up: bool) -> None:
        if up and address.removeprefix("tb://") in self._ids:
            self._tell("ask", address)
            self._tell("changed", address)

    def _message(self, m) -> None:
        if m.sender.removeprefix("tb://").partition("/")[0] not in self._ids:
            return
        what = m.data["what"]
        if what == "ask":                               # they want to know: we are here
            self._tell("changed", m.sender)
        elif what == "changed":
            mark = self._marks.get(f"{m.data['device']}/{self.ns}")
            self.com.send(self.name, {"what": "want", "device": self.store.device_id,
                                      "since": int(mark) if mark else None}, to=m.sender)
        elif what == "want":
            threading.Thread(target=self._send_package, args=(m.sender, m.data["since"]),
                             daemon=True).start()

    def _send_package(self, to: str, since) -> None:
        from toolboxv2.tb_data import SinceTooOld
        # A file, not RAM: a package can hold large files. Next to the store, because /tmp may be RAM.
        with tempfile.SpooledTemporaryFile(SPOOL, dir=self.store.blob_dir, suffix=".tmp") as buf:
            try:
                buf.write(b" " * HEAD + b"\n")          # the key is only known after the export
                try:
                    info = self.store.export(buf, namespaces=[self.ns], since=since)
                except SinceTooOld:
                    info = self.store.export(buf, namespaces=[self.ns])
                if since is not None and info.count == 0:
                    return
                buf.seek(0)
                buf.write(json.dumps({"key": info.package_key, "seq": info.until_seq,
                                      "device": self.store.device_id}).encode().ljust(HEAD))
                buf.seek(0)
                self.com.send_stream(to, self.name, buf)
            except ComError as e:
                _LOG.info("tb_com: share %s: %s", self.ns, e)
            except OSError as e:
                _LOG.error("tb_com: share %s: package not sent: %s", self.ns, e)

    def _package(self, stream) -> None:
        if stream.sender.removeprefix("tb://").partition("/")[0] not in self._ids:
            return
        src = io.BufferedReader(stream, 1 << 20)
        head = json.loads(src.readline())
        key = f"{head['device']}/{self.ns}"
        with self._pull:
            if head["seq"] > int(self._marks.get(key) or -1):
                self.store.import_(src, head["key"])    # twice would turn our newer value into a conflict
            src.read()                                  # tar padding, so that the checksum counts
            self._marks.update(key, lambda old: str(max(int(old or 0), head["seq"])).encode())


def _known() -> dict:
    from .settings import nodes
    return nodes()


def share(com, store, namespace: str, nodes: list) -> Share:
    """Changes in `namespace` appear on every named node, in both directions."""
    return Share(com, store, namespace, nodes)
