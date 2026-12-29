"""Ways to another node: LAN address, own relay, direct through NAT (specs.md §8).

Whatever way is found ends in a local TCP endpoint; CURVE runs over it between the two hubs.
"""
from __future__ import annotations

import ipaddress
import json
import socket
import threading
import time

import zmq
from zmq.utils.monitor import recv_monitor_message

from toolboxv2.tb_logger import get_logger

from . import settings
from .errors import InviteError, NotReachable
from .nodes import curve
from .relay import PING_S, ask, read_line, splice

PUNCH_S = 4
PUNCH_EVERY_S = 60
FIRST_RETRY_S = 0.1                 # doubles up to 30 s; the first ones must fit into dead_s / 2
_LOG = get_logger().getChild("com")


def own_addresses(port: int, lan: bool) -> list:
    """host:port under which this hub may be reached. Loopback last: a second TB_HOME here."""
    ips = []
    if lan:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            try:
                s.connect(("192.0.2.1", 9))         # sends nothing, only picks the interface
                ips.append(s.getsockname()[0])
            except OSError:
                pass                                # no network
    return [f"{ip}:{port}" for ip in [*ips, "127.0.0.1"]]


def _way(address: str) -> str:
    return "lan" if ipaddress.ip_address(address.rpartition(":")[0]).is_private else "direkt"


def _answers(address: str) -> bool:
    host, _, port = address.rpartition(":")
    try:
        socket.create_connection((host, int(port)), timeout=0.7).close()
        return True
    except OSError:
        return False


def _endpoint(sock) -> str:
    """Local one-time endpoint that leads into an open connection."""
    srv = socket.create_server(("127.0.0.1", 0))
    srv.settimeout(5)

    def serve():
        try:
            conn, _ = srv.accept()
        except OSError:
            sock.close()
            return
        finally:
            srv.close()
        splice(conn, sock)
    threading.Thread(target=serve, name="tb-com-pipe", daemon=True).start()
    return f"tcp://127.0.0.1:{srv.getsockname()[1]}"


def _reusable(port: int = 0):
    s = socket.socket()
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    if hasattr(socket, "SO_REUSEPORT"):
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEPORT, 1)
    s.bind(("0.0.0.0", port))
    return s


def _punch(keys, relay: str, op: str, **fields):
    """Both sides connect to each other's public address from the port the relay saw."""
    ctl, answer = ask(keys, relay, op, sock=_reusable(), **fields)
    port, peer, end = ctl.getsockname()[1], tuple(answer["addr"]), time.monotonic() + PUNCH_S
    try:
        while time.monotonic() < end:
            s = _reusable(port)
            s.settimeout(0.7)
            try:
                s.connect(peer)
                s.settimeout(None)
                return s
            except OSError:
                s.close()
                time.sleep(0.02)
    finally:
        ctl.close()
    return None


def allow_on_relay(keys, relay: str, node: str) -> None:
    def go():
        try:
            ask(keys, relay, "allow", node=node)[0].close()
        except NotReachable as e:
            _LOG.warning("tb_com: new node is not on the relay yet: %s", e)
    threading.Thread(target=go, daemon=True).start()


class Linker:
    """Keeps one link per node alive and looks for a better way."""

    def __init__(self, hub, nid: str):
        self.hub, self.nid = hub, nid
        self.wake, self.stopped = threading.Event(), False
        self.calls = hub.id < nid                   # one side calls over the relay, not both
        threading.Thread(target=self._run, name="tb-com-link", daemon=True).start()

    def kick(self) -> None:
        self.wake.set()

    def stop(self) -> None:
        self.stopped = True
        self.wake.set()

    def _state(self):
        r = self.hub.remotes.get(self.nid)
        return r.best()[1] if r else None

    def _run(self) -> None:
        delay, punch_at, relay = FIRST_RETRY_S, 0.0, self.hub.cfg.relay
        while not self.stopped:
            self.wake.clear()
            try:
                if self._state() in (None, "relay"):
                    self._addresses()
                if self._state() is None and relay and self.calls:
                    self._dial(_endpoint(ask(self.hub.keys, relay, "call", to=self.nid,
                                             mode="pipe")[0]), "relay")
                if self._state() == "relay" and self.calls and time.monotonic() >= punch_at:
                    punch_at = time.monotonic() + PUNCH_EVERY_S
                    if s := _punch(self.hub.keys, relay, "call", to=self.nid, mode="punch"):
                        self._dial(_endpoint(s), "direkt")
            except NotReachable as e:
                _LOG.info("tb_com: %s", e)
            up = self._state()
            delay = FIRST_RETRY_S if up else min(30.0, delay * 2)
            self.wake.wait(PUNCH_EVERY_S if up else delay)

    def _addresses(self) -> None:
        mine = self.hub.addresses()
        node = settings.nodes().get(self.nid)
        for a in [node.address if node else "", *self.hub.state.d["addrs"].get(self.nid, [])]:
            if a and a not in mine and _answers(a) and self._dial(f"tcp://{a}", _way(a)):
                return

    def _dial(self, endpoint: str, way: str) -> bool:
        self.hub.waker.call(lambda: self.hub.dial(self.nid, endpoint, way))
        end = time.monotonic() + 3
        while time.monotonic() < end and not self.stopped:
            if self._state() == way:
                return True
            time.sleep(0.01)
        self.hub.waker.call(lambda: self.hub.forget_dials(self.nid))
        return False


class RelayWait:
    """Stays logged in at the relay so that other nodes can call."""

    def __init__(self, hub):
        self.hub, self.stopped, self.sock = hub, False, None
        self.wake = threading.Event()
        threading.Thread(target=self._run, name="tb-com-relay", daemon=True).start()

    def kick(self) -> None:
        self.wake.set()

    def stop(self) -> None:
        self.stopped = True
        self.wake.set()
        if self.sock:
            self.sock.close()

    def _run(self) -> None:
        delay = 1.0
        while not self.stopped:
            try:
                self.sock, _ = ask(self.hub.keys, self.hub.cfg.relay, "wait")
                self.sock.settimeout(3 * PING_S)
                delay = 1.0
                while not self.stopped:
                    m = read_line(self.sock)
                    if m["op"] == "call":
                        threading.Thread(target=self._accept, args=(m,), daemon=True).start()
            except (NotReachable, OSError, ValueError) as e:
                if not self.stopped:
                    _LOG.warning("tb_com: relay: %s", e)
                    self.wake.clear()
                    self.wake.wait(delay)
                    delay = min(30.0, delay * 2)

    def _accept(self, m: dict) -> None:
        node = settings.nodes().get(m["from"])
        if not (node and not node.blocked) and not self.hub.state.invite_open():
            return
        try:
            if m["mode"] == "punch":
                s = _punch(self.hub.keys, self.hub.cfg.relay, "accept", token=m["token"])
            else:
                s, _ = ask(self.hub.keys, self.hub.cfg.relay, "accept", token=m["token"])
            if s:
                splice(s, socket.create_connection(("127.0.0.1", self.hub.pipe_port)))
        except (NotReachable, OSError) as e:
            _LOG.info("tb_com: %s", e)


def join(keys, inv: dict, ticket: str, name: str) -> dict:
    """Redeem an invitation -> answer of the inviting hub."""
    from .hub import curve_dealer, hang_up
    if inv["until"] <= time.time():
        raise InviteError("Invitation has expired. Ask for a new one: tb com invite")
    ctx, denied = zmq.Context(), False
    try:
        for a in [*inv["addrs"], *(["relay"] if inv["relay"] else [])]:
            if a == "relay":
                try:
                    endpoint = _endpoint(ask(keys, inv["relay"], "call", to=inv["key"], mode="pipe",
                                             ticket=ticket)[0])
                except NotReachable as e:
                    _LOG.info("tb_com: %s", e)
                    continue
            elif _answers(a):
                endpoint = f"tcp://{a}"
            else:
                continue
            s, mon = curve_dealer(ctx, keys, curve(inv["key"]), 10)
            try:
                s.connect(endpoint)
                s.send_multipart([json.dumps({"k": "join", "secret": inv["secret"],
                                              "name": name}).encode(), b""])
                p = zmq.Poller()
                p.register(s, zmq.POLLIN)
                p.register(mon, zmq.POLLIN)
                end = time.monotonic() + 5
                while (left := end - time.monotonic()) > 0:
                    ev = dict(p.poll(left * 1000))
                    if s in ev:
                        h = json.loads(s.recv_multipart()[0])
                        if h["k"] == "refused":
                            raise InviteError(h["why"])
                        if h["k"] == "joined":
                            return h
                    elif mon in ev:
                        denied = recv_monitor_message(mon)["event"] == \
                            zmq.EVENT_HANDSHAKE_FAILED_AUTH or denied
                        break                       # a closed door, or another hub
            except zmq.Again:
                continue                            # gone again before the first word
            finally:
                hang_up(s, mon)
    finally:
        ctx.term()
    if denied:
        raise InviteError("Invitation is unknown, expired or already used. "
                          "Ask for a new one: tb com invite")
    raise NotReachable(
        f"The inviting node {inv['name']!r} does not answer. Is ToolBox running there, is the "
        "invitation unused, and are both in one network (com.listen: lan) or on one relay (com.relay)?")
