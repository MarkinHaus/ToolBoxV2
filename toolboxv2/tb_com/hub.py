"""The hub: one per TB_HOME, a thread in the process that holds the file lock (specs.md §2).

Wire format, everywhere: [header as JSON, body]. The hub reads headers only, never bodies.
It keeps no messages: subscriptions, functions and links are re-announced after a change of hub.
"""
from __future__ import annotations

import ipaddress
import json
import os
import queue
import re
import threading
import time
from collections import deque

import zmq
from zmq.utils import z85

from toolboxv2.tb_logger import get_logger

from . import settings
from .errors import ComError, InviteError
from .link import Linker, RelayWait, allow_on_relay, own_addresses
from .nodes import SCHEME, State, b64, curve, node_id, split, write_private

LEVELS = ("prozess", "lokal", "netzwerk", "global")
CHUNK = 1024 * 1024
YOUNG_S = 1.5                       # after a crash of the old hub: wait for everybody to re-announce
WAYS = {"lan": 0, "direkt": 1, "relay": 2}
NEEDS = {"msg": "channel", "run": "run", "open": "stream"}      # first contact -> right (§7)
ANSWER = ("msg", "run", "open", "ask", "cancel", "chunk")       # sender must learn: not delivered
_LOG = get_logger().getChild("com")


def level(reach: str) -> int:
    try:
        return LEVELS.index(reach)
    except ValueError:
        raise ValueError(f"reach must be one of {LEVELS}, got {reach!r}") from None


def audit(action: str, details: dict, status: str = "SUCCESS") -> None:
    from toolboxv2.tb_logger import AuditLogger
    AuditLogger().log_action("local", action, "tb_com", status=status, details=details)


class Waker:
    """Thread-safe `call(fn)` into a zmq poll loop."""

    def __init__(self, ctx):
        self.q, self.lock = queue.SimpleQueue(), threading.Lock()
        self.rx, self.tx = ctx.socket(zmq.PAIR), ctx.socket(zmq.PAIR)
        addr = f"inproc://wake-{id(self)}"
        self.rx.bind(addr)
        self.tx.connect(addr)

    def call(self, fn) -> None:
        self.q.put(fn)
        with self.lock:
            if not self.tx.closed:
                try:
                    self.tx.send(b"", zmq.NOBLOCK)
                except zmq.Again:
                    pass            # enough wake-ups are already waiting

    def run(self) -> None:
        try:
            while True:
                self.rx.recv(zmq.NOBLOCK)
        except zmq.Again:
            pass
        while not self.q.empty():
            self.q.get()()

    def close(self) -> None:
        with self.lock:
            self.tx.close(0)
        self.rx.close(0)


def curve_dealer(ctx, keys, server: bytes, heartbeat_s: float):
    """DEALER to a hub -> (socket, monitor socket). The monitor reports the disconnect."""
    s = ctx.socket(zmq.DEALER)
    s.linger = 500
    s.curve_publickey, s.curve_secretkey, s.curve_serverkey = keys.public, keys.secret, server
    s.reconnect_ivl = -1            # refused or lost: the pipe is gone and a blocking send would
    s.sndtimeo = 0                  # wait forever. zmq.Again = not connected (any more)
    _heartbeat(s, heartbeat_s)
    return s, s.get_monitor_socket(GONE)


GONE = (zmq.EVENT_DISCONNECTED | zmq.EVENT_CLOSED | zmq.EVENT_HANDSHAKE_FAILED_NO_DETAIL
        | zmq.EVENT_HANDSHAKE_FAILED_PROTOCOL | zmq.EVENT_HANDSHAKE_FAILED_AUTH)


def hang_up(sock, monitor, linger: int = 0) -> None:
    """Close a dealer and its monitor; a forgotten monitor would block ctx.term()."""
    sock.disable_monitor()
    monitor.close(0)
    sock.close(linger)


class Door(threading.Thread):
    """Answers libzmq's question who may finish the CURVE handshake (ZAP, RFC 27).

    A plain thread instead of zmq.auth: that one needs asyncio, and on Windows also tornado."""

    def __init__(self, ctx, allowed):
        super().__init__(name="tb-com-door", daemon=True)
        self.allowed, self.stopped = allowed, False
        self.sock = ctx.socket(zmq.REP)
        self.sock.linger, self.sock.rcvtimeo = 0, 200
        self.sock.bind("inproc://zeromq.zap.01")
        self.start()

    def run(self) -> None:
        while not self.stopped:
            try:
                version, request, _, _, _, mechanism, *proof = self.sock.recv_multipart()
            except zmq.Again:
                continue
            key, ok = b"", False
            try:
                if mechanism == b"CURVE":
                    key = z85.encode(proof[0])
                    ok = self.allowed(key)
            except Exception:
                _LOG.exception("tb_com: could not check a key, it stays out")
            self.sock.send_multipart([version, request, b"200" if ok else b"400", b"",
                                      key if ok else b"", b""])
        self.sock.close()

    def stop(self) -> None:
        self.stopped = True
        self.join()


def _heartbeat(sock, dead_s: float) -> None:
    sock.heartbeat_ivl = max(100, int(dead_s * 250))        # libzmq's own thread, independent
    sock.heartbeat_timeout = max(300, int(dead_s * 500))    # of busy Python code


class Conn:
    """One connection: a ROUTER peer (rid) or a dialled DEALER link (rid None)."""

    def __init__(self, sock, rid=None):
        self.sock, self.rid, self.gone = sock, rid, False
        self.backlog = deque()
        self.monitor = None

    def put(self, head: dict, body=b"", must: bool = True) -> bool:
        """must=False: may expire when the receiver is too slow (channels only)."""
        return self._put(json.dumps(head).encode(), body, must)

    def _put(self, raw: bytes, body, must: bool) -> bool:
        if self.gone or (self.backlog and not must):
            return False
        if not self.backlog and self._send(raw, body):
            return True
        if must and not self.gone:
            self.backlog.append((raw, body))
            return True
        return False

    def _send(self, raw, body) -> bool:
        parts = [raw, body] if self.rid is None else [self.rid, raw, body]
        try:
            self.sock.send_multipart(parts, zmq.NOBLOCK, copy=False)
            return True
        except zmq.Again:
            return False
        except zmq.ZMQError as e:
            if e.errno != zmq.EHOSTUNREACH:         # errno.EHOSTUNREACH is another number on Windows
                raise
            self.gone = True
            return False

    def flush(self) -> None:
        while self.backlog and self._send(*self.backlog[0]):
            self.backlog.popleft()


class Proc:
    def __init__(self, conn: Conn, name: str, app: str):
        self.conn, self.name, self.app, self.load = conn, name, app, 0
        self.channel, self.run, self.stream = {}, {}, {}        # name -> options with "r" (level)


class Remote:
    """A paired node as the hub sees it."""

    def __init__(self, nid: str):
        self.id, self.links, self.since = nid, {}, {}
        self.adv = {"subs": {}, "hidden": [], "funcs": {}}
        self.lost_at, self.lost = time.monotonic(), False

    def best(self):
        """-> (conn, way) or (None, None)"""
        return min(self.links.items(), key=lambda kv: WAYS[kv[1]], default=(None, None))

    @property
    def level(self) -> int:
        return 2 if self.best()[1] == "lan" else 3


class Hub(threading.Thread):

    def __init__(self, info, keys, lock_file, on_exit):
        super().__init__(name="tb-com-hub", daemon=True)
        self.info, self.keys, self.lock_file, self.on_exit = info, keys, lock_file, on_exit
        self.id, self.cfg = keys.id, settings.load()
        self.state = State(info / "tb_com.json")
        self.port_file = info / "tb_com.port"
        old = self.port_file.read_text().split() if self.port_file.exists() else []
        self.young_until = time.monotonic() + YOUNG_S if old[1:2] == ["up"] else 0.0
        self.ctx = zmq.Context()
        self.waker = Waker(self.ctx)
        self.rejected = {}
        self.door = Door(self.ctx, self.may_enter)  # before bind: without it libzmq lets anybody in
        self.front, self.pipe = self._router(), self._router()
        host = "0.0.0.0" if self.cfg.listen == "lan" else "127.0.0.1"
        self.port = self._bind(host, int(old[0]) if old else 0)
        self.pipe_port = self.pipe.bind_to_random_port("tcp://127.0.0.1")
        self.poller = zmq.Poller()
        for s in (self.front, self.pipe, self.waker.rx):
            self.poller.register(s, zmq.POLLIN)
        self.conns, self.procs, self.remotes, self.linkers = {}, {}, {}, {}
        self.links = {}                             # DEALER socket -> (Conn, node id, way)
        self.known, self.adv_dirty = None, True
        self.stopping = threading.Event()
        write_private(self.port_file, f"{self.port} up")
        self.relay_wait = RelayWait(self) if self.cfg.relay else None

    def _router(self):
        s = self.ctx.socket(zmq.ROUTER)
        s.linger, s.router_mandatory = 500, True
        s.sndhwm = s.rcvhwm = self.cfg.queue
        s.maxmsgsize = max(CHUNK, self.cfg.max_message) + 64 * 1024
        s.curve_server, s.curve_secretkey = True, self.keys.secret
        _heartbeat(s, self.cfg.dead_s)
        return s

    def _bind(self, host: str, last: int) -> int:
        if self.cfg.port:
            try:
                self.front.bind(f"tcp://{host}:{self.cfg.port}")
            except zmq.ZMQError as e:
                raise ComError(f"com.port {self.cfg.port} cannot be used ({e}). Choose another one "
                               "in the manifest, or 0 for any free port") from e
            return self.cfg.port
        if last:                                    # same port again: other nodes know it
            try:
                self.front.bind(f"tcp://{host}:{last}")
                return last
            except zmq.ZMQError:
                pass                                # taken meanwhile: any free one
        return self.front.bind_to_random_port(f"tcp://{host}")

    # ------------------------------------------------------------ who may connect (§7)

    def may_enter(self, key: bytes) -> bool:
        """Door thread: which keys may finish the handshake."""
        node = settings.nodes().get(node_id(key))
        if key == self.keys.public or (node and not node.blocked) or self.state.invite_open():
            return True
        now = time.monotonic()
        if now - self.rejected.get(key, -60) >= 60:
            self.rejected = {k: t for k, t in self.rejected.items() if now - t < 60}
            self.rejected[key] = now
            audit("node.rejected", {"node": node_id(key), "blocked": bool(node)}, "DENIED")
        return False

    # ------------------------------------------------------------ loop

    def run(self) -> None:
        tick = 0.0
        try:
            while not self.stopping.is_set():
                waiting = any(c.backlog for c in self._all_conns())
                events = dict(self.poller.poll(5 if waiting else 250))
                if self.waker.rx in events:
                    self.waker.run()
                for sock in (self.front, self.pipe):
                    if sock in events:
                        self._drain(sock)
                for sock, (conn, nid, way) in list(self.links.items()):
                    if sock in events:
                        self._drain_link(sock, conn, nid, way)
                    if conn.monitor in events:
                        self._unlink(nid, conn)
                if waiting:
                    for c in self._all_conns():
                        c.flush()
                if time.monotonic() >= tick:
                    tick = time.monotonic() + 0.25
                    self._tick()
                if self.adv_dirty:
                    self._advertise()
        except Exception:
            _LOG.exception("tb_com: the hub failed, a new one takes over")
        finally:
            self._shutdown()

    def _all_conns(self):
        return [*self.conns.values(), *(c for c, _, _ in self.links.values())]

    def _drain(self, sock) -> None:
        for _ in range(200):
            try:
                frames = sock.recv_multipart(zmq.NOBLOCK, copy=False)
            except zmq.Again:
                return
            self._guard(self._incoming, sock, frames)

    def _drain_link(self, sock, conn, nid, way) -> None:
        for _ in range(200):
            if sock.closed:                         # a message before this one ended the link
                return
            try:
                frames = sock.recv_multipart(zmq.NOBLOCK, copy=False)
            except zmq.Again:
                return
            if len(frames) == 2:
                self._guard(self._foreign, nid, conn, json.loads(frames[0].bytes), frames[1], way)

    def _guard(self, fn, *args) -> None:
        """A malformed message must not take the bus down; it is logged."""
        try:
            fn(*args)
        except Exception:
            _LOG.exception("tb_com: message dropped")

    def _incoming(self, sock, frames) -> None:
        if len(frames) != 3:
            return
        rid, uid = frames[0].bytes, frames[1].get("User-Id")
        head, body = json.loads(frames[1].bytes), frames[2]
        conn = self.conns.get((sock, rid))
        if conn is None:
            conn = self.conns[(sock, rid)] = Conn(sock, rid)
        ip = ipaddress.ip_address(frames[1].get("Peer-Address"))
        if uid.encode() == self.keys.public:
            if sock is self.front and ip.is_loopback:
                self._local(conn, head, body)
            return
        nid = node_id(uid.encode())
        node = settings.nodes().get(nid)
        if head["k"] == "join":
            self._join(conn, nid, head)
        elif node and not node.blocked:
            if sock is self.pipe:
                way = "direkt" if head.get("way") == "direkt" else "relay"
            else:
                way = "lan" if ip.is_private else "direkt"
            self._foreign(nid, conn, head, body, way)

    # ------------------------------------------------------------ own processes

    def _local(self, conn: Conn, h: dict, body) -> None:
        k = h["k"]
        proc = getattr(conn, "proc", None)
        if k == "hello":
            proc = conn.proc = self.procs[h["proc"]] = Proc(conn, h["proc"], h["app"])
            for kind, name, opts in h["regs"]:
                getattr(proc, kind)[name] = opts
            proc.load = h["load"]
            self.adv_dirty = True
            conn.put({"k": "welcome", "node": self.id,
                      "lost": [r.id for r in self.remotes.values() if r.lost]})
        elif proc is None:
            return
        elif k == "reg":
            getattr(proc, h["kind"])[h["n"]] = h["o"]
            self.adv_dirty = True
            conn.put({"k": "re", "i": h["i"], "v": None})
        elif k == "unreg":
            getattr(proc, h["kind"]).pop(h["n"], None)
            self.adv_dirty = True
            conn.put({"k": "re", "i": h["i"], "v": None})
        elif k == "load":
            proc.load, self.adv_dirty = h["n"], True
        elif k == "pub":
            h["f"] = self._addr(proc)
            n = self._publish_local(h, body, 1)
            for r in self.remotes.values():
                link, node = r.best()[0], settings.nodes().get(r.id)
                if link and h["r"] >= r.level and node and node.allows("channel", h["c"]) \
                        and h["c"] in r.adv["subs"] and link.put(h, body, must=False):
                    n += r.adv["subs"][h["c"]]
            conn.put({"k": "re", "i": h["i"], "v": n})
        elif k == "dir":
            h["f"] = self._addr(proc)
            self._route(h, body, None)
        elif k == "req":
            conn.put({"k": "re", "i": h["i"], **self._request(h)})
        elif k == "bye":
            self._proc_gone(proc)

    def _addr(self, proc: Proc) -> str:
        return f"{SCHEME}{self.id}/{proc.name}"

    def _publish_local(self, h: dict, body, lvl: int) -> int:
        n = 0
        for p in self.procs.values():
            sub = p.channel.get(h["c"])
            if sub and sub["r"] >= lvl and p.conn.put(h, body, must=False):
                n += 1
        return n

    def _broadcast(self, head: dict) -> None:
        for p in self.procs.values():
            p.conn.put(head)

    def _proc_gone(self, proc: Proc) -> None:
        if self.procs.get(proc.name) is not proc:
            return
        del self.procs[proc.name]
        head = {"k": "procgone", "p": self._addr(proc)}
        self._broadcast(head)
        for r in self.remotes.values():
            if r.links:
                r.best()[0].put(head)
        self.adv_dirty = True

    # ------------------------------------------------------------ directed messages

    def _route(self, h: dict, body, src) -> None:
        """h["t"] = receiver. src = node id of a foreign sender, None = own process."""
        why = self._deliver(h, body, src)
        if why and h["x"] in ANSWER:
            back = {"k": "dir", "x": "undeliv", "t": h["f"], "f": f"{SCHEME}{self.id}/",
                    "i": h["i"], "w": why}
            self._deliver(back, b"", None)

    def _deliver(self, h: dict, body, src):
        """-> None or the reason why not: no_node | no_proc | no_name | not_allowed | starting"""
        h["t"] = self._resolve(h["t"])              # names are local, the wire knows addresses only
        nid, proc_name = split(h["t"])
        if nid != self.id:
            if src:
                return "not_allowed"                # nodes do not route for each other
            r = self.remotes.get(nid)
            link = r.best()[0] if r else None
            return None if link and link.put(h, body) else "no_node"
        kind, lvl = NEEDS.get(h["x"]), 1
        if src:
            lvl = self.remotes[src].level
            if kind and not settings.nodes()[src].allows(kind, h["n"]):
                audit("node.denied", {"node": src, "right": kind, "name": h["n"]}, "DENIED")
                return "not_allowed"
        found = [p for p in self.procs.values() if proc_name in ("", p.name)
                 and (kind is None or getattr(p, kind).get(h["n"], {"r": 0})["r"] >= lvl)]
        if found:
            p = min(found, key=lambda p: p.load)
            return None if p.conn.put(h, body) else "no_proc"
        if time.monotonic() < self.young_until:
            return "starting"
        return "no_name" if kind and (not proc_name or proc_name in self.procs) else "no_proc"

    def _resolve(self, to: str) -> str:
        """Address or node name from the manifest -> address."""
        if to.startswith(SCHEME):
            return to
        return SCHEME + next((n.id for n in settings.nodes().values() if n.name == to), "?" + to)

    # ------------------------------------------------------------ requests of own processes

    def _request(self, h: dict) -> dict:
        """-> {"v": value} or {"w": reason}"""
        op = h["op"]
        if op == "pick":
            return self._pick(h)
        if op == "channels":
            nid = split(self._resolve(h["t"]))[0] if h["t"] else None
            names = set()
            if nid in (None, self.id):
                names |= {c for p in self.procs.values() for c, o in p.channel.items() if not o["h"]}
            for r in self.remotes.values():
                if nid in (None, r.id):
                    names |= set(r.adv["subs"]) - set(r.adv["hidden"])
            return {"v": sorted(names)}
        if op == "status":
            names = settings.nodes()
            return {"v": {
                "node": self.id, "port": self.port, "pid": os.getpid(),
                "processes": [{"address": self._addr(p), "app": p.app, "way": "lokal",
                               "tasks": p.load, "functions": sorted(p.run)}
                              for p in self.procs.values()],
                "nodes": [{"address": SCHEME + n.id, "name": n.name, "blocked": n.blocked,
                           "way": self.remotes[n.id].best()[1] if n.id in self.remotes else None}
                          for n in names.values()]}}
        if op == "invite":
            secret, until = self.state.add_invite(h["rights"])
            if self.relay_wait:
                self.relay_wait.kick()
            return {"v": {"secret": b64(secret), "until": until, "addrs": self.addresses(),
                          "relay": self.cfg.relay}}
        if op == "refresh":                         # manifest changed: look now, not at the tick
            self._tick()
            for lk in self.linkers.values():
                lk.kick()
            return {"v": None}
        if op == "addrs":                           # learned from an invitation
            self.state.d["addrs"][h["node"]] = h["v"]
            self.state.dirty = True
            return {"v": None}
        if op == "time":
            self.state.add_time(h["n"], h["node"], h["s"])
            return {"v": None}
        return {"w": f"unknown request {op}"}

    def _pick(self, h: dict) -> dict:
        """The one process that runs this task: fewest tasks, then nearest (§6)."""
        want, wproc = split(self._resolve(h["t"])) if h["t"] else ("", "")
        lvl, found = 3 if h["t"] else h["r"], []
        for p in self.procs.values():
            if h["n"] in p.run:
                found.append((p.load, 1, self._addr(p), p.run[h["n"]], p))
        for r in self.remotes.values():
            if r.links and lvl >= r.level:
                for o in r.adv["funcs"].get(h["n"], []):
                    found.append((o["load"], r.level, f"{SCHEME}{r.id}/{o['p']}", o, o))
        found = [f for f in found if f[2] not in h["not"] and
                 (not want or split(f[2])[0] == want and wproc in ("", split(f[2])[1]))]
        if found:
            _, _, addr, o, holder = min(found, key=lambda f: f[:3])
            if isinstance(holder, Proc):
                holder.load += 1                    # until its own report arrives
            else:
                holder["load"] += 1
            std = self.state.standard(h["n"], split(addr)[0])
            return {"v": {"to": addr, "std": std or o["expect"], "retry": o["retry"]}}
        if time.monotonic() < self.young_until:
            return {"w": "starting"}
        if want and want != self.id:                # not advertised: let that node say why
            r = self.remotes.get(want)
            if r and r.links and not h["not"]:
                return {"v": {"to": f"{SCHEME}{want}/{wproc}", "std": 10, "retry": False}}
            return {"w": "no_node"}
        return {"w": "no_name"}

    # ------------------------------------------------------------ other nodes

    def _foreign(self, nid: str, conn: Conn, h: dict, body, way: str) -> None:
        k, r = h["k"], self.remotes.get(nid)
        if r is None:
            return                                  # just removed or blocked
        if k == "hello":
            if h["addrs"]:
                self.state.d["addrs"][nid] = h["addrs"][:10]
                self.state.dirty = True
            new = conn not in r.links
            r.links[conn], r.since[conn] = way, time.monotonic()
            if not h.get("re"):
                conn.put({"k": "hello", "re": 1, "way": way, "addrs": self.addresses(way)})
            if new:
                self._link_up(r)
        elif conn not in r.links:
            return
        elif k == "adv":
            r.adv = {"subs": h["subs"], "hidden": h["hidden"], "funcs": h["funcs"]}
        elif k == "pub":
            if settings.nodes()[nid].allows("channel", h["c"]):
                h["f"] = self._from(nid, h["f"])
                self._publish_local(h, body, r.level)
            else:
                audit("node.denied", {"node": nid, "right": "channel", "name": h["c"]}, "DENIED")
        elif k == "dir":
            h["f"] = self._from(nid, h["f"])
            self._route(h, body, nid)
        elif k == "procgone":
            self._broadcast({"k": "procgone", "p": self._from(nid, h["p"])})
        elif k == "bye":
            self._unlink(nid, conn, planned=True)

    @staticmethod
    def _from(nid: str, claimed: str) -> str:
        """The node part is what the handshake proved, not what the message says."""
        return f"{SCHEME}{nid}/{split(claimed)[1]}"

    def _join(self, conn: Conn, nid: str, h: dict) -> None:
        try:
            rights = self.state.use_invite(h["secret"])
            known = settings.nodes().get(nid)
            if known and known.blocked:
                raise InviteError("This node is blocked here")
            name = known.name if known else self._free_name(h["name"])
            settings.save_node(name, key=nid, blocked=False, **rights)
        except InviteError as e:
            audit("node.join", {"node": nid, "reason": str(e)}, "DENIED")
            conn.put({"k": "refused", "why": str(e)})
            return
        audit("node.join", {"node": nid, "name": name, "rights": rights})
        if self.cfg.relay:
            allow_on_relay(self.keys, self.cfg.relay, nid)
        self._tick()
        conn.put({"k": "joined", "relay": self.cfg.relay})

    @staticmethod
    def _free_name(wish: str) -> str:
        base = re.sub(r"[^A-Za-z0-9_.-]", "-", str(wish))[:40] or "node"
        taken, name, i = {n.name for n in settings.nodes().values()}, base, 2
        while name in taken:
            name, i = f"{base}-{i}", i + 1
        return name

    def addresses(self, way: str = "lan") -> list:
        """Loopback only helps a second TB_HOME on this machine, not a node behind the relay."""
        return [a for a in own_addresses(self.port, self.cfg.listen == "lan")
                if way == "lan" or not a.startswith("127.")]

    def forget_dials(self, nid: str) -> None:
        """Drop dialled links of this node that never answered."""
        r = self.remotes.get(nid)
        for conn, n, _ in list(self.links.values()):
            if n == nid and (r is None or conn not in r.links):
                self._unlink(nid, conn, planned=True)

    def dial(self, nid: str, endpoint: str, way: str) -> None:
        """Open a link (called through the waker). It counts once the other hub answers."""
        if nid not in self.remotes:
            return
        s, mon = curve_dealer(self.ctx, self.keys, curve(nid), self.cfg.dead_s)
        s.sndhwm = self.cfg.queue
        s.maxmsgsize = self.front.maxmsgsize
        conn = Conn(s)
        conn.monitor = mon
        self.links[s] = (conn, nid, way)
        self.poller.register(s, zmq.POLLIN)
        self.poller.register(mon, zmq.POLLIN)
        s.connect(endpoint)
        conn.put({"k": "hello", "way": way, "addrs": self.addresses(way)})

    def _link_up(self, r: Remote) -> None:
        if r.lost_at is not None:
            r.lost_at, r.lost = None, False
            self._broadcast({"k": "nodeup", "node": r.id})
        self.adv_dirty = True

    def _unlink(self, nid: str, conn: Conn, planned: bool = False) -> None:
        if conn.rid is None and conn.sock in self.links:
            del self.links[conn.sock]
            self.poller.unregister(conn.sock)
            self.poller.unregister(conn.monitor)
            hang_up(conn.sock, conn.monitor, 500)
        r = self.remotes.get(nid)
        if r is None or r.links.pop(conn, None) is None:
            return
        r.since.pop(conn, None)
        if not planned:
            self._broadcast({"k": "linkloss", "node": nid})
        if not r.links:
            r.adv = {"subs": {}, "hidden": [], "funcs": {}}
            r.lost_at = time.monotonic()
            self.linkers[nid].kick()

    # ------------------------------------------------------------ housekeeping

    def _tick(self) -> None:
        now = time.monotonic()
        for key, conn in list(self.conns.items()):          # a dead connection refuses the ping
            conn.put({"k": "ping"}, must=False)
            if conn.gone:
                del self.conns[key]
                if getattr(conn, "proc", None):
                    self._proc_gone(conn.proc)
                for r in list(self.remotes.values()):
                    if conn in r.links:
                        self._unlink(r.id, conn)
        known = settings.nodes()
        if known is not self.known:
            self.known, self.adv_dirty = known, True
            for nid in [i for i in self.remotes if i not in known or known[i].blocked]:
                r = self.remotes[nid]
                for conn in list(r.links):
                    conn.put({"k": "bye"})
                    self._unlink(nid, conn, planned=True)
                del self.remotes[nid]
                self.linkers.pop(nid).stop()
                self._broadcast({"k": "blocked", "node": nid})
            for n in known.values():
                if not n.blocked and n.id not in self.remotes and n.id != self.id:
                    self.remotes[n.id] = Remote(n.id)
                    self.linkers[n.id] = Linker(self, n.id)
        for r in self.remotes.values():
            if r.lost_at is not None and not r.lost and now - r.lost_at > self.cfg.dead_s / 2:
                r.lost = True
                self._broadcast({"k": "nodelost", "node": r.id})
            best, way = r.best()
            for conn, w in list(r.links.items()):           # a better way is up: retire the relay
                if w == "relay" and way != "relay" and conn.rid is None \
                        and now - r.since[best] > self.cfg.dead_s:
                    conn.put({"k": "bye"})
                    self._unlink(r.id, conn, planned=True)
        self.state.save()

    def _advertise(self) -> None:
        """Tell each node what it may use here, and nothing else."""
        self.adv_dirty = False
        known = settings.nodes()
        for r in self.remotes.values():
            node = known.get(r.id)
            if not r.links or not node:
                continue
            subs, hidden, funcs = {}, set(), {}
            for p in self.procs.values():
                for c, o in p.channel.items():
                    if o["r"] >= r.level and node.allows("channel", c):
                        subs[c] = subs.get(c, 0) + 1
                        if o["h"]:
                            hidden.add(c)
                for n, o in p.run.items():
                    if o["r"] >= r.level and node.allows("run", n):
                        funcs.setdefault(n, []).append(
                            {"p": p.name, "load": p.load, "expect": o["expect"], "retry": o["retry"]})
            r.best()[0].put({"k": "adv", "subs": subs, "hidden": sorted(hidden), "funcs": funcs})

    def stop(self) -> None:
        self.stopping.set()
        self.waker.call(lambda: None)
        if threading.current_thread() is not self:
            self.join(5)

    def _shutdown(self) -> None:
        """Every step happens even if another one fails: a dead hub that still holds the lock or the
        port would block this TB_HOME for good."""
        def say_bye():
            for r in self.remotes.values():
                for conn in r.links:
                    conn.put({"k": "bye"})

        def port_file():
            if self.stopping.is_set():
                write_private(self.port_file, f"{self.port} down")
        workers = [*self.linkers.values(), *([self.relay_wait] if self.relay_wait else [])]
        for step in (*(w.stop for w in workers), say_bye, self.state.save,
                     *(lambda c=c: hang_up(c.sock, c.monitor, 200) for c, _, _ in self.links.values()),
                     lambda: self.front.close(200), lambda: self.pipe.close(200),
                     self.door.stop, self.waker.close, port_file, self.ctx.term):
            try:
                step()
            except Exception:
                _LOG.exception("tb_com: closing the hub")
        self.on_exit(self)
