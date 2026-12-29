"""Com: what a process sees of the bus (specs.md §4, §5).

One I/O thread owns the socket. Callbacks never run in it: channels are served in order by one
dispatcher thread, tasks and streams get their own threads.
"""
from __future__ import annotations

import asyncio
import atexit
import inspect
import json
import os
import platform
import secrets
import threading
import time
from collections import deque
from concurrent.futures import Future
from concurrent.futures import TimeoutError as FutureTimeout
from dataclasses import dataclass
from typing import Any, Callable, Optional

import zmq

from toolboxv2.tb_logger import get_logger

from . import settings
from .errors import ComClosed, ComError, MessageTooLarge, NotAllowed, NotReachable, NoWorker
from .hub import Hub, Waker, curve_dealer, hang_up, level
from .nodes import SCHEME, Keys, b64, decode_invite, encode_invite, split
from .streams import Streams
from .tasks import Tasks

LEVELS_ON_BUS = 1                   # "lokal" and wider go through the hub
_LOG = get_logger().getChild("com")
_open: dict = {}
_open_lock = threading.Lock()


@dataclass
class Message:
    channel: str
    data: Any
    sender: str
    missed: bool = False            # something before this one was lost: reconcile (E21)


def open(app_id: str) -> "Com":
    """The Com of this process and TB_HOME; the first process on a machine becomes the hub."""
    from toolboxv2.tb_manifest import info_dir
    key = (os.getpid(), str(info_dir()))
    with _open_lock:
        com = _open.get(key)
        if com is None or com.closed:
            com = _open[key] = Com(app_id, info_dir())
        return com


def pack(value) -> tuple:
    """bytes stay bytes, everything else must be JSON -> (is_json, body)"""
    if isinstance(value, (bytes, bytearray, memoryview)):
        return False, bytes(value)
    return True, json.dumps(value, ensure_ascii=False).encode()


def unpack(is_json: bool, body: bytes):
    return json.loads(body) if is_json else body


def run_callback(fn: Callable, loop, *args) -> None:
    """Coroutine functions run on the loop they were registered from, if there was one."""
    if not inspect.iscoroutinefunction(fn):
        fn(*args)
    elif loop and loop.is_running():
        fut = asyncio.run_coroutine_threadsafe(fn(*args), loop)
        fut.add_done_callback(lambda f: f.cancelled() or not f.exception() or _LOG.error(
            "tb_com: callback failed", exc_info=f.exception()))
    else:
        asyncio.run(fn(*args))


def running_loop():
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


class Com:

    def __init__(self, app_id: str, info):
        self.app_id, self.info, self.pid, self.cfg = app_id, info, os.getpid(), settings.load()
        self.keys = Keys(info / "tb_com.key", paired=bool(settings.nodes()))
        self.proc = f"{app_id}.{self.pid}.{secrets.token_hex(4)}"
        self.address = f"{SCHEME}{self.keys.id}/{self.proc}"
        self.closed, self.hub, self.yield_until = False, None, 0.0
        self.regs = {"channel": {}, "run": {}, "stream": {}}        # name -> options on the wire
        self.handlers, self.waiting = {}, {}                        # name -> (fn, loop) / id -> Future
        self.seq, self.last, self.seq_lock = {}, {}, threading.Lock()
        self.inbox, self.inbox_ready = deque(), threading.Condition()
        self.node_callbacks = []
        self.ctx = zmq.Context()
        self.waker = Waker(self.ctx)
        self.sock = self.mon = None
        self.tasks, self.streams = Tasks(self), Streams(self)
        ready: Future = Future()
        self.thread = threading.Thread(target=self._run, args=(ready,), name="tb-com", daemon=True)
        self.thread.start()
        threading.Thread(target=self._dispatch, name="tb-com-callbacks", daemon=True).start()
        try:
            ready.result(max(5.0, self.cfg.dead_s))
        except FutureTimeout:
            self.close()
            raise ComError(f"No hub answers and none could be started. Check {info / 'tb_com.lock'} "
                           "and the ToolBox log") from None
        atexit.register(self.close)

    # ------------------------------------------------------------ addresses and lists

    def get_address(self, level_: str = "lokal", **kw) -> str:
        reach = level(kw.pop("level", level_))
        if kw:
            raise TypeError(f"unknown arguments {sorted(kw)}")
        return self.address if reach <= LEVELS_ON_BUS else f"{SCHEME}{self.keys.id}"

    def list_channels(self, address: Optional[str] = None) -> list:
        return self._ask("channels", t=address)

    def list_connections(self) -> list:
        """Every process here and every linked node, with the way there."""
        s = self.status()
        return s["processes"] + [n for n in s["nodes"] if n["way"]]

    def status(self) -> dict:
        return self._ask("status")

    @property
    def is_hub(self) -> bool:
        return self.hub is not None

    def release_hub(self) -> None:
        """Let another process take over, e.g. before a rolling restart."""
        hub = self.hub
        if hub:
            self.yield_until = time.monotonic() + 1.0
            hub.stop()

    # ------------------------------------------------------------ channels

    def openchannel(self, name: str, callback: Callable, *, reach: str = "lokal",
                    hidden: bool = False) -> None:
        self._register("channel", name, callback, {"r": level(reach), "h": bool(hidden)})

    def closechannel(self, name: str) -> None:
        self._unregister("channel", name)

    def send(self, name: str, data=None, *, to: Optional[str] = None, reach: str = "lokal") -> int:
        is_json, body = pack(data)
        self._check_size(body)
        if to is not None:
            try:
                self._direct("msg", to, name, body, j=is_json, r=3)
            except NoWorker:
                raise NotReachable(f"{to} does not listen to {name!r}") from None
            return 1
        lvl = level(reach)
        with self.seq_lock:
            q = self.seq[(name, lvl)] = self.seq.get((name, lvl), 0) + 1
        head = {"k": "pub", "c": name, "r": lvl, "q": q, "j": is_json}
        own = self.regs["channel"].get(name)
        if lvl < LEVELS_ON_BUS or (own and own["r"] < LEVELS_ON_BUS):
            here = int(bool(own) and self._enqueue({**head, "f": self.address}, body))
            if lvl < LEVELS_ON_BUS:
                return here
            return here + self._call(head, body)
        return self._call(head, body)

    def _check_size(self, body: bytes) -> None:
        if len(body) > self.cfg.max_message:
            raise MessageTooLarge(f"{len(body)} bytes are more than com.max_message "
                                  f"({self.cfg.max_message}). Use send_stream for large data")

    # ------------------------------------------------------------ streams and tasks

    def on_stream(self, name: str, callback: Callable, *, reach: str = "lokal") -> None:
        self._register("stream", name, callback, {"r": level(reach)})

    def send_stream(self, to: str, name: str, reader, *, offset: int = 0) -> int:
        self._alive()
        return self.streams.send(to, name, reader, offset)

    def register(self, name: str, fn: Callable, *, reach: str = "lokal", expect_s: float = 10,
                 limit_s: Optional[float] = None, parallel: int = 1, retry: bool = False) -> None:
        if parallel < 1 or expect_s <= 0 or (limit_s is not None and limit_s <= 0):
            raise ValueError("parallel must be >= 1, expect_s and limit_s > 0")
        self.tasks.offer(name, fn, limit_s, parallel)
        try:
            self._register("run", name, fn, {"r": level(reach), "expect": expect_s, "retry": retry})
        except Exception:
            self.tasks.offers.pop(name, None)
            raise

    def unregister(self, name: str) -> None:
        self._unregister("run", name)
        self.tasks.offers.pop(name, None)

    def run(self, name: str, args=None, *, to: Optional[str] = None, reach: str = "lokal"):
        self._alive()
        return self.tasks.start(name, args, to, level(reach))

    def task(self, task_id: str):
        """Look at a task again, e.g. after NodeLost."""
        return self.tasks.again(task_id)

    # ------------------------------------------------------------ nodes (§7)

    def on_node(self, callback: Callable) -> None:
        """callback(address, up) when a node connects or counts as lost."""
        self.node_callbacks.append((callback, running_loop()))

    def connect(self, address: str) -> None:
        """Make sure there is a link to this node; NotReachable after com.dead_s."""
        names = {n.name: n.id for n in settings.nodes().values()}
        node = names.get(address) or split(address)[0]
        if node not in names.values():
            raise NotReachable(f"{address} is not a paired node. Pair it: tb com invite / tb com join")
        self._ask("refresh")
        end = time.monotonic() + max(3.0, self.cfg.dead_s)
        while time.monotonic() < end:
            if any(split(n["address"])[0] == node and n["way"] for n in self.status()["nodes"]):
                return
            time.sleep(0.05)
        raise NotReachable(f"No way to {address}. Is ToolBox running there? One side needs "
                           "com.listen: lan in the same network, otherwise both need com.relay")

    def _rights(self, run, channel, stream) -> dict:
        if run is None and channel is None and stream is None:
            return {k: list(getattr(self.cfg.allow, k)) for k in settings.RIGHTS}
        return {"run": list(run or []), "channel": list(channel or []), "stream": list(stream or [])}

    def invite(self, *, run=None, channel=None, stream=None) -> str:
        """One-time invitation (10 min). The rights stay here, the text carries none."""
        from . import relay
        from .hub import audit
        rights = self._rights(run, channel, stream)
        v = self._ask("invite", rights=rights)
        if v["relay"]:
            end = time.monotonic() + 5
            while True:                             # valid only once this node can be called there
                sock, answer = relay.ask(self.keys, v["relay"], "ticket",
                                         ticket=_ticket(v["secret"]), until=v["until"])
                sock.close()
                if answer["waiting"]:
                    break
                if time.monotonic() > end:
                    raise NotReachable(f"This node cannot log in at relay {v['relay']}")
                time.sleep(0.05)
        audit("node.invite", {"rights": rights})
        return encode_invite({"key": self.keys.id, "name": platform.node() or "node", **v})

    def join(self, text: str, *, run=None, channel=None, stream=None) -> str:
        """Pair with the inviting node -> its name here. Rights named here are what IT may do."""
        from . import link
        from .hub import audit
        inv = decode_invite(text)
        if inv["key"] == self.keys.id:
            raise NotAllowed("This invitation comes from this very node")
        known = settings.nodes().get(inv["key"])
        if known and known.blocked:
            raise NotAllowed(f"Node {known.name!r} is blocked here. Unblock it in the manifest first")
        link.join(self.keys, inv, _ticket(inv["secret"]), platform.node() or "node")
        name = known.name if known else Hub._free_name(inv["name"])
        settings.save_node(name, key=inv["key"], blocked=False, **self._rights(run, channel, stream))
        self._ask("addrs", node=inv["key"], v=inv["addrs"])
        self._ask("refresh")
        audit("node.join", {"node": inv["key"], "name": name})
        return name

    def allow(self, node: str, *, run=None, channel=None, stream=None) -> None:
        """Set rights of a paired node; what is not named stays as it is."""
        settings.save_node(self._name(node), **{k: list(v) for k, v in
                           (("run", run), ("channel", channel), ("stream", stream)) if v is not None})
        self._ask("refresh")

    def block(self, node: str) -> None:
        from .hub import audit
        name = self._name(node)
        settings.save_node(name, blocked=True)
        self._ask("refresh")
        audit("node.block", {"name": name})

    @staticmethod
    def _name(node: str) -> str:
        nid = split(node)[0]
        for n in settings.nodes().values():
            if nid in (n.id, n.name):
                return n.name
        raise NotReachable(f"No paired node {node!r}. See: tb com nodes")

    # ------------------------------------------------------------ closing

    def close(self, name: Optional[str] = None) -> None:
        if name is not None:
            return self._unregister("channel", name)
        if self.closed or self.pid != os.getpid():
            return
        self.closed = True
        atexit.unregister(self.close)
        self.waker.call(lambda: None)
        with self.inbox_ready:
            self.inbox_ready.notify_all()
        if threading.current_thread() is not self.thread:
            self.thread.join(5)
        self.tasks.closed()

    def _alive(self) -> None:
        if self.pid != os.getpid():
            raise ComClosed("This Com belongs to the parent process. Call tb_com.open() after fork")
        if self.closed:
            raise ComClosed("This Com is closed. Call tb_com.open() again")

    # ------------------------------------------------------------ requests to the hub

    def _call(self, head: dict, body: bytes = b"", timeout: Optional[float] = None):
        """Send and wait for the answer; survives a change of hub (repeated, receivers dedupe)."""
        self._alive()
        fut: Future = Future()
        head["i"] = i = b64(secrets.token_bytes(16))
        self.waiting[i] = (fut, head, body)
        self._post(head, body)
        try:
            return fut.result(timeout or max(5.0, self.cfg.dead_s))
        except FutureTimeout:
            raise NotReachable("The hub on this machine does not answer") from None
        finally:
            self.waiting.pop(i, None)

    def _ask(self, op: str, **fields):
        return self._call({"k": "req", "op": op, **fields})

    def _direct(self, x: str, to: str, name: str, body: bytes, **fields):
        """First contact with one receiver; raises what stands in the way."""
        end = time.monotonic() + max(5.0, self.cfg.dead_s)
        while True:
            try:
                return self._call({"k": "dir", "x": x, "t": to, "n": name, **fields}, body)
            except _Starting:
                if time.monotonic() > end:
                    raise NotReachable(f"{to} does not answer") from None
                time.sleep(0.1)

    def _register(self, kind: str, name: str, fn: Callable, opts: dict) -> None:
        if not callable(fn):
            raise TypeError("callback must be callable")
        if name in self.regs[kind]:
            raise ValueError(f"{name!r} is already registered in this process")
        self.handlers[(kind, name)] = (fn, running_loop())
        self.regs[kind][name] = opts
        if opts["r"] >= LEVELS_ON_BUS:
            self._call({"k": "reg", "kind": kind, "n": name, "o": opts})

    def _unregister(self, kind: str, name: str) -> None:
        opts, handler = self.regs[kind].pop(name, None), self.handlers.get((kind, name))
        try:
            if opts and opts["r"] >= LEVELS_ON_BUS:
                self._call({"k": "unreg", "kind": kind, "n": name})
        finally:                # after the hub: what it has already counted as delivered still arrives
            if self.handlers.get((kind, name)) is handler:
                self.handlers.pop((kind, name), None)

    def _post(self, head: dict, body=b"") -> None:
        self.waker.call(lambda: self._send(head, body))

    def _send(self, head: dict, body=b"") -> None:
        """I/O thread only. While there is no hub, requests wait in self.waiting."""
        if head["k"] == "dir" and head["t"] == self.address:
            return self._receive({**head, "f": self.address}, body)
        if self.sock:
            try:
                self.sock.send_multipart([json.dumps(head).encode(), body], copy=False)
            except zmq.Again:
                pass                    # hub just died: self.waiting and the tasks repeat it

    # ------------------------------------------------------------ I/O thread

    def _run(self, ready: Future) -> None:
        try:
            while not self.closed:
                if self.sock is None:
                    if not self._connect():
                        self.waker.run()
                        time.sleep(0.02)
                        continue
                    if not ready.done():
                        ready.set_result(None)
                p = zmq.Poller()
                for s in (self.sock, self.mon, self.waker.rx):
                    p.register(s, zmq.POLLIN)
                while not self.closed:
                    ev = dict(p.poll(50 if self.tasks.busy else 1000))
                    if self.waker.rx in ev:
                        self.waker.run()
                    if self.sock in ev:
                        self._drain()
                    self.tasks.tick()
                    if self.mon in ev:
                        self._lost_hub()
                        break
        except Exception as e:
            _LOG.exception("tb_com: bus thread ended")
            if not ready.done():
                ready.set_exception(e)
        finally:
            self.closed = True
            self._shutdown()

    def _connect(self) -> bool:
        if time.monotonic() >= self.yield_until:
            self._try_hub()
        try:
            port = (self.info / "tb_com.port").read_text().split()[0]
        except (OSError, IndexError):
            return False
        s, mon = curve_dealer(self.ctx, self.keys, self.keys.public, self.cfg.dead_s)
        s.sndhwm = s.rcvhwm = 0                     # limits are the hub's and the inbox's business
        s.connect(f"tcp://127.0.0.1:{port}")
        regs = [(kind, n, o) for kind, d in self.regs.items() for n, o in list(d.items())
                if o["r"] >= LEVELS_ON_BUS]
        hello = {"k": "hello", "proc": self.proc, "app": self.app_id, "regs": regs,
                 "load": self.tasks.load()}
        try:
            s.send_multipart([json.dumps(hello).encode(), b""])
        except zmq.Again:                           # nobody at that port (yet)
            hang_up(s, mon)
            return False
        p = zmq.Poller()
        p.register(s, zmq.POLLIN)
        p.register(mon, zmq.POLLIN)
        ev = dict(p.poll(1000))
        if s not in ev:
            hang_up(s, mon)
            return False
        self.sock, self.mon = s, mon
        self._drain()
        for _, head, body in list(self.waiting.values()):
            self._send(head, body)
        return True

    def _try_hub(self) -> None:
        from toolboxv2.tb_manifest._fileio import _try_lock
        if self.hub:
            return
        f = (self.info / "tb_com.lock").open("a+b")
        try:
            _try_lock(f)
        except OSError:
            f.close()                               # somebody else is the hub
            return
        try:
            hub = Hub(self.info, self.keys, f, self._hub_ended)
        except BaseException:
            f.close()
            raise
        self.hub = hub
        hub.start()

    def _hub_ended(self, hub) -> None:
        self.hub = None
        hub.lock_file.close()

    def _lost_hub(self) -> None:
        hang_up(self.sock, self.mon)
        self.sock = self.mon = None
        self.streams.broken("the hub changed")
        self.tasks.recheck()

    def _shutdown(self) -> None:
        self.streams.broken("this Com was closed")
        if self.sock:
            self._send({"k": "bye"})
            hang_up(self.sock, self.mon, 200)
        for fut, _, _ in list(self.waiting.values()):
            if not fut.done():
                fut.set_exception(ComClosed("This Com was closed"))
        if self.hub:
            self.hub.stop()
        self.waker.close()
        self.ctx.term()

    def _drain(self) -> None:
        for _ in range(200):
            try:
                head, body = self.sock.recv_multipart(zmq.NOBLOCK)
            except zmq.Again:
                return
            try:
                self._receive(json.loads(head), body)
            except Exception:
                _LOG.exception("tb_com: message dropped")

    def _receive(self, h: dict, body) -> None:
        k = h["k"]
        if k == "pub":
            self._enqueue(h, body)
        elif k == "dir":
            self._directed(h, body)
        elif k == "re":
            fut = self.waiting.get(h["i"], (None,))[0]
            if fut and not fut.done():
                if "w" in h:
                    fut.set_exception(refusal(h["w"], ""))
                else:
                    fut.set_result(h["v"])
        elif k == "procgone":
            self.last = {key: q for key, q in self.last.items() if key[0] != h["p"]}
            self.streams.broken(f"{h['p']} is gone", h["p"])
            self.tasks.proc_gone(h["p"])
        elif k == "linkloss":
            self.streams.broken("the link broke", f"{SCHEME}{h['node']}/")
            self.tasks.recheck()
        elif k in ("nodelost", "blocked"):
            self.tasks.node_lost(h["node"], blocked=k == "blocked")
            self.streams.broken("the node is gone", f"{SCHEME}{h['node']}/")
            self._node_event(h["node"], False)
        elif k == "nodeup":
            self.tasks.recheck()
            self._node_event(h["node"], True)

    def _node_event(self, node: str, up: bool) -> None:
        for fn, loop in self.node_callbacks:
            self._later(fn, loop, f"{SCHEME}{node}", up)

    def _directed(self, h: dict, body) -> None:
        x = h["x"]
        if x == "undeliv":
            if h["i"] in self.waiting:
                fut, head, _ = self.waiting[h["i"]]
                if not fut.done():
                    fut.set_exception(refusal(h["w"], f"{head['t']} ({head['n']})"))
            else:
                self.tasks.undelivered(h) or self.streams.undelivered(h)
        elif x == "ok":
            fut = self.waiting.get(h["i"], (None,))[0]
            if fut and not fut.done():
                fut.set_result(h.get("v"))
        elif x == "msg":
            head = {"c": h["n"], "f": h["f"], "j": h["j"]}
            if self._enqueue(head, body):
                self._send({"k": "dir", "x": "ok", "t": h["f"], "i": h["i"]})
            else:
                self._send({"k": "dir", "x": "undeliv", "t": h["f"], "i": h["i"],
                            "w": "full" if ("channel", h["n"]) in self.handlers else "no_name"})
        elif not self.tasks.receive(h, body):
            self.streams.receive(h, body)

    # ------------------------------------------------------------ channel callbacks

    def _enqueue(self, h: dict, body) -> bool:
        """False = not taken: channel closed, repeated, or the callback is too slow."""
        with self.inbox_ready:
            handler = self.handlers.get(("channel", h["c"]))
            if handler is None:
                return False
            missed, key = False, None
            if "q" in h:
                key = (h["f"], h["c"], h["r"])
                last = self.last.get(key)
                if last is not None and h["q"] <= last:
                    return True                     # repeated after a change of hub
                missed = last is not None and h["q"] > last + 1
            if len(self.inbox) >= self.cfg.queue:
                return False                        # expires; the next one carries missed=True
            if key:
                self.last[key] = h["q"]
            self.inbox.append((*handler, Message(h["c"], unpack(h["j"], body), h["f"], missed)))
            self.inbox_ready.notify()
        return True

    def _later(self, fn, loop, *args) -> None:
        with self.inbox_ready:
            self.inbox.append((fn, loop, *args))
            self.inbox_ready.notify()

    def _dispatch(self) -> None:
        while True:
            with self.inbox_ready:
                while not self.inbox:
                    if self.closed:
                        return
                    self.inbox_ready.wait()
                fn, loop, *args = self.inbox.popleft()
            try:
                run_callback(fn, loop, *args)
            except Exception:
                _LOG.exception("tb_com: callback failed")


class _Starting(ComError):
    """The hub is new; ask again in a moment."""


def refusal(why: str, what: str) -> ComError:
    if why == "starting":
        return _Starting("hub is starting")
    if why == "not_allowed":
        return NotAllowed(f"{what}: that node does not allow this. There: tb com allow, or "
                          "com.nodes in its manifest")
    if why == "no_name":
        return NoWorker(f"{what}: nobody within reach offers this name")
    if why == "no_node":
        return NotReachable(f"{what}: node is not connected. See: tb com nodes")
    if why == "full":
        return NotReachable(f"{what}: the receiver is too slow, its queue is full")
    if why == "no_proc":
        return NotReachable(f"{what}: no such process")
    return ComError(why)


def _ticket(secret: str) -> str:
    """What the relay needs to know about an invitation; does not reveal the secret."""
    import hashlib
    return hashlib.sha256(b"tb-relay-ticket" + secret.encode()).hexdigest()
