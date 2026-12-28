"""Tasks: exactly one process runs it, the caller always learns the outcome (specs.md §6).

The caller pulls: after 1.7 x the usual time, and after every change of hub or link, it asks the
process that runs the task. An answer that got lost on the way is simply asked for again.
"""
from __future__ import annotations

import asyncio
import inspect
import re
import secrets
import threading
import time
from collections import deque
from concurrent.futures import Future, InvalidStateError
from dataclasses import dataclass
from typing import Any, Callable, Optional

from toolboxv2.tb_logger import get_logger

from .errors import (
    ComClosed,
    MessageTooLarge,
    NodeLost,
    NoWorker,
    NotAllowed,
    NotReachable,
    ProcessLost,
    TaskCancelled,
    TaskFailed,
    TaskTimeout,
)
from .nodes import split

FACTOR = 1.7
KEEP_S = 600
WAITS, RUNS, DONE, FAILED, CANCELLED = "wartet", "läuft", "fertig", "fehler", "abgebrochen"
_LOG = get_logger().getChild("com")
_PATH = re.compile(r"(?:[A-Za-z]:)?[\\/][^\s'\",;:]+")


@dataclass
class TaskStatus:
    state: str = WAITS
    progress: Optional[float] = None
    text: str = ""
    elapsed: float = 0.0            # seconds it has been running there
    asked: int = 0                  # how often the running process was asked


class Task:
    """Caller side of one task. `result()` or `await task`."""

    def __init__(self, owner: "Tasks", name: str, body: tuple, id_: Optional[str] = None):
        self._o, self.name, self._body = owner, name, body
        self.id = id_ or secrets.token_hex(16)
        self.address, self.status = "", TaskStatus()
        self._future: Future = Future()
        self._on_status: list = []
        self._tried, self._std, self._retry, self._want = [], 10.0, False, None
        self._reach, self._got, self._sent, self._next = 1, False, 0.0, 0.0

    def result(self, timeout: Optional[float] = None) -> Any:
        """The value, or the error that ended it. TimeoutError only ends the waiting."""
        try:
            return self._future.result(timeout)
        except TimeoutError:                            # 3.11+: same class as futures.TimeoutError
            raise
        except Exception as e:
            if type(e).__name__ == "TimeoutError":      # 3.10
                raise TimeoutError(str(e)) from None
            raise

    def done(self) -> bool:
        return self._future.done()

    def __await__(self):
        return asyncio.wrap_future(self._future).__await__()

    def on_status(self, callback: Callable) -> "Task":
        """callback(TaskStatus) whenever the running process reported."""
        self._on_status.append(callback)
        return self

    def cancel(self) -> None:
        self._o.cancel(self)


class Job:
    """Worker side. The function sees it as `task`."""

    def __init__(self, id_: str, name: str, owner: str, args):
        self.id, self.name, self.owner, self.args = id_, name, owner, args
        self.state, self.fraction, self.text = WAITS, None, ""
        self.started = self.ended = None
        self.answer = None                              # (head, body) once it is over
        self._stop = threading.Event()
        self._loop = self._atask = None

    @property
    def cancelled(self) -> bool:
        return self._stop.is_set()

    def progress(self, fraction: float, text: str = "") -> None:
        self.fraction, self.text = float(fraction), str(text)

    def elapsed(self) -> float:
        return round((self.ended or time.monotonic()) - self.started, 4) if self.started else 0.0


class Offer:
    def __init__(self, fn, limit_s, parallel):
        self.fn, self.limit, self.parallel = fn, limit_s, parallel
        self.queue, self.threads = deque(), 0
        try:
            self.wants_task = "task" in inspect.signature(fn).parameters
        except (TypeError, ValueError):
            self.wants_task = False                     # builtins without a signature


class Tasks:

    def __init__(self, com):
        self.com, self.offers, self.jobs = com, {}, {}
        self.calls, self.past = {}, {}                  # id -> Task / id -> (Task, until)
        self.open = 0                                   # tasks waiting or running here
        self.lock = threading.RLock()

    @property
    def busy(self) -> bool:
        return bool(self.calls) or any(j.answer is None for j in list(self.jobs.values()))

    def load(self) -> int:
        return self.open

    def _count(self, change: int) -> None:
        with self.lock:
            self.open += change
        self.com._post({"k": "load", "n": self.open})

    # ------------------------------------------------------------ calling

    def start(self, name: str, args, to, reach: int) -> Task:
        from .client import pack
        is_json, body = pack(args)
        self.com._check_size(body)
        t = Task(self, name, (is_json, body))
        t._want, t._reach = to, reach
        self._assign(t)
        return t

    def _assign(self, t: Task) -> None:
        """Pick the process (may raise), then hand over."""
        if t._reach == 0 and not t._want:
            if t.name not in self.offers:
                raise NoWorker(f"{t.name}: this process does not offer it")
            pick = {"to": self.com.address, "std": 10, "retry": False}
        else:
            end = time.monotonic() + 5
            while True:
                from .client import _Starting
                try:
                    pick = self.com._ask("pick", n=t.name, r=t._reach, t=t._want, **{"not": t._tried})
                    break
                except _Starting:
                    if time.monotonic() > end:
                        raise NoWorker(f"{t.name}: nobody offers it") from None
                    time.sleep(0.1)
                except NoWorker:
                    raise NoWorker(f"{t.name}: nobody within reach offers it. Offer: com.register(); "
                                   "other nodes need reach= and the right `run`") from None
                except NotReachable:
                    raise NotReachable(f"{t._want}: node is not connected. See: tb com nodes") from None
        now = time.monotonic()
        t.address, t._std, t._retry = pick["to"], pick["std"], pick["retry"]
        t._got, t._sent, t._next = False, now, now + FACTOR * t._std
        with self.lock:
            self.calls[t.id] = t
        self.com._post(*self._run_message(t))

    def _run_message(self, t: Task) -> tuple:
        return {"k": "dir", "x": "run", "t": t.address, "i": t.id, "n": t.name, "j": t._body[0]}, t._body[1]

    def cancel(self, t: Task) -> None:
        with self.lock:
            open_ = self.calls.get(t.id) is t
        if open_:
            self.com._post({"k": "dir", "x": "cancel", "t": t.address, "i": t.id})
            t.status.state = CANCELLED
            self._finish(t, error=TaskCancelled(f"{t.name} was cancelled"))

    def again(self, task_id: str) -> Task:
        with self.lock:
            old = self.calls.get(task_id) or self.past.get(task_id, (None,))[0]
            if old is None:
                raise KeyError(f"Task {task_id} was not started here within the last 10 minutes")
            if not old.done() or not isinstance(old._future.exception(), NodeLost):
                return old
            t = Task(self, old.name, old._body, id_=old.id)
            t.address, t._std, t._got, t._next = old.address, old._std, True, 0.0
            self.calls[t.id] = t
        return t

    def _finish(self, t: Task, value=None, error=None) -> None:
        with self.lock:
            if self.calls.get(t.id) is t:
                del self.calls[t.id]
            now = time.monotonic()
            self.past = {k: v for k, v in self.past.items() if v[1] > now}
            self.past[t.id] = (t, now + KEEP_S)
        try:
            if error:
                t._future.set_exception(error)
            else:
                t._future.set_result(value)
        except InvalidStateError:
            pass                                        # cancelled a moment earlier

    def _lost(self, t: Task, error) -> None:
        """Executor gone: once more on somebody else if the function allows it (retry)."""
        if not t._retry or t._tried:
            return self._finish(t, error=error)
        t._tried = [t.address]
        with self.lock:
            self.calls.pop(t.id, None)

        def go():                                       # may wait for the hub: not in the I/O thread
            try:
                self._assign(t)
            except Exception:
                self._finish(t, error=error)
        threading.Thread(target=go, daemon=True).start()

    # ------------------------------------------------------------ events, I/O thread

    def tick(self) -> None:
        now = time.monotonic()
        for t in list(self.calls.values()):
            if not t._got and now - t._sent > 1.0:
                t._sent = now
                self.com._send(*self._run_message(t))   # same receiver, same id: runs once
            if t._got and now >= t._next:               # never ahead of the task itself
                t._next = now + 1.0                     # until an answer sets the usual pace
                self.com._send({"k": "dir", "x": "ask", "t": t.address, "i": t.id})
        for j in list(self.jobs.values()):
            if j.answer is None:
                offer = self.offers.get(j.name)
                if offer and offer.limit and j.started and now - j.started > offer.limit:
                    self._stop(j, "timeout", f"{j.name} ran longer than limit_s={offer.limit}")
            elif now - j.ended > KEEP_S:
                del self.jobs[(j.owner, j.id)]

    def recheck(self) -> None:
        """Something in between changed: ask right away."""
        for t in list(self.calls.values()):
            t._next = min(t._next, time.monotonic() + 0.1)

    def proc_gone(self, address: str) -> None:
        for t in list(self.calls.values()):
            if t.address == address:
                self._lost(t, ProcessLost(f"{t.name}: the process {address} died"))

    def node_lost(self, node: str, blocked: bool) -> None:
        for t in list(self.calls.values()):
            if split(t.address)[0] == node:
                self._lost(t, NodeLost(f"{t.name}: node {node} is gone, the outcome is unknown. "
                                       f"Look again later: com.task({t.id!r})"))
        if blocked:
            for j in list(self.jobs.values()):
                if split(j.owner)[0] == node and j.answer is None:
                    self._stop(j, "cancelled", "the node was blocked")

    def undelivered(self, h: dict) -> bool:
        t = self.calls.get(h["i"])
        if t is None:
            return h["i"] in self.past
        if h["w"] == "not_allowed":
            self._finish(t, error=NotAllowed(f"{t.name}: that node does not allow this. There: "
                                             "tb com allow, or com.nodes in its manifest"))
        elif h["w"] == "no_name":
            self._finish(t, error=NoWorker(f"{t.name}: not offered at {t.address}"))
        elif h["w"] == "no_proc":
            self._lost(t, ProcessLost(f"{t.name}: the process {t.address} died"))
        else:                                           # starting, no_node: nodelost decides
            t._next = time.monotonic() + 0.2
        return True

    def receive(self, h: dict, body) -> bool:
        """-> False if this is not about a task."""
        x = h["x"]
        if x == "run":
            self._accept(h, body)
        elif x in ("ask", "cancel"):
            j = self.jobs.get((h["f"], h["i"]))
            if j is None:
                if x == "ask":
                    self.com._send({"k": "dir", "x": "res", "t": h["f"], "i": h["i"],
                                    "s": "unknown", "m": "that process does not know this task"})
            elif x == "cancel":
                self._stop(j, "cancelled", "cancelled by the caller")
            elif j.answer:
                self.com._send(*j.answer)
            else:
                self.com._send({"k": "dir", "x": "stat", "t": j.owner, "i": j.id, "s": j.state,
                                "p": j.fraction, "m": j.text, "e": j.elapsed()})
        elif x in ("got", "stat", "res"):
            t = self.calls.get(h["i"])
            if t and split(h["f"])[0] == split(t.address)[0] and \
                    split(t.address)[1] in ("", split(h["f"])[1]):
                self._heard(t, h, body)
        else:
            return False
        return True

    def _heard(self, t: Task, h: dict, body) -> None:
        from .client import unpack
        t._got, t.address = True, h["f"]
        if h["x"] == "stat":
            t._next = time.monotonic() + max(0.5, FACTOR * t._std)
            t.status = TaskStatus(h["s"], h["p"], h["m"], h["e"], t.status.asked + 1)
            for cb in t._on_status:
                self.com._later(cb, None, t.status)
        elif h["x"] == "res":
            s, asked = h["s"], t.status.asked
            if s == "ok":
                t.status = TaskStatus(DONE, 1.0, "", h["e"], asked)
                self.com._send({"k": "req", "op": "time", "i": "", "n": t.name,
                                "node": split(h["f"])[0], "s": h["e"]})
                return self._finish(t, unpack(h["j"], body))
            t.status = TaskStatus(CANCELLED if s == "cancelled" else FAILED, None, h["m"], h.get("e", 0), asked)
            kind = {"timeout": TaskTimeout, "cancelled": TaskCancelled}.get(s, TaskFailed)
            self._finish(t, error=kind(f"{t.name}: {h['m']}"))

    # ------------------------------------------------------------ running

    def offer(self, name: str, fn, limit_s, parallel: int) -> None:
        if name in self.offers:
            raise ValueError(f"{name!r} is already registered in this process")
        self.offers[name] = Offer(fn, limit_s, parallel)

    def _accept(self, h: dict, body) -> None:
        from .client import unpack
        key, offer = (h["f"], h["i"]), self.offers.get(h["n"])
        if offer is None:
            return self.com._send({"k": "dir", "x": "undeliv", "t": h["f"], "i": h["i"], "w": "no_name"})
        j = self.jobs.get(key)
        self.com._send({"k": "dir", "x": "got", "t": h["f"], "i": h["i"]})
        if j:                                           # sent twice: runs once
            if j.answer:
                self.com._send(*j.answer)
            return
        j = self.jobs[key] = Job(h["i"], h["n"], h["f"], unpack(h["j"], body))
        self._count(1)
        with self.lock:
            offer.queue.append(j)
            start = offer.threads < offer.parallel
            offer.threads += start
        if start:
            threading.Thread(target=self._work, args=(offer,), name=f"tb-com-{h['n']}",
                             daemon=True).start()

    def _work(self, offer: Offer) -> None:
        while True:
            with self.lock:
                if not offer.queue:
                    offer.threads -= 1
                    break
                j = offer.queue.popleft()
            state, text, value = "ok", "", None
            if j.answer is None:
                j.state, j.started = RUNS, time.monotonic()
                try:
                    value = self._execute(offer, j)
                except asyncio.CancelledError:
                    state, text = "cancelled", "cancelled"
                except Exception as e:
                    _LOG.warning("tb_com: task %s failed", j.name, exc_info=True)
                    state, text = "failed", f"{type(e).__name__}: {e}"
                    if split(j.owner)[0] != self.com.keys.id:
                        text = _PATH.sub("<path>", text)        # no local paths to other nodes
            self._count(-1)                             # first: whoever has the result sees us free
            self._answer(j, state, text, value)

    @staticmethod
    def _execute(offer: Offer, j: Job):
        """dict -> keywords, None -> nothing, anything else -> one argument."""
        a, kw = ((), dict(j.args)) if isinstance(j.args, dict) else \
            ((), {}) if j.args is None else ((j.args,), {})
        if offer.wants_task:
            kw["task"] = j
        if not inspect.iscoroutinefunction(offer.fn):
            return offer.fn(*a, **kw)

        async def main():
            j._loop, j._atask = asyncio.get_running_loop(), asyncio.current_task()
            if j.cancelled:
                raise asyncio.CancelledError
            return await offer.fn(*a, **kw)
        return asyncio.run(main())

    def _stop(self, j: Job, state: str, text: str) -> None:
        """The caller is free at once; a plain function keeps its slot until it returns."""
        j._stop.set()
        self._answer(j, state, text)
        if j._atask and not j._atask.done():
            j._loop.call_soon_threadsafe(j._atask.cancel)

    def _answer(self, j: Job, state: str, text: str = "", value=None) -> None:
        from .client import pack
        body, is_json = b"", True
        if state == "ok":
            try:
                is_json, body = pack(value)
                self.com._check_size(body)
            except (TypeError, ValueError, MessageTooLarge) as e:
                state, text, body = "failed", f"{type(e).__name__}: result: {e}", b""
        with self.lock:
            if j.answer:
                return                                  # already cancelled or timed out
            j.ended, j.args = time.monotonic(), None
            j.state = {"ok": DONE, "cancelled": CANCELLED}.get(state, FAILED)
            j.answer = ({"k": "dir", "x": "res", "t": j.owner, "i": j.id, "s": state, "m": text,
                         "e": j.elapsed(), "j": is_json}, body)
        self.com._post(*j.answer)

    def closed(self) -> None:
        for t in list(self.calls.values()):
            self._finish(t, error=ComClosed("This Com was closed"))
