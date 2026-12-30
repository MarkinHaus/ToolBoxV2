"""Runs: long work with an owner, a state and events (specs.md §7).

Everything visible lives in tb_data (`web.runs`): r::<id> the run, a::<id> marks an open one,
e::<id>::<n> its events, w::<id> the workers with their heartbeat. tb_com only wakes the others
up: while its hub does not answer, everything goes on, only slower.
"""
import asyncio
import contextvars
import inspect
import json
import os
import queue
import threading
import time
import uuid
from dataclasses import dataclass
from typing import Callable, Optional

from toolboxv2.tb_logger import get_logger

from . import _wire, errors
from .errors import RunCancelled, RunLost, UnknownRun, WebError

WAITS, RUNS, DONE, FAILED, CANCELLED, PAUSED = (
    "wartet", "läuft", "fertig", "fehler", "abgebrochen", "pausiert")
OVER = (DONE, FAILED, CANCELLED)
MAX_TRIES = 3
KEEP_EVENTS = 1000
BEAT_S = 1.0
GONE_S = 5.0                # a worker counts as gone after this long without a heartbeat
SERVICE_WAIT_MAX_S = 60

current_user = contextvars.ContextVar("tb_web_user", default="")
_registry: dict = {}
_wakers: set = set()        # callables, told on every message
_opened, _opened_teller = threading.Lock(), threading.Lock()
_listening = False
_to_tell: queue.SimpleQueue = queue.SimpleQueue()
_teller = None


@dataclass
class Job:
    fn: Callable
    parallel: int = 1
    limit_s: Optional[float] = None
    service: bool = False


class _Paused(BaseException):
    pass


def _ns():
    return _wire.space("web.runs")


def _bus():
    """tb_com with the wake-up channel open."""
    global _listening
    com = _wire.com()
    with _opened:
        if not _listening:
            com.openchannel("web.runs", lambda m: [w(m.data) for w in [*_wakers]])
            _listening = True
    return com


def _tell(run_id: str) -> None:
    """Wake the others up. Never waits: a hub that hangs must not hold up a run."""
    global _teller
    with _opened_teller:
        if _teller is None:
            _teller = threading.Thread(target=_tell_all, daemon=True, name="tb-web-tell")
            _teller.start()
    _to_tell.put(run_id)


def _tell_all() -> None:
    while True:
        ids = {_to_tell.get()}
        while not _to_tell.empty():
            ids.add(_to_tell.get())
        for run_id in ids:
            try:
                _bus().send("web.runs", run_id)
            except Exception as e:              # only the wake-up is late, tb_data has it all
                get_logger().warning(f"web.runs wake-up failed: {type(e).__name__}: {e}")


def _listen() -> None:
    try:
        _bus()
    except Exception as e:
        get_logger().warning(f"web.runs without wake-up: {type(e).__name__}: {e}")


def register(name: str, fn: Callable, *, parallel: int = 1, limit_s: Optional[float] = None,
             service: bool = False) -> None:
    _registry[name] = Job(fn, parallel, limit_s, service)
    for w in [*_wakers]:
        w(None)


def _create(name: str, args: dict, *, state=None, has_state=False, id_: Optional[str] = None) -> "Run":
    job = _registry.get(name)
    if job is None:
        raise UnknownRun(f"no background function {name!r}: register it with @app.background({name!r}) "
                         f"in the module that both workers load. Known: {sorted(_registry)}")
    id_ = id_ or uuid.uuid4().hex
    rec = {"id": id_, "name": name, "args": args, "user": current_user.get(), "st": WAITS,
           "progress": 0.0, "text": "", "state": state, "has_state": has_state, "result": None,
           "error": "", "by": "", "tries": 0, "want": "", "seq": 0, "created": time.time(),
           "since": time.time(), "not_before": 0, "falls": 0, "service": job.service}
    json.dumps(rec)                     # arguments that are not JSON fail here, before anything is written
    ns = _ns()
    ns.set_json(f"a::{id_}", 1)
    if id_.startswith("service:"):
        ns.update_json(f"r::{id_}", lambda old: old or rec)
    else:
        ns.set_json(f"r::{id_}", rec)
    _tell(id_)
    return Run(id_)


def start(name: str, /, **args) -> "Run":
    """Start `name` in a background worker. Returns at once; `await` is allowed, not needed."""
    return _create(name, args)


def adopt(name: str, state, /, **args) -> "Run":
    """Hand over running work: a background worker goes on from `state`."""
    return _create(name, args, state=state, has_state=True)


def get(run_id: str) -> "Run":
    run = Run(run_id)
    run._rec()
    return run


def list(user: Optional[str] = None, name: Optional[str] = None) -> list:       # noqa: A001
    """user="" (somebody who is not signed in) owns nothing; None = the runs of everybody."""
    ns, out = _ns(), []
    for key in ns.list("r::") if user != "" else ():
        rec = ns.get_json(key)
        if rec and user in (None, rec["user"]) and name in (None, rec["name"]):
            out.append((rec["created"], rec["id"]))
    return [Run(i) for _, i in sorted(out)]


def cleanup(keep_days: float) -> int:
    """Delete runs that ended more than keep_days ago. A service that was cancelled stays off."""
    ns, n = _ns(), 0
    for key in ns.list("r::"):
        rec = ns.get_json(key)
        if rec and rec["st"] in OVER and not rec["service"] and rec["since"] < time.time() - keep_days * 86400:
            for k in [key, *ns.list(f"e::{rec['id']}::")]:
                ns.delete(k)
            n += 1
    for key in ns.list("w::"):                  # workers that ended hard
        if (w := ns.get_json(key)) and w["beat"] < time.time() - 3600:
            ns.delete(key)
    return n


class Run:
    """A handle; every property reads the current value from tb_data."""

    def __init__(self, id_: str):
        self.id = id_

    def __await__(self):
        return self
        yield

    def __repr__(self):
        return f"<Run {self.id} {self.status}>"

    def _rec(self) -> dict:
        rec = _ns().get_json(f"r::{self.id}")
        if rec is None:
            raise KeyError(f"no run {self.id!r}: it never existed or was deleted after keep_days")
        return rec

    name = property(lambda self: self._rec()["name"])
    args = property(lambda self: self._rec()["args"])
    status = property(lambda self: self._rec()["st"])
    text = property(lambda self: self._rec()["text"])
    state = property(lambda self: self._rec()["state"])
    result = property(lambda self: self._rec()["result"])
    error = property(lambda self: self._rec()["error"])
    user = property(lambda self: self._rec()["user"])

    @property
    def progress(self) -> float:
        return self._rec()["progress"]

    async def events(self):
        """The current state first, then every change in order, until the run is over."""
        loop, bell = asyncio.get_running_loop(), asyncio.Event()

        def wake(run_id):
            if run_id == self.id:
                loop.call_soon_threadsafe(bell.set)
        _wakers.add(wake)
        try:
            threading.Thread(target=_listen, daemon=True, name="tb-web-listen").start()
            rec = await asyncio.to_thread(self._rec)
            seen = rec["seq"]
            e, pause = _event(rec), 0.1
            yield e
            ns = _ns()
            while e["status"] not in OVER:
                bell.clear()
                while (e_ := await asyncio.to_thread(ns.get_json, _ekey(self.id, seen + 1))) is not None:
                    e, seen, pause = e_, seen + 1, 0.1
                    yield e
                if e["status"] in OVER:
                    return
                try:                                    # a wake-up may get lost: look again, ever slower
                    await asyncio.wait_for(bell.wait(), pause)
                except asyncio.TimeoutError:
                    pause = min(pause * 2, 1)
                    rec = await asyncio.to_thread(self._rec)    # deleted meanwhile -> KeyError
                    if rec["seq"] > seen and not ns.exists(_ekey(self.id, seen + 1)):
                        e, seen = _event(rec), rec["seq"]       # writer died between run and event
                        yield e
        finally:
            _wakers.discard(wake)

    async def wait(self, timeout: Optional[float] = None):
        """The result, or the error of the run."""
        async def last():
            async for _ in self.events():
                pass
        try:
            await asyncio.wait_for(last(), timeout)
        except asyncio.TimeoutError:            # not the built-in one before Python 3.11
            raise TimeoutError(f"run {self.id} is not over after {timeout} s") from None
        rec = self._rec()
        if rec["st"] == DONE:
            return rec["result"]
        if rec["st"] == CANCELLED:
            raise RunCancelled(f"run {self.id} ({rec['name']}) was cancelled")
        kind = getattr(errors, rec["error"].split(":")[0], None)
        raise (kind if isinstance(kind, type) else WebError)(rec["error"])

    def _want(self, want: str) -> None:
        def change(rec):
            if rec is None:
                raise KeyError(self.id)
            if rec["st"] in OVER:
                return rec
            if want == "resume":
                if rec["st"] == PAUSED:
                    rec.update(st=WAITS, want="", since=time.time())
                elif rec["want"] == "pause":
                    rec["want"] = ""
            elif rec["st"] == RUNS:
                rec["want"] = want
            else:
                rec.update(st=CANCELLED if want == "cancel" else PAUSED, since=time.time())
            return _step(rec)
        _write(self.id, change)

    def cancel(self) -> None:
        self._want("cancel")

    def pause(self) -> None:
        self._want("pause")

    def resume(self) -> None:
        self._want("resume")


def _ekey(run_id: str, n: int) -> str:
    return f"e::{run_id}::{n:08d}"


def _event(rec: dict) -> dict:
    return {"n": rec["seq"], "status": rec["st"], "progress": rec["progress"], "text": rec["text"]}


def _step(rec: dict) -> dict:
    rec["seq"] += 1
    return rec


def _write(run_id: str, change: Callable) -> dict:
    """Change the run atomically, then record the event and wake the others."""
    ns, before = _ns(), []

    def fn(rec):
        before[:] = [rec["seq"] if rec else 0]
        return change(rec)
    rec = ns.update_json(f"r::{run_id}", fn)
    if rec["seq"] != before[0]:
        ns.set_json(_ekey(run_id, rec["seq"]), _event(rec))
        if rec["seq"] > KEEP_EVENTS:            # events() closes the gap from the run itself
            ns.delete(_ekey(run_id, rec["seq"] - KEEP_EVENTS))
        if rec["st"] in OVER:
            ns.delete(f"a::{run_id}")
        _tell(run_id)
    return rec


class Active(Run):
    """What the function gets as `run`: it may save and report."""

    def __init__(self, id_: str, by: str, tries: int):
        super().__init__(id_)
        self._by, self._tries = by, tries
        self.saved = False

    def _own(self, change: Callable) -> dict:
        def fn(rec):
            if rec is None or rec["st"] != RUNS or (rec["by"], rec["tries"]) != (self._by, self._tries):
                raise RunLost(f"run {self.id} belongs to another worker now: stop working on it")
            if rec["want"] == "cancel":
                raise RunCancelled(self.id)
            change(rec)
            return _step(rec)
        return _write(self.id, fn)

    def save(self, state) -> "_Done":
        """Keep `state` for whoever goes on after a crash or a pause. Done on return; `await` optional."""
        def change(rec):
            rec.update(state=state, has_state=True)
            if rec["want"] == "pause":
                rec.update(st=PAUSED, want="", by="", since=time.time(), tries=0)
        if self._own(change)["st"] == PAUSED:
            raise _Paused
        return _Done()

    def progress_(self, fraction: float, text: str = "") -> None:
        self._own(lambda rec: rec.update(progress=float(fraction), text=str(text)))

    progress = property(lambda self: self.progress_)


class _Done:
    def __await__(self):
        return
        yield


_shared, _users, _shared_lock = None, 0, threading.Lock()


def acquire_runner() -> None:
    """One runner per process, however many apps it serves: `parallel` counts for all of them."""
    global _shared, _users
    with _shared_lock:
        _users += 1                     # first: Ctrl+C in the middle must leave something to release
        if _shared is None:
            _shared = Runner()
            _shared.start()


def release_runner() -> None:
    global _shared, _users
    with _shared_lock:
        _users = max(0, _users - 1)
        if _users == 0 and _shared:
            _shared.stop()
            _shared = None


class Runner:
    """Claims waiting runs and executes them in this process, one thread per run."""

    _gone_home = False

    def __init__(self):
        self._stop, self._bell = threading.Event(), threading.Event()
        self._active: dict = {}         # id -> (name, loop, task)
        self._beats: dict = {}          # address -> (last heartbeat, when it changed)
        self._thread = None
        self._lock = threading.Lock()
        self._free_since = time.time()
        self.address = f"{os.getpid()}.{uuid.uuid4().hex[:8]}"
        self._wake = lambda _id: self._bell.set()

    def start(self) -> "Runner":
        threading.Thread(target=_listen, daemon=True, name="tb-web-listen").start()
        _wakers.add(self._wake)
        self._report()
        threading.Thread(target=self._beat, daemon=True, name="tb-web-beat").start()
        self._thread = threading.Thread(target=self._loop, daemon=True, name="tb-web-runner")
        self._thread.start()
        return self

    @property
    def busy(self) -> int:
        return len(self._active)

    def _report(self) -> None:
        with self._lock:
            if not self._gone_home:
                _ns().set_json(f"w::{self.address}", {"pid": os.getpid(), "busy": self.busy,
                                                      "free_since": self._free_since, "beat": time.time()})

    def _beat(self) -> None:
        while not self._gone_home:
            try:
                self._report()
            except Exception as e:
                get_logger().warning(f"heartbeat: {type(e).__name__}: {e}")
            time.sleep(BEAT_S)

    def _loop(self) -> None:
        last_clean = 0.0
        while not self._stop.is_set():
            try:
                if time.monotonic() - last_clean > 3600 or not last_clean:
                    from .settings import load
                    cleanup(load().background.keep_days)
                    last_clean = time.monotonic()
                self._scan()
            except Exception as e:
                get_logger().error(f"runner: {type(e).__name__}: {e}", exc_info=True)
            self._bell.wait(0.5)
            self._bell.clear()

    def _gone(self) -> Callable:
        """Judged by change, not by clock: a clock that jumps costs nobody a run."""
        def gone(address: str) -> bool:
            now, beat = time.monotonic(), (_ns().get_json(f"w::{address}") or {}).get("beat")
            last = self._beats.get(address)
            if last is None or last[0] != beat:
                self._beats[address] = last = (beat, now)
            return now - last[1] >= GONE_S
        return gone

    def _scan(self) -> None:
        ns, gone = _ns(), self._gone()
        for name, job in [*_registry.items()]:
            if job.service and ns.get_json(f"r::service:{name}") is None:
                _create(name, {}, id_=f"service:{name}")
        open_ = [rec for key in ns.list("a::") if (rec := ns.get_json(f"r::{key[3:]}"))]
        for rec in sorted(open_, key=lambda r: r["created"]):           # first come, first served
            id_ = rec["id"]
            if self._stop.is_set():
                return
            if id_ in self._active:
                if rec["want"] == "cancel" or rec["by"] != self.address:
                    self._interrupt(id_)
                continue
            job = _registry.get(rec["name"])
            if job is None:
                continue
            if rec["st"] == WAITS:
                if rec["not_before"] > time.time():
                    continue
            elif rec["st"] != RUNS or not gone(rec["by"]):
                continue
            if sum(n == rec["name"] for n, *_ in self._active.values()) < job.parallel:
                self._claim(rec, job)

    def _interrupt(self, id_: str) -> None:
        _, loop, task = self._active.get(id_, (None, None, None))
        if loop is not None:
            try:
                loop.call_soon_threadsafe(task.cancel)
            except RuntimeError:                                        # just ended by itself
                pass

    def _claim(self, seen: dict, job: Job) -> None:
        got = []

        def change(rec):
            got.clear()
            if (rec["st"], rec["by"], rec["tries"]) != (seen["st"], seen["by"], seen["tries"]):
                return rec                                              # someone was faster
            lost = rec["st"] == RUNS
            if rec["want"] == "cancel":
                rec.update(st=CANCELLED, since=time.time())
            elif lost and not rec["service"] and not rec["has_state"]:
                rec.update(st=FAILED, since=time.time(), error=(
                    f"WorkerLost: the worker ended before the first save(). Start {rec['name']!r} "
                    "again, or save a state so that another worker can go on"))
            elif lost and not rec["service"] and rec["tries"] >= MAX_TRIES:
                rec.update(st=FAILED, since=time.time(), error=(
                    f"WorkerLost: {MAX_TRIES} workers ended while working on {rec['name']!r}. See their log"))
            else:
                rec.update(st=RUNS, by=self.address, tries=rec["tries"] + 1, since=time.time())
                got.append(rec["tries"])
            return _step(rec)
        rec = _write(seen["id"], change)
        if not got:
            return
        run = Active(rec["id"], self.address, rec["tries"])
        self._active[run.id] = (rec["name"], None, None)
        self._report()
        threading.Thread(target=self._execute, args=(run, job, rec), daemon=True,
                         name=f"tb-web-run-{rec['name']}").start()

    def _execute(self, run: Active, job: Job, rec: dict) -> None:
        current_user.set(rec["user"])
        timer, out = None, {}
        if job.limit_s:
            def over():
                self._finish(run, error=f"RunTimeout: longer than limit_s={job.limit_s}")
                self._interrupt(run.id)
            timer = threading.Timer(job.limit_s, over)
            timer.daemon = True
            timer.start()
        began = time.monotonic()
        try:
            if inspect.iscoroutinefunction(job.fn):
                async def main():
                    task = asyncio.ensure_future(job.fn(run, **rec["args"]))
                    self._active[run.id] = (rec["name"], asyncio.get_running_loop(), task)
                    return await task
                out["result"] = asyncio.run(main())
            else:
                out["result"] = job.fn(run, **rec["args"])
        except (_Paused, RunLost):
            return
        except (asyncio.CancelledError, RunCancelled):
            out["cancelled"] = True
        except BaseException as e:
            get_logger().error(f"run {rec['name']} {run.id}: {type(e).__name__}: {e}", exc_info=True)
            out["error"] = f"{type(e).__name__}: {e}"
        finally:
            if timer:
                timer.cancel()
            try:
                if out:
                    self._finish(run, ran_s=time.monotonic() - began, **out)
            finally:
                self._active.pop(run.id, None)
                self._free_since = time.time()
                self._report()
                self._bell.set()

    def _finish(self, run: Active, result=None, error: str = "", cancelled=False, ran_s=0.0) -> None:
        def change(rec):
            if rec["st"] != RUNS or (rec["by"], rec["tries"]) != (run._by, run._tries):
                return rec                                              # lost or already over
            rec["since"] = time.time()
            if rec["want"] == "cancel":
                rec["st"] = CANCELLED
            elif self._stop.is_set() and (cancelled or rec["service"]):  # this worker shuts down
                self._release(rec)
            elif rec["service"]:                                        # runs 24/7, however it ended
                rec["falls"] = 1 if ran_s > SERVICE_WAIT_MAX_S else rec["falls"] + 1
                wait = min(2 ** (rec["falls"] - 1), SERVICE_WAIT_MAX_S)
                rec.update(st=WAITS, by="", error=error, not_before=time.time() + wait)
            elif error or cancelled:
                rec.update(st=FAILED, error=error or (
                    f"RunCancelled: {rec['name']!r} was cancelled from inside, not by run.cancel()"))
            else:
                rec.update(st=DONE, result=result, error="", progress=1.0)
            return _step(rec)
        try:
            _write(run.id, change)
        except TypeError as e:
            self._finish(run, error=f"TypeError: the result is not JSON: {e}")

    @staticmethod
    def _release(rec: dict) -> None:
        if rec["service"] or rec["has_state"]:
            rec.update(st=WAITS, by="", tries=rec["tries"] - 1)
        else:
            rec.update(st=FAILED, error=f"WorkerLost: the worker was stopped before the first save(). "
                                        f"Start {rec['name']!r} again")

    def stop(self, timeout: float = 5.0) -> None:
        """No new runs; the running ones get `timeout`, then another worker goes on from their state."""
        self._stop.set()
        self._bell.set()
        _wakers.discard(self._wake)
        if self._thread and self._thread.ident:                         # not if start() was interrupted
            self._thread.join(timeout)                                  # else it still claims one more
        end = time.monotonic() + timeout
        while self._active and time.monotonic() < end and not self._only_services():
            time.sleep(0.02)
        for id_ in [*self._active]:
            self._interrupt(id_)
        end = time.monotonic() + 2
        while self._active and time.monotonic() < end:
            time.sleep(0.02)
        for id_ in [*self._active]:                                     # deaf function: let go anyway
            _write(id_, lambda rec: (self._release(rec), _step(rec))[1]
                   if rec["by"] == self.address and rec["st"] == RUNS else rec)
        with self._lock:
            self._gone_home = True
            _ns().delete(f"w::{self.address}")

    def _only_services(self) -> bool:
        return all((_ns().get_json(f"r::{i}") or {}).get("service") for i in [*self._active])
