"""Background workers: how many are needed, and running one (specs.md §8)."""
import time
from typing import Optional

from . import runs

UP_AFTER_S = 2.0
DOWN_AFTER_S = 60.0


def load() -> dict:
    """workers, waiting_s (longest wait), idle_s (longest free worker), free (pids that may end)."""
    ns, now = runs._ns(), time.time()
    waiting = workers = 0
    free = []
    for key in ns.list("a::"):
        rec = ns.get_json(f"r::{key[3:]}")
        if rec and rec["st"] == runs.WAITS and rec["not_before"] <= now:
            waiting = max(waiting, now - max(rec["since"], rec["not_before"]))
    for key in ns.list("w::"):
        w = ns.get_json(key)
        if w and now - w["beat"] < runs.GONE_S:
            workers += 1
            if not w["busy"]:
                free.append((now - w["free_since"], w["pid"]))
    free.sort(reverse=True)
    return {"workers": workers, "waiting_s": waiting, "idle_s": free[0][0] if free else 0.0,
            "free": [pid for _, pid in free]}


def desired(workers: int, waiting_s: float = 0.0, idle_s: float = 0.0,
            min: Optional[int] = None, max: Optional[int] = None) -> int:       # noqa: A002
    """How many background workers there should be now; limits come from the manifest."""
    if min is None or max is None:
        from .settings import load as settings
        b = settings().background
        min, max = b.min if min is None else min, b.max if max is None else max
    if waiting_s >= UP_AFTER_S:
        workers += 1
    elif idle_s >= DOWN_AFTER_S:
        workers -= 1
    return sorted((min, workers, max))[1]


def end_with_parent(fn) -> None:
    """The starter holds our stdin; when it closes it or dies, fn() ends us. Works on Windows too,
    where terminate() would kill without handing the runs over."""
    import os
    import threading

    def wait():
        while os.read(0, 1024):         # not sys.stdin: a thread that holds it makes Python abort at the end
            pass
        fn()
    threading.Thread(target=wait, daemon=True, name="tb-web-parent").start()


def serve(end=None) -> None:
    """Run as a background worker until SIGINT/SIGTERM or until the event `end` is set."""
    import signal
    import threading
    end = end or threading.Event()
    for s in (signal.SIGINT, signal.SIGTERM):
        signal.signal(s, lambda *_: end.set())
    runner = runs.Runner().start()
    print(f"[tb_web] background worker ready: {', '.join(sorted(runs._registry)) or 'nothing registered'}",
          flush=True)
    while not end.wait(0.5):
        pass
    runner.stop()
