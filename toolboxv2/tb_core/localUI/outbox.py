"""Bundles what a run prints: a page gets a few messages a second, however fast the program writes."""
import collections
import threading
from ..lang import N_, T

LIMIT = 60_000  # characters per run and message; a page shows the newest ones anyway
SKIPPED = N_("… zu schnell für die Anzeige, Teile übersprungen …\n")


class Outbox:
    def __init__(self, send):
        self.send, self.lock, self.waiting = send, threading.Lock(), {}

    def add(self, run_id, text):
        with self.lock:
            box = self.waiting.setdefault(run_id, {"parts": collections.deque(), "size": 0, "lost": False})
            box["parts"].append(text)
            box["size"] += len(text)
            while box["size"] > LIMIT and len(box["parts"]) > 1:
                box["size"] -= len(box["parts"].popleft())
                box["lost"] = True

    def flush(self, run_id=None):
        with self.lock:
            ids = [run_id] if run_id else list(self.waiting)
            ready = [(i, self.waiting.pop(i)) for i in ids if i in self.waiting]
            for i, box in ready:  # inside the lock: two flushes must not swap the order
                self.send({"type": "output", "run_id": i, "text": (T(SKIPPED) if box["lost"] else "") + "".join(box["parts"])})
