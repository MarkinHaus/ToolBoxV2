"""watch(): own process right after COMMIT, other processes via a poll thread (specs.md §8, E10).

The poller reads `PRAGMA data_version` on its own connection; on change it reads
`kv WHERE seq > last` (= latest version per key, P8) and skips this store's own seqs.
"""
from __future__ import annotations

import sqlite3
import threading
from typing import Callable, List, NamedTuple


class Change(NamedTuple):
    ns: str
    key: str
    op: str          # "set" | "delete"
    seq: int
    origin: str      # "local" | "process" | "import"


class Watch:
    def __init__(self, notifier: "Notifier", entry):
        self._n, self._entry = notifier, entry

    def close(self):
        with self._n.lock:
            if self._entry in self._n.watchers:
                self._n.watchers.remove(self._entry)


class Notifier:
    def __init__(self, db_path: str, poll_s: float):
        self.db_path, self.poll_s = db_path, poll_s
        self.lock = threading.Lock()
        self.watchers: List[tuple] = []          # (ns, prefix, cb)
        self.own = set()                         # own seqs the poller must skip
        self.thread = None
        self.stop_ev = threading.Event()

    def add(self, ns: str, prefix: str, cb: Callable[[Change], None]) -> Watch:
        entry = (ns, prefix, cb)
        with self.lock:
            self.watchers.append(entry)
            if self.thread is None:
                con = self._connect()
                last = con.execute("SELECT v FROM meta WHERE k='seq'").fetchone()[0]
                self.thread = threading.Thread(target=self._poll, args=(con, int(last)),
                                               name="tb-data-notify", daemon=True)
                self.thread.start()
        return Watch(self, entry)

    def _connect(self):
        return sqlite3.connect(self.db_path, check_same_thread=False, isolation_level=None)

    def mark_own(self, seqs, own: bool = True):
        """Called inside the write transaction (before COMMIT) so the poller never races.
        Without a poller only the running transaction matters (older seqs are <= its start)."""
        with self.lock:
            if not own:
                self.own.difference_update(seqs)
            elif self.thread is None:
                self.own = set(seqs)
            else:
                self.own.update(seqs)

    def emit(self, changes: List[Change]):
        with self.lock:
            watchers = list(self.watchers)
        for c in changes:
            for ns, prefix, cb in watchers:
                if ns == c.ns and c.key.startswith(prefix):
                    try:
                        cb(c)
                    except Exception as e:   # a callback never breaks the write (§8)
                        from toolboxv2.tb_logger import get_logger
                        get_logger().error("tb_data: watch callback for %s failed: %s: %s",
                                           c.ns, type(e).__name__, e, exc_info=True)

    def _poll(self, con, last: int):
        version = con.execute("PRAGMA data_version").fetchone()[0]
        try:
            while not self.stop_ev.wait(self.poll_s):
                v = con.execute("PRAGMA data_version").fetchone()[0]
                if v == version:
                    continue
                version = v
                rows = con.execute("SELECT ns, key, deleted, seq FROM kv WHERE seq > ? "
                                   "ORDER BY seq", (last,)).fetchall()
                if not rows:
                    continue
                last = rows[-1][3]
                with self.lock:
                    own, self.own = self.own, {s for s in self.own if s > last}
                self.emit([Change(ns, key, "delete" if d else "set", seq, "process")
                           for ns, key, d, seq in rows if seq not in own])
        except sqlite3.Error as e:
            from toolboxv2.tb_logger import get_logger
            get_logger().error("tb_data: notify poller stopped (%s): %s", self.db_path, e)
        finally:
            con.close()

    def close(self):
        self.stop_ev.set()
        t = self.thread
        if t is not None and t is not threading.current_thread():
            t.join(10)
        self.thread = None
