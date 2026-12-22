"""specs.md §8 (E10): watch im eigenen Prozess sofort, anderer Prozess über den Poller, Import."""
import io
import threading
import time
import unittest

from ._helpers import APP, DataCase, wait_until

POLL_MS = 100
TOLERANCE_S = 2.0

_WRITER = r"""
from toolboxv2 import tb_data
ns = tb_data.open_store(ARGS[0]).namespace("t")
for op in ARGS[1:]:                      # "set:<key>" | "del:<key>"
    verb, key = op.split(":", 1)
    if verb == "set":
        ns.set(key, b"from child")
    else:
        ns.delete(key)
print("done")
"""


class Collect:
    def __init__(self):
        self.items = []
        self.threads = []
        self.lock = threading.Lock()

    def __call__(self, change):
        with self.lock:
            self.items.append(change)
            self.threads.append(threading.get_ident())

    def keys(self):
        return [(c.key, c.op, c.origin) for c in self.items]


class LocalTest(DataCase):

    def test_own_process_immediately_in_writing_thread(self):
        """Callback direkt nach COMMIT im schreibenden Thread, origin local."""
        ns = self.ns()
        got = Collect()
        ns.watch("USER::", got)
        ns.set("USER::u1", b"1")
        self.assertEqual(got.keys(), [("USER::u1", "set", "local")])   # before set returned
        self.assertEqual(got.threads, [threading.get_ident()])
        c = got.items[0]
        self.assertEqual(c.ns, "t")
        self.assertEqual(c.seq, self.open().status()["seq"])
        ns.delete("USER::u1")
        ns.update("USER::u2", lambda old: b"x")
        self.assertEqual(got.keys()[1:], [("USER::u1", "delete", "local"), ("USER::u2", "set", "local")])

    def test_prefix_filter_group_and_subgroup_and_namespace(self):
        store = self.open()
        ns = store.namespace("t")
        group, sub, everything, other_ns = Collect(), Collect(), Collect(), Collect()
        ns.watch("USER::", group)
        ns.watch("USER::u1::", sub)
        ns.watch("", everything)
        store.namespace("u").watch("", other_ns)
        for k in ("USER::u1::a", "USER::u2::b", "OTHER::c"):
            ns.set(k, b"1")
        self.assertEqual([c.key for c in group.items], ["USER::u1::a", "USER::u2::b"])
        self.assertEqual([c.key for c in sub.items], ["USER::u1::a"])
        self.assertEqual(len(everything.items), 3)
        self.assertEqual(other_ns.items, [])

    def test_watch_close_stops_callbacks(self):
        ns = self.ns()
        got = Collect()
        w = ns.watch("", got)
        ns.set("a", b"1")
        w.close()
        ns.set("b", b"1")
        self.assertEqual([c.key for c in got.items], ["a"])

    def test_callback_error_does_not_break_write_and_goes_to_tb_logger(self):
        """§8: Fehler im Callback → tb_logger, Schreiben bleibt gültig, andere Watcher laufen."""
        self.start_logger()
        ns = self.ns()

        def bad(change):
            raise RuntimeError("callback exploded")
        good = Collect()
        ns.watch("", bad)
        ns.watch("", good)
        ns.set("k", b"v")                                   # must not raise
        self.assertEqual(ns.get("k"), b"v")
        self.assertEqual([c.key for c in good.items], ["k"])
        self.assertIn("callback exploded", self.log_text("error"))

    def test_poll_thread_starts_with_first_watch(self):
        """Poll-Thread `tb-data-notify` startet mit dem ersten watch."""
        ns = self.ns()
        names = lambda: [t.name for t in threading.enumerate()]
        self.assertNotIn("tb-data-notify", names())
        ns.watch("", Collect())
        self.assertIn("tb-data-notify", names())
        self.open().close()                                   # P: close() beendet den Poller
        wait_until(lambda: "tb-data-notify" not in names(), timeout=2.0, what="poller stopped")


class OtherProcessTest(DataCase):

    manifest_db = {"notify_poll_ms": POLL_MS}

    def test_other_process_change_arrives_via_poller(self):
        """Anderer Prozess schreibt → Callback innerhalb notify_poll_ms + Toleranz, origin process."""
        ns = self.ns()
        got = Collect()
        ns.watch("USER::", got)
        ns.set("USER::gone", b"x")
        got.items.clear()
        got.threads.clear()
        proc = self.child(_WRITER, APP, "set:USER::child", "del:USER::gone")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        t_done = time.monotonic()
        wait_until(lambda: len(got.items) >= 2, timeout=POLL_MS / 1000 + TOLERANCE_S,
                   what="poller delivers set + delete")
        self.assertLess(time.monotonic() - t_done, POLL_MS / 1000 + TOLERANCE_S)
        self.assertEqual(got.keys(), [("USER::child", "set", "process"),
                                      ("USER::gone", "delete", "process")])
        self.assertNotIn(threading.get_ident(), got.threads)       # delivered by the poll thread
        self.assertTrue(got.items[0].seq < got.items[1].seq)

    def test_poller_reports_latest_version_per_key(self):
        """P: §8 liest `seq > last` aus kv → Zwischenstände eines Keys verschmelzen zur letzten Version.
        Fällt eine Abfrage zwischen Set und Delete, sind es zwei Events (§19 T7); nie eins doppelt."""
        ns = self.ns()
        got = Collect()
        ns.watch("USER::", got)
        proc = self.child(_WRITER, APP, "set:USER::k", "del:USER::k")
        self.assertEqual(proc.returncode, 0, proc.stderr)
        wait_until(lambda: got.items and got.items[-1].op == "delete",
                   timeout=POLL_MS / 1000 + TOLERANCE_S, what="poller event")
        time.sleep(3 * POLL_MS / 1000)
        delete = ("USER::k", "delete", "process")
        self.assertIn(got.keys(), ([delete], [("USER::k", "set", "process"), delete]))
        before = got.keys()                       # the next change must not repeat old events
        self.assertEqual(self.child(_WRITER, APP, "set:USER::z").returncode, 0)
        wait_until(lambda: len(got.items) > len(before), timeout=TOLERANCE_S, what="next event")
        time.sleep(3 * POLL_MS / 1000)
        self.assertEqual(got.keys(), before + [("USER::z", "set", "process")])

    def test_other_process_prefix_filter(self):
        ns = self.ns()
        got = Collect()
        ns.watch("USER::", got)
        self.assertEqual(self.child(_WRITER, APP, "set:OTHER::x").returncode, 0)
        self.assertEqual(self.child(_WRITER, APP, "set:USER::y").returncode, 0)
        wait_until(lambda: got.items, timeout=TOLERANCE_S)
        time.sleep(3 * POLL_MS / 1000)
        self.assertEqual(got.keys(), [("USER::y", "set", "process")])

    def test_own_writes_not_delivered_twice_by_poller(self):
        """Eigene Seqs werden vom Poller übersprungen."""
        ns = self.ns()
        got = Collect()
        ns.watch("", got)
        ns.set("k", b"1")
        time.sleep(5 * POLL_MS / 1000)
        self.assertEqual(got.keys(), [("k", "set", "local")])


class ImportOriginTest(DataCase):

    def test_import_changes_have_origin_import(self):
        a = self.open()
        a.namespace("t").set("USER::a", b"1")
        buf = io.BytesIO()
        info = a.export(buf)
        a.close()
        self.use_home(self.tmp / "home_b")
        ns = self.ns()
        got = Collect()
        ns.watch("USER::", got)
        buf.seek(0)
        self.open().import_(buf, info.package_key)
        self.assertEqual(got.keys(), [("USER::a", "set", "import")])
        self.assertEqual(got.threads, [threading.get_ident()])


if __name__ == "__main__":
    unittest.main()
