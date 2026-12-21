"""specs.md §7 (E9): 3 echte Prozesse × 300 update_json = 900, Gegenprobe < 900; StoreBusy (§10)."""
import sqlite3
import time
import unittest

from ._helpers import APP, DataCase

_WORKER = r"""
import time
from pathlib import Path
from toolboxv2 import tb_data
app, mode, go = ARGS
ns = tb_data.open_store(app).namespace("cnt")
end = time.monotonic() + 60
while not Path(go).exists():             # start together, so the writers really overlap
    if time.monotonic() > end:
        raise SystemExit("no go signal")
    time.sleep(0.005)
for _ in range(300):
    if mode == "update":
        ns.update_json("n", lambda v: (v or 0) + 1)
    else:                                  # Gegenprobe: getrennt lesen und schreiben
        v = ns.get_json("n") or 0
        time.sleep(0)                      # yield, as a real caller between two calls would
        ns.set_json("n", v + 1)
print("done")
"""


class ConcurrencyTest(DataCase):

    def _run(self, mode: str) -> int:
        store = self.open()
        store.namespace("cnt").set_json("n", 0)
        go = self.tmp / f"go_{mode}"
        procs = [self.spawn(_WORKER, APP, mode, str(go)) for _ in range(3)]
        time.sleep(0.5)                    # all three import and open the store
        go.touch()
        for p in procs:
            out, err = p.communicate(timeout=120)
            self.assertEqual(p.returncode, 0, err)
        return store.namespace("cnt").get_json("n")

    def test_three_processes_update_json_900_and_split_get_set_loses(self):
        """Handprüfung §7: drei Prozesse zählen je 300 hoch → 900. Gegenprobe im selben Test:
        get_json + set_json verliert Updates (< 900), der Aufbau sieht den Fehler also."""
        self.assertEqual(self._run("update"), 900)
        lost = self._run("split")
        self.assertLess(lost, 900, "split get/set should lose updates; the setup cannot see E9")


class BusyTest(DataCase):

    manifest_db = {"busy_timeout_s": 1}

    def test_store_busy_when_lock_held_longer_than_busy_timeout(self):
        """§10: StoreBusy nach busy_timeout_s, Meldung nennt Ursache; danach wieder schreibbar."""
        ns = self.ns()
        ns.set("k", b"1")
        con = sqlite3.connect(str(self.db_path()), timeout=0, isolation_level=None)
        con.execute("BEGIN IMMEDIATE")                       # another writer holds the lock
        try:
            t = time.monotonic()
            with self.assertRaises(self.tbd.StoreBusy) as cm:
                ns.set("k", b"2")
            took = time.monotonic() - t
            self.assertGreaterEqual(took, 0.8)
            self.assertLess(took, 5.0)
            self.assertIsInstance(cm.exception, self.tbd.DataError)
            self.assertIn("busy_timeout_s", str(cm.exception))
            with self.assertRaises(self.tbd.StoreBusy):
                ns.update("k", lambda old: b"3")
        finally:
            con.execute("ROLLBACK")
            con.close()
        self.assertEqual(ns.get("k"), b"1")
        ns.set("k", b"4")
        self.assertEqual(ns.get("k"), b"4")


if __name__ == "__main__":
    unittest.main()
