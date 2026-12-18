"""specs.md §6 (Datei, Offset, Aufräumen), F1/F16/F19: files live under
resolve(paths.logs_dir), one file per category and UTC day, cleanup never
loses unsent data.
"""
import datetime as dt
import json
import os
import shutil
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from ._helpers import LoggerCase, read_jsonl, wait_until


class LocationTest(LoggerCase):

    def test_default_is_tb_home_logs_not_cwd(self):
        other = Path(tempfile.mkdtemp(prefix="tbl_cwd_"))
        self.addCleanup(shutil.rmtree, other, True)
        old = os.getcwd()
        os.chdir(other)
        self.addCleanup(os.chdir, old)
        self.start()
        self.tbl.get_logger().error("where am i")
        self.tbl.flush()
        today = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%d")
        self.assertEqual([p.name for p in self.files("error")], [f"error-{today}.jsonl"])
        self.assertFalse((other / "logs").exists())

    def test_absolute_logs_dir_from_manifest(self):
        target = self.tmp / "elsewhere"
        self.start(logs_dir=str(target).replace("\\", "/"))
        self.tbl.get_logger().error("x")
        self.tbl.flush()
        self.assertEqual(len(list(target.glob("error-*.jsonl"))), 1)
        self.assertFalse(self.logs.exists())


class RotationTest(LoggerCase):

    def test_new_file_per_utc_day(self):
        # process boundary: wall clock
        day1 = dt.datetime(2030, 5, 1, 23, 59, 59, tzinfo=dt.timezone.utc).timestamp()
        now = [day1]
        with mock.patch("time.time", lambda: now[0]), \
             mock.patch("time.time_ns", lambda: int(now[0] * 1e9)):
            self.start()
            log = self.tbl.get_logger()
            log.error("late")
            now[0] += 2
            log.error("early next day")
            self.assertTrue(self.tbl.flush())
        names = [p.name for p in self.files("error")]
        self.assertEqual(names, ["error-2030-05-01.jsonl", "error-2030-05-02.jsonl"])
        self.assertEqual([r["msg"] for r in read_jsonl(self.files("error")[1])], ["early next day"])

    def test_lines_are_appended_whole(self):
        self.start()
        log = self.tbl.get_logger()
        for i in range(2000):
            log.error("line %d %s", i, "x" * 200)
        self.tbl.flush()
        recs = self.lines("error")
        self.assertEqual([r["msg"].split()[1] for r in recs], [str(i) for i in range(2000)])


class CleanupTest(LoggerCase):
    """Cleanup runs at start(); age is taken from the file's day, size over all files."""

    def _old(self, name, size=100, sent=None):
        self.logs.mkdir(parents=True, exist_ok=True)
        p = self.logs / name
        line = json.dumps({"msg": "o" * 50}) + "\n"
        p.write_text(line * max(1, size // len(line)), encoding="utf-8")
        return p

    def _state(self, offsets):
        (self.logs / ".send-state.json").write_text(json.dumps(offsets), encoding="utf-8")

    def test_old_files_removed_unsent_and_audit_kept(self):
        sent = self._old("error-2020-01-01.jsonl")
        unsent = self._old("error-2020-01-02.jsonl")
        audit = self._old("audit-2020-01-01.jsonl")
        system = self._old("system-2020-01-01.jsonl")        # sending off -> nothing to keep
        self._state({sent.name: sent.stat().st_size, unsent.name: 10})
        self.start(endpoint="https://127.0.0.1:9", extra="  cleanup: {max_age_days: 30}\n")
        self.assertFalse(sent.exists())
        self.assertTrue(unsent.exists())
        self.assertTrue(audit.exists())
        self.assertFalse(system.exists())

    def test_size_limit_deletes_oldest_first(self):
        files = [self._old(f"system-2099-01-0{i}.jsonl", size=600 * 1024) for i in (1, 2, 3)]
        self.start(extra="  cleanup: {max_age_days: 36500, max_size_mb: 1}\n")
        self.assertEqual([f.exists() for f in files], [False, False, True])

    def test_audit_removed_when_keep_audit_false(self):
        audit = self._old("audit-2020-01-01.jsonl")
        self.start(extra="  cleanup: {max_age_days: 30, keep_audit: false}\n")
        self.assertFalse(audit.exists())


class SendStateTest(LoggerCase):

    def test_state_file_holds_byte_offset_per_file(self):
        srv = self.server()
        self.start(endpoint=srv.endpoint)
        self.tbl.get_logger().error("one")
        self.assertTrue(self.tbl.flush())
        f = self.files("error")[0]
        state = json.loads((self.logs / ".send-state.json").read_text(encoding="utf-8"))
        self.assertEqual(state, {f.name: f.stat().st_size})


if __name__ == "__main__":
    unittest.main()
