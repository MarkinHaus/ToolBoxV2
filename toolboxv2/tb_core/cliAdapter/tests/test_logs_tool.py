"""Tool `logs` on real log files (cliAdapter/specs.md §7; D7)."""
import datetime as dt
import json
import time
import unittest

from toolboxv2.tb_core import cliAdapter as A

from ._helpers import HomeCase

NOW = dt.datetime.now(dt.timezone.utc)


def entry(msg, level="INFO", cat="system", ago=0, **more):
    t = NOW - dt.timedelta(seconds=ago)
    return {"_timestamp": int(t.timestamp() * 1e6), "ts": t.strftime("%Y-%m-%dT%H:%M:%S.%fZ"), "level": level,
            "cat": cat, "logger": "toolboxV2", "msg": msg, **more}


class LogsCase(HomeCase):

    def setUp(self):
        super().setUp()
        self.t = self.tool("logs")

    def write(self, *entries):
        from toolboxv2.tb_logger import files, settings
        folder = settings.load().logs_dir
        for e in entries:
            files.append(files.day_file(folder, e["cat"], e["ts"][:10]), (json.dumps(e) + "\n").encode())
        return folder

    def messages(self, *path, **k):
        return [r.cells[-1] for r in self.page(self.t, *path, **k).rows]

    def go(self, path, key, **values):
        got = self.act(self.t, path, key, **values)
        self.assertIsInstance(got, A.Goto)
        return got.path


class LogsToolTest(LogsCase):

    def test_newest_first_from_all_categories(self):
        self.write(entry("alt", ago=30), entry("neu"), entry("mitte", "ERROR", "error", ago=10))
        self.assertEqual(["neu", "mitte", "alt"], self.messages())
        states = [r.state for r in self.page(self.t).rows]
        self.assertEqual("error", states[1])
        self.assertEqual(["neu"], self.messages(limit=1))

    def test_filters_add_up_and_can_be_taken_back(self):
        self.write(entry("a"), entry("b", "WARNING"), entry("c", "ERROR", "error"), entry("d", cat="audit"))
        errors = self.go([], "3")
        self.assertEqual(["c"], self.messages(*errors))
        self.assertEqual({"a", "b"}, set(self.messages(*self.go(errors, "1"))))
        self.assertEqual({"a", "b", "c", "d"}, set(self.messages(*self.go(errors, "0"))))
        warn = self.go([], "w")
        self.assertEqual({"b", "c"}, set(self.messages(*warn)))
        self.assertEqual({"b"}, set(self.messages(*self.go(warn, "1"))))
        self.assertEqual(4, len(self.messages(*self.go(warn, "w"))))

    def test_time_range(self):
        self.write(entry("alt", ago=7200), entry("frisch"))
        self.assertEqual(["frisch"], self.messages(*self.go([], "z", since="1h")))
        self.assertEqual(["frisch", "alt"], self.messages(*self.go([], "z", since="24h")))
        with self.assertRaises(A.ToolError):
            self.go([], "z", since="morgen")

    def test_search_in_message_logger_and_traceback(self):
        self.write(entry("a"), entry("Zahl falsch", "ERROR", "error", exc="Traceback\nValueError: Ofen"))
        self.assertEqual(["Zahl falsch"], self.messages(query="ofen"))
        self.assertEqual(["Zahl falsch"], self.messages(query="ZAHL"))
        self.assertEqual([], self.messages(query="gibtsnicht"))

    def test_entry(self):
        self.write(entry("erste\nzweite Zeile", "ERROR", "error", exc="Traceback\nValueError: Ofen", auftrag="abc"))
        row = self.page(self.t).rows[0]
        self.assertTrue(row.opens)
        self.assertNotIn("\n", "".join(row.cells))
        text = self.everything(self.page(self.t, row.id))
        for part in ("zweite Zeile", "ValueError: Ofen", "abc"):
            self.assertIn(part, text)

    def test_an_entry_keeps_its_place_when_new_ones_come(self):
        self.write(entry("gesucht", ago=5))
        row = self.page(self.t).rows[0]
        self.write(*(entry(f"neu {i}") for i in range(50)))
        self.assertIn("gesucht", self.everything(self.page(self.t, row.id)))

    def test_broken_line_is_no_end(self):
        """It keeps its place, also between the categories."""
        folder = self.write(entry("ganz alt", "ERROR", "error", ago=60), entry("davor", ago=2))
        with open(next(folder.glob("system-*.jsonl")), "a") as f:
            f.write("{halb\n")
        self.write(entry("danach"))
        self.assertEqual(["danach", "{halb", "davor", "ganz alt"], self.messages())

    def test_status_and_sending(self):
        self.write(entry("a"))
        page = self.page(self.t, *self.go([], "t"))
        self.assertEqual({"system", "audit", "error"}, {r.id for r in page.rows})
        before = self.row(page, "system").cells
        message = self.act(self.t, ["status"], "s", "system")
        self.assertIn("nächsten Start", message)
        self.assertNotEqual(before, self.row(self.page(self.t, "status"), "system").cells)

    def test_long_ones_are_commands_and_cleanup_needs_more(self):
        self.assertEqual(("logs", "flush"), tuple(self.act(self.t, [], "f").argv))
        with self.assertRaises(A.ToolError):
            self.act(self.t, [], "c", admin=False)
        with self.assertRaises(A.ToolError):
            self.act(self.t, [], "c", admin=True)

    def test_refreshes_by_itself(self):
        self.assertLessEqual(self.t.live, 1)


class LargeLogTest(LogsCase):
    """D7: 100 MB open in under a second, because only the end is read."""

    def test_large_file(self):
        folder = self.write(entry("erste", ago=60))
        file = next(folder.glob("system-*.jsonl"))
        block = b"".join((json.dumps(entry(f"Zeile {i} " + "x" * 200, ago=30)) + "\n").encode() for i in range(1000))
        with open(file, "ab") as f:
            while f.tell() < 100_000_000:
                f.write(block)
        self.write(entry("letzte"))
        start = time.monotonic()
        page = self.page(self.t, limit=100)
        self.assertLess(time.monotonic() - start, 1)
        self.assertEqual("letzte", page.rows[0].cells[-1])
        self.assertEqual(100, len(page.rows))


if __name__ == "__main__":
    unittest.main()
