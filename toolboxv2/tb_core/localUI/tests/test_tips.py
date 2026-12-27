"""Tipps: hilfreich, einzeilig, nie zweimal (specs E14, E22)."""
import unittest
from datetime import datetime, timedelta

from toolboxv2.tb_core.localUI import tips

NOW = datetime(2027, 1, 4, 12, 0)
VERSION = {"kind": "function", "name": "CloudM.Version"}


def runs(n, status="ok", trigger="button", age=1, **item):
    return [{**VERSION, **item, "status": status, "trigger": trigger,
             "started": (NOW - timedelta(hours=age + i)).isoformat()} for i in range(n)]


class TipsTest(unittest.TestCase):

    def pick(self, **kw):
        ctx = {"collection": [VERSION], "runs": [], "triggers": [], "dismissed": [], "isaa": False, "now": NOW, **kw}
        tip = tips.pick(ctx)
        if tip:
            self.assertEqual({"id", "text"}, set(tip))
            self.assertNotIn("\n", tip["text"])
            self.assertLessEqual(len(tip["text"]), 100)
        return tip

    def test_quiet_without_reason(self):
        self.assertIsNone(self.pick(runs=runs(1)))

    def test_empty_collection_gets_a_start_hint(self):
        self.assertIsNotNone(self.pick(collection=[]))

    def test_often_by_hand_suggests_schedule(self):
        flow = {"kind": "flow", "name": "bericht"}
        tip = self.pick(collection=[flow], runs=runs(5, **flow))
        self.assertIn("bericht", tip["text"])
        self.assertIsNone(self.pick(collection=[flow], runs=runs(5, trigger="schedule", **flow)))
        self.assertIsNone(self.pick(collection=[flow], runs=runs(5, age=24 * 30, **flow)))
        self.assertIsNone(self.pick(collection=[flow], runs=runs(5, **flow),
                                    triggers=[{"flow": "bericht", "type": "daily"}]))

    def test_repeated_failure(self):
        self.assertIn("CloudM.Version", self.pick(runs=runs(2, "error"))["text"])
        self.assertIsNone(self.pick(runs=runs(1, "ok") + runs(2, "error", age=5)))

    def test_dismissed_never_returns(self):
        tip = self.pick(collection=[])
        again = self.pick(collection=[], dismissed=[tip["id"]])
        self.assertNotEqual(tip["id"], (again or {}).get("id"))

    def test_dismissing_one_item_keeps_tips_for_others(self):
        a, b = {"kind": "flow", "name": "aaa"}, {"kind": "flow", "name": "bbb"}
        first = self.pick(collection=[a, b], runs=runs(6, **a) + runs(5, **b))
        second = self.pick(collection=[a, b], runs=runs(6, **a) + runs(5, **b), dismissed=[first["id"]])
        self.assertNotEqual(first["id"], second["id"])

    def test_isaa_is_never_mentioned_when_off(self):
        """Alle Tipps durchklicken, bis keiner mehr kommt."""
        for isaa in (False, True):
            seen, gone = [], []
            while tip := self.pick(collection=[], runs=runs(6, "error"), dismissed=gone, isaa=isaa):
                self.assertNotIn(tip["id"], gone)
                gone.append(tip["id"])
                seen.append(tip["text"].lower())
            self.assertTrue(seen)
            self.assertEqual(isaa, any("isaa" in t for t in seen), seen)


if __name__ == "__main__":
    unittest.main()
