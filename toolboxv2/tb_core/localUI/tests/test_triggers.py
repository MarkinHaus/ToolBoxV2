"""Ausloeser rechnen; die Uhr kommt als Argument (specs E13, §12)."""
import unittest
from datetime import datetime, timedelta

from toolboxv2.tb_core.localUI import triggers as T

MO = datetime(2027, 1, 4, 7, 0)  # Montag


def daily(time="08:00", days=()):
    return {"id": "d", "flow": "f", "type": "daily", "time": time, "days": list(days)}


def after(on="ok", src="a", flow="b", **kw):
    return {"id": f"{src}{flow}{on}", "flow": flow, "type": "after", "after": src, "on": on, **kw}


class NextRunTest(unittest.TestCase):

    def test_daily(self):
        self.assertEqual(datetime(2027, 1, 4, 8, 0), T.next_run(daily(), MO))
        self.assertEqual(datetime(2027, 1, 5, 8, 0), T.next_run(daily(), MO.replace(hour=8)))

    def test_weekdays(self):
        """0 = Montag."""
        self.assertEqual(datetime(2027, 1, 8, 17, 0), T.next_run(daily("17:00", [4]), MO))
        self.assertEqual(datetime(2027, 1, 11, 6, 0), T.next_run(daily("06:00", [0]), MO))

    def test_every(self):
        self.assertEqual(MO + timedelta(minutes=15),
                         T.next_run({"id": "e", "flow": "f", "type": "every", "minutes": 15}, MO))

    def test_after_and_paused_have_no_time(self):
        self.assertIsNone(T.next_run(after(), MO))
        self.assertIsNone(T.next_run({**daily(), "paused": True}, MO))


class MissedTest(unittest.TestCase):

    def test_missed_is_counted_not_run(self):
        """UI war von Mo 07:00 bis Do 09:00 aus: vier Termine verpasst."""
        self.assertEqual(4, T.missed(daily(), MO, MO + timedelta(days=3, hours=2)))
        self.assertEqual(0, T.missed(daily(), MO, MO + timedelta(minutes=30)))

    def test_long_absence_stays_fast(self):
        t = {"id": "e", "flow": "f", "type": "every", "minutes": 1}
        self.assertEqual(3 * 365 * 24 * 60, T.missed(t, MO, MO + timedelta(days=3 * 365)))


class ValidateTest(unittest.TestCase):

    def test_good(self):
        for t in (daily(), daily("23:59", [0, 6]), after(), {"flow": "f", "type": "every", "minutes": 1}):
            self.assertIsNone(T.validate(t), t)

    def test_bad(self):
        for t in (daily("25:00"), daily("8 Uhr"), daily("08:00", [7]), after("vielleicht"), after(src=""),
                  {"flow": "f", "type": "every", "minutes": 0}, {"flow": "f", "type": "every", "minutes": "x"},
                  {"flow": "f", "type": "cron"}, {"type": "daily", "time": "08:00"}, {}):
            with self.subTest(t=t):
                self.assertTrue(T.validate(t))


class FollowersTest(unittest.TestCase):

    def names(self, triggers, status, depth=0):
        return [t["flow"] for t in T.followers(triggers, "a", status, depth)]

    def test_condition(self):
        ts = [after("ok", flow="o"), after("error", flow="e"), after("always", flow="i"), after("ok", src="z", flow="z")]
        self.assertEqual(["o", "i"], self.names(ts, "ok"))
        self.assertEqual(["e", "i"], self.names(ts, "error"))

    def test_stopped_starts_nothing(self):
        self.assertEqual([], self.names([after("always")], "stopped"))

    def test_paused(self):
        self.assertEqual([], self.names([after("ok", paused=True)], "ok"))

    def test_chain_depth_10(self):
        """a -> a laeuft sonst endlos."""
        ts = [after("ok", flow="a")]
        self.assertEqual(["a"], self.names(ts, "ok", 9))
        self.assertEqual([], self.names(ts, "ok", 10))


if __name__ == "__main__":
    unittest.main()
