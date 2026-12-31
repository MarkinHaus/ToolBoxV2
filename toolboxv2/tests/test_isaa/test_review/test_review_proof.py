"""What gets into the report: suspicion, proof, hidden errors (specs §6, §7). The model is played, the commands are real."""
import json
import unittest

from review_env import (
    BUG,
    CAUGHT,
    PRICES,
    PROBE,
    SEEDS,
    SHOWS_BUG,
    ReviewTest,
    check,
    line_of,
    proven,
    suspect,
)

EFFECT = suspect()["effect"]


class Proof(ReviewTest):
    def result(self, verdict, **kw):
        self.e.team([suspect(**kw)], {EFFECT: verdict})
        self.e.change()
        return self.e.review()

    def levels(self, verdict, **kw):
        return [f["level"] for f in self.result(verdict, **kw).data["findings"]]

    def test_command_that_shows_it(self):
        """S31, S32: B gets the place and the effect, not what A thinks about it"""
        self.assertEqual(["proven"], self.levels(proven()))
        told = self.e.agents.told("B")
        self.assertIn(EFFECT, told)
        self.assertIn(PRICES, told)
        self.assertNotIn("GRUND-VON-A", told)

    def test_command_that_shows_nothing(self):
        """S32: the agent claims it, but the program runs the command itself."""
        r = self.result(proven(check("prices.shipping(60) == 0")))
        self.assertEqual([], r.effects)
        self.assertNotIn(EFFECT, r.text)
        self.assertIn(EFFECT, json.dumps(r.data["discarded"]))

    def test_command_that_cannot_run(self):
        """S32: "fails in new, not in old" must not be true by accident; this one fails everywhere."""
        r = self.result(proven("no-such-program"))
        self.assertEqual([], r.effects)
        self.assertEqual(0, r.data["old"])                              # and it is no old error either

    def test_error_from_before(self):
        """S34: only a number"""
        r = self.result(proven(check("prices.net(119) == 1")))
        self.assertEqual([], r.effects)
        self.assertEqual(1, r.data["old"])
        self.assertNotIn(EFFECT, r.text)

    def test_quote_of_the_rule(self):
        """S32: for a rule the quote is the proof, if it is really there."""
        rule = {"level": "proven", "suggestion": "x", "file": f"{PROBE}/specs.md"}
        self.assertEqual(["proven"], self.levels({**rule, "quote": "Shipping is free from 50 on, 50 included"}))
        self.e.team([suspect()], {EFFECT: {**rule, "quote": "Shipping is always free"}})
        self.assertEqual([], self.e.review().effects)

    def test_way_through_the_code(self):
        """S33, S34: without a real place in the code it is an opinion."""
        way = {"level": "reasoned", "suggestion": "x"}
        self.assertEqual(["reasoned"], self.levels({**way, "path": [f"{PRICES}:9", f"{PRICES}:10"]}))
        for path in ([], [f"{PRICES}:9999"], ["nowhere.py:1"]):
            with self.subTest(path):
                self.e.team([suspect()], {EFFECT: {**way, "path": path}})
                self.assertEqual([], self.e.review().effects)

    def test_gap_in_the_tests(self):
        """S35: an error built into the changed line; a gap only if all tests stay green."""
        gap = {"level": "proven", "suggestion": "Test the value 50", "file": PRICES}
        self.assertEqual(["proven"], self.levels({**gap, "find_text": BUG[1], "replace_text": "total > 55"}, kind="test_gap"))
        for name, old, new in (("a test finds it", BUG[1], "total > 5"), ("text is not there", "total > 51", "total > 55")):
            with self.subTest(name):
                self.e.team([suspect(kind="test_gap")], {EFFECT: {**gap, "find_text": old, "replace_text": new}})
                self.assertEqual([], self.e.review().effects)


class Hidden(ReviewTest):
    def run_with(self, seeds=SEEDS, awake=1, verdicts=None, suspects=(), change=True):
        self.e.team(suspects or [suspect()], verdicts or {EFFECT: proven()}, seeds, awake)
        if change:
            self.e.change()
        self.before = self.e.snapshot()
        r = self.e.review(full="true")
        self.assertEqual(self.before, self.e.snapshot())
        return r

    def nowhere(self, r):
        """S41, S42: no trace of the hidden errors outside of the copy of A."""
        everything = self.e.agents.told("B") + r.text + json.dumps(r.data["findings"]) + json.dumps(r.data["facts"])
        for seed in SEEDS:
            self.assertNotIn(seed["new"], everything)
            self.assertNotIn(f"SEED {seed['new']}", r.out)

    def test_all_found(self):
        """S37-S43: they are in the copy of A, he finds them, nobody else ever sees them."""
        r = self.run_with()
        a = self.e.agents.told("A")
        for seed in SEEDS:
            self.assertIn(seed["new"], a)
        self.assertNotIn(SEEDS[0]["check"], a)                          # S38
        self.assertIs(True, r.returned["reliable"])
        self.assertEqual({"planted": 3, "found": 3}, {k: r.data["seeds"][k] for k in ("planted", "found")})
        self.assertEqual([EFFECT], r.effects)
        self.assertEqual(1, self.e.agents.started["A"])
        self.nowhere(r)

    def test_overlooked(self):
        """S43: he gets a second chance, then it says at the very top that the review cannot be trusted."""
        r = self.run_with(awake=0)
        self.assertEqual(2, self.e.agents.started["A"])
        self.assertIs(False, r.returned["reliable"])
        self.assertEqual(0, r.data["seeds"]["found"])
        self.assertIn("NICHT VERLÄSSLICH", "\n".join(r.text.splitlines()[:3]).upper())
        self.assertEqual([EFFECT], r.effects)
        self.nowhere(r)

    def test_found_on_the_second_try(self):
        """S43"""
        r = self.run_with(awake=2)
        self.assertIs(True, r.returned["reliable"])
        self.assertEqual(3, r.data["seeds"]["found"])

    def test_error_that_a_test_finds_is_no_exam(self):
        """S39: neither one that a test notices, nor one whose command proves nothing"""
        lame = {**SEEDS[0], "check": check("prices.gift(500) == 1")}
        r = self.run_with([CAUGHT, lame, SEEDS[2]])
        self.assertEqual(1, r.data["seeds"]["planted"])
        self.assertNotIn(CAUGHT["new"], self.e.agents.told("A"))
        self.assertNotIn(lame["new"], self.e.agents.told("A"))

    def test_nothing_to_hide(self):
        """S40: that is "not examined", not "reliable" """
        self.e.write("README.md", "only a text\n")
        r = self.run_with([], change=False)
        self.assertIsNone(r.returned["reliable"])
        self.assertTrue(r.not_checked("Prüfer"))

    def test_real_error_beside_a_hidden_one(self):
        """S42: A points at a hidden error, but there is a real one at the same place. B looks at the clean state and finds it."""
        real = {"level": "proven", "command": SHOWS_BUG, "suggestion": "x", "effect": "Fifty is not free"}
        r = self.run_with(verdicts={EFFECT: proven(), f"{PRICES}:{line_of(SEEDS[0]['old'])}": real},
                          suspects=[suspect("SEED at this place", line_of(SEEDS[0]["old"]))])
        self.assertIn("Fifty is not free", r.effects)
        self.assertNotIn("SEED", json.dumps(r.data["findings"]) + r.text)
        self.nowhere(r)

    def test_fast_stage_hides_nothing(self):
        """§4: not examined, and it does not claim anything else"""
        self.e.team([suspect()], {EFFECT: proven()}, SEEDS)
        self.e.change()
        r = self.e.review(full="false")
        self.assertNotIn("C", self.e.agents.started)
        self.assertIsNone(r.returned["reliable"])


if __name__ == "__main__":
    unittest.main()
