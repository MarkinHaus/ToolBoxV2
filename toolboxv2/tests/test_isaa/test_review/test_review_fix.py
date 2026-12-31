"""After the report: repair as a patch that is reviewed again, "that is no error", settings (specs §2, §8, S54)."""
import subprocess
import unittest

from review_env import BUG, PRICES, PROBE, ReviewTest, git, proven, suspect

from toolboxv2.tb_core.localCLI.tests._terminal import ENTER, Terminal

EFFECT = suspect()["effect"]
TEST = f"{PROBE}/tests/test_fifty.py"
REPAIR = (f"sed -i 's/{BUG[1]}/{BUG[0]}/' new/{PRICES}",
          f"printf 'import unittest\\nfrom toolboxv2.mods.Probe import prices\\n\\n\\nclass FiftyTest(unittest.TestCase):\\n"
          f"    def test_fifty(self):\\n        self.assertEqual(prices.shipping(50), 0)\\n' > new/{TEST}")


class FixTest(ReviewTest):
    def setUp(self):
        super().setUp()
        self.e.change()
        self.e.write("README.md", "staged\n")
        git(self.e.repo, "add", "README.md")
        self.team()

    def team(self, fix=REPAIR, suspects=None, verdicts=None):
        return self.e.team([suspect()] if suspects is None else suspects, verdicts or {EFFECT: proven()}, fix=fix)

    def patches(self):
        folder = self.e.last().folder
        return sorted(folder.glob("*.patch")) if folder else []


class Repair(FixTest):
    def test_the_run_asks_nothing_and_names_the_command(self):
        """S46"""
        r = self.e.review()
        self.assertEqual([EFFECT], r.effects)
        self.assertNotIn("fix", self.e.agents.started)
        self.assertIn(f"tb -m review --kwargs run={r.data['run']} fix=F1", r.text)

    def test_the_patch_is_a_file_and_is_reviewed(self):
        """S1, S2, S47-S50, S56"""
        first = self.e.review().data["run"]
        before = self.e.snapshot()
        self.team((*REPAIR, "echo x > new/.env"))
        r = self.e.review(run=first, fix="F1")
        self.assertEqual(before, self.e.snapshot())
        [patch] = self.patches()
        text = patch.read_text()
        self.assertIn(f"+    return 0 if {BUG[0]}", text)
        self.assertIn("test_fifty", text)
        self.assertNotIn(".env", text)                                  # Git ignores it
        self.assertNotIn("staged", text)                                # only the repair, nothing that was open before
        applied = subprocess.run(["git", "apply", "--check", str(patch)], cwd=self.e.repo, capture_output=True, text=True)
        self.assertEqual("", applied.stderr)
        told = self.e.agents.told("fix")
        for part in (EFFECT, PRICES, "test_prices.py", "50 included"):  # finding, file, tests, rule
            self.assertIn(part, told)
        self.assertEqual(1, self.e.agents.started["A"])                 # reviewed again, without being asked
        self.assertEqual("clean", r.returned["status"], r.text)
        self.assertIn("IN ORDNUNG", "\n".join(r.text.splitlines()[:4]))

    def test_a_patch_with_a_new_error_is_called_broken(self):
        """S56"""
        self.e.review()
        extra = suspect("Gifts start too late", line=14)
        breaks = proven(f"cd {PROBE} && python -c 'import prices; assert prices.gift(100)'")
        self.team((*REPAIR, f"sed -i 's/total >= 100/total > 100/' new/{PRICES}"), [extra], {extra["effect"]: breaks})
        r = self.e.review(fix="F1")
        self.assertEqual([extra["effect"]], r.effects)
        self.assertIn("DEFEKT", "\n".join(r.text.splitlines()[:4]))
        self.assertEqual(1, len(self.patches()))

    def test_a_patch_that_could_not_be_checked_is_called_unsure(self):
        """S56, S4: without a new test nobody knows whether the error comes back."""
        self.e.review()
        self.team(REPAIR[:1], [])
        r = self.e.review(fix="F1")
        self.assertIn("UNSICHER", "\n".join(r.text.splitlines()[:4]))
        self.assertEqual("incomplete", r.returned["status"])

    def test_not_repaired_is_said(self):
        """S48, S49: useless, or bought with another test"""
        self.e.review()
        tests = f"new/{PROBE}/tests/test_prices.py"
        for name, fix in (("does nothing", ()), ("does not help", REPAIR[1:]),
                          ("breaks a test", (*REPAIR, f"sed -i 's/1.19/1.20/' new/{PRICES}")),
                          ("weakens a test", (*REPAIR, f"sed -i 's/self.assertEqual(prices.shipping(10), 4.9)/pass/' {tests}")),
                          ("changes a test", (*REPAIR, f"sed -i 's/shipping(10)/shipping(11)/' {tests}"))):
            with self.subTest(name):
                self.team(fix)
                before = self.e.last().count
                r = self.e.review(fix="F1")
                self.assertIn("fix", self.e.agents.started)
                self.assertEqual(before + 1, r.count)
                self.assertIn("nicht behoben", r.out)
                self.assertEqual("incomplete", r.returned["status"])
                self.assertEqual([], self.patches())

    def test_unknown_finding_or_run(self):
        first = self.e.review().data["run"]
        for kw, word in (({"fix": "F9"}, "F9"), ({"run": 99, "fix": "F1"}, "99"), ({"run": first, "reject": "F9"}, "F9")):
            with self.subTest(kw):
                r = self.e.review(**kw)
                self.assertIn(word, r.out)
                self.assertNotEqual(0, r.code)
                self.assertNotIn("fix", self.e.agents.started)


class NoError(FixTest):
    def test_rejected_finding_does_not_come_back(self):
        """S54: the same line somewhere else in the file is the same finding."""
        run = self.e.review().data["run"]
        self.e.review(run=run, reject="F1")
        self.e.change(("from pathlib import Path\n", "from pathlib import Path\n\n# one more line\n"))
        self.e.agents.suspects[0]["line"] += 2
        self.assertEqual([], self.e.review().effects)
        self.e.change((f"return 0 if {BUG[1]} else 4.9", f"return 0 if {BUG[1]} else 4.90"))      # another line, so another finding
        self.assertEqual([EFFECT], self.e.review().effects)


class Settings(FixTest):
    def wait(self, t, what):
        """Until it is on the screen. A program that has ended will not show it any more."""
        t.until(lambda screen: what in screen or t.ended(), 120)
        t.settle()
        self.assertIn(what, t.text())

    def test_saved_and_never_asked_again(self):
        """S8: two questions (fast, complex); empty means "as in the manifest"."""
        t = Terminal(self, self.e.argv(settings="true"), self.e.env(), self.e.repo, rows=60, cols=160)
        self.wait(t, "fast [")
        t.press("openai/mine" + ENTER)
        self.wait(t, "complex [")
        t.press(ENTER)
        t.exit(30)
        self.assertEqual([], self.e.agents.bodies)
        self.e.llm.models["mine"] = self.e.agents
        self.assertEqual({"fast": "openai/mine", "complex": "openai/complex"}, self.e.review().data["models"])

    def test_named_models_are_saved_without_a_question(self):
        """S8: works without a terminal, so in localUI too."""
        self.e.llm.models["mine"] = self.e.agents
        self.assertEqual(0, self.e.review(settings="true", complex="openai/mine").code)
        self.assertEqual([], self.e.agents.bodies)
        self.assertEqual({"fast": "openai/fast", "complex": "openai/mine"}, self.e.review().data["models"])


if __name__ == "__main__":
    unittest.main()
