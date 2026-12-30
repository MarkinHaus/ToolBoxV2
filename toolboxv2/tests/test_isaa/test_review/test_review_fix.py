"""After the report: questions in the terminal, repair, refuse, settings (specs §2, §8, S54). Real pseudo terminal."""
import re
import subprocess
import unittest

from review_env import BUG, PRICES, PROBE, ReviewTest, git, proven, suspect

from toolboxv2.tb_core.localCLI.tests._terminal import ENTER, Terminal

EFFECT = suspect()["effect"]
TEST = f"{PROBE}/tests/test_fifty.py"
REPAIR = (f"sed -i 's/{BUG[1]}/{BUG[0]}/' new/{PRICES}",
          f"printf 'import unittest\\nfrom toolboxv2.mods.Probe import prices\\n\\n\\nclass FiftyTest(unittest.TestCase):\\n"
          f"    def test_fifty(self):\\n        self.assertEqual(prices.shipping(50), 0)\\n' > new/{TEST}")
QUESTION, APPLY = "Beheben?", "übernehmen"


class FixTest(ReviewTest):
    def setUp(self):
        super().setUp()
        self.e.change()
        self.e.write("README.md", "staged\n")
        git(self.e.repo, "add", "README.md")
        self.team()

    def team(self, fix=REPAIR):
        return self.e.team([suspect()], {EFFECT: proven()}, fix=fix)

    def open(self, **kw):
        return Terminal(self, self.e.argv(**kw), self.e.env(), self.e.repo, rows=60, cols=160)

    def wait(self, t, what):
        """Until it is on the screen. A program that has ended will not show it any more."""
        t.until(lambda screen: what in screen or t.ended(), 120)
        t.settle()
        self.assertIn(what, t.text())
        return t.text()

    def patches(self):
        folder = self.e.last().folder
        return sorted(folder.glob("*.patch")) if folder else []


class Ask(FixTest):
    def test_enter_changes_nothing(self):
        """S46"""
        before = self.e.snapshot()
        t = self.open()
        self.wait(t, QUESTION)
        t.press(ENTER)
        t.exit(30)
        self.assertEqual(before, self.e.snapshot())
        self.assertNotIn("fix", self.e.agents.started)

    def test_yes_brings_the_patch_into_the_files(self):
        """S1, S47-S50: only the files. No commit, the index stays."""
        _, _, refs, head = self.e.snapshot()
        staged = git(self.e.repo, "diff", "--cached")
        t = self.open()
        self.wait(t, QUESTION)
        t.press("F1" + ENTER)
        shown = self.wait(t, APPLY)
        self.assertIn(f"+    return 0 if {BUG[0]}", shown)               # the patch is on the screen before the question
        self.assertIn(BUG[1], (self.e.repo / PRICES).read_text())        # and not in the file
        t.press("j" + ENTER)
        t.exit(30)
        self.assertIn(BUG[0], (self.e.repo / PRICES).read_text())
        self.assertTrue((self.e.repo / TEST).is_file())
        self.assertEqual((refs, head, staged), (*self.e.snapshot()[2:], git(self.e.repo, "diff", "--cached")))
        told = self.e.agents.told("fix")
        for part in (EFFECT, PRICES, "test_prices.py", "50 included"):   # finding, file, tests, rule
            self.assertIn(part, told)

    def test_no_leaves_everything(self):
        """S50"""
        before = self.e.snapshot()
        t = self.open()
        self.wait(t, QUESTION)
        t.press("F1" + ENTER)
        self.wait(t, APPLY)
        t.press("n" + ENTER)
        t.exit(30)
        self.assertEqual(before, self.e.snapshot())
        self.assertEqual(1, len(self.patches()))

    def test_file_changed_meanwhile(self):
        """S50: what the user wrote in the meantime wins."""
        t = self.open()
        self.wait(t, QUESTION)
        t.press("F1" + ENTER)
        self.wait(t, APPLY)
        self.e.change(("return 1 if total >= 100 else 0", "return 2 if total >= 100 else 0"))
        before = self.e.snapshot()
        t.press("j" + ENTER)
        t.exit(30)
        self.assertEqual(before, self.e.snapshot())
        self.assertIn("inzwischen geändert", re.sub(r"\s+", " ", t.text()))

    def test_refused_finding_does_not_come_back(self):
        """S54: `-F1` refuses it. The same line somewhere else in the file is the same finding."""
        t = self.open()
        self.wait(t, QUESTION)
        t.press("-F1" + ENTER)
        t.exit(30)
        self.e.change(("from pathlib import Path\n", "from pathlib import Path\n\n# one more line\n"))
        self.e.agents.suspects[0]["line"] += 2
        self.assertEqual([], self.e.review().effects)
        self.e.change((f"return 0 if {BUG[1]} else 4.9", f"return 0 if {BUG[1]} else 5.9"))      # another line, so another finding
        self.assertEqual([EFFECT], self.e.review().effects)


class WithoutTerminal(FixTest):
    def test_fix_only_writes_the_patch(self):
        """S46, S50: fix=F1 takes the finding of the last run. Nobody can say yes here, so the files stay."""
        self.assertEqual([EFFECT], self.e.review().effects)
        self.assertNotIn("fix", self.e.agents.started)
        before = self.e.snapshot()
        self.e.review(fix="F1")
        self.assertEqual(before, self.e.snapshot())
        [patch] = self.patches()
        r = subprocess.run(["git", "apply", "--check", str(patch)], cwd=self.e.repo, capture_output=True, text=True)
        self.assertEqual("", r.stderr)
        self.assertIn("test_fifty", patch.read_text())

    def test_not_repaired_is_said(self):
        """S48, S49: useless, or bought with a weaker test"""
        self.e.review()
        weaker = f"sed -i 's/self.assertEqual(prices.shipping(10), 4.9)/pass/' new/{PROBE}/tests/test_prices.py"
        for name, fix in (("does nothing", ()), ("breaks a test", (*REPAIR, f"sed -i 's/1.19/1.20/' new/{PRICES}")),
                          ("weakens a test", (*REPAIR, weaker))):
            with self.subTest(name):
                self.team(fix)
                r = self.e.review(fix="F1")
                self.assertIn("fix", self.e.agents.started)
                self.assertIn("nicht behoben", r.out)
                self.assertEqual([], self.patches())

    def test_unknown_finding(self):
        self.e.review()
        r = self.e.review(fix="F9")
        self.assertIn("F9", r.out)
        self.assertNotIn("fix", self.e.agents.started)


class Settings(FixTest):
    def test_saved_and_never_asked_again(self):
        """S8: two questions (fast, complex); empty means "as in the manifest"."""
        t = self.open(settings="true")
        self.wait(t, "fast")
        t.press("openai/mine" + ENTER)
        self.wait(t, "complex")
        t.press(ENTER)
        t.exit(30)
        self.assertEqual([], self.e.agents.bodies)
        self.e.llm.models["mine"] = self.e.agents
        self.assertEqual({"fast": "openai/mine", "complex": "openai/complex"}, self.e.review().data["models"])


if __name__ == "__main__":
    unittest.main()
