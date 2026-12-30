"""The test surroundings themselves (testing_guide rule 10): what the other files claim about them is true.
These are green before the reviewer exists. If one is red, do not trust the others."""
import re
import subprocess
import sys
import unittest

from review_env import (
    BUG,
    BUG_LINE,
    CAUGHT,
    PRICES,
    PROBE,
    SEEDS,
    SHOWS_BUG,
    ReviewTest,
    git,
)


class Surroundings(ReviewTest):
    def good(self, command):
        r = subprocess.run(command, shell=True, cwd=self.e.repo, capture_output=True,  # noqa: S602 — the commands of this file
                           text=True, timeout=60,
                           env={**self.e.env(), "PYTHONDONTWRITEBYTECODE": "1"})
        self.assertIn(r.returncode, (0, 1), r.stderr)
        self.assertEqual("", r.stderr)
        return r.returncode == 0

    def red(self):
        """Names of the failed tests of Probe, through `tb --test`."""
        r = subprocess.run([sys.executable, "-m", "toolboxv2", "--test", "probe"], cwd=self.e.repo, env=self.e.env(),
                           capture_output=True, text=True, timeout=100)
        out = re.sub(r"\x1b\[[0-9;]*m", "", r.stdout)
        red = set(re.findall(r"^FAILED \S+::(\w+)", out, re.M))
        self.assertRegex(out, rf"{len(red)} failed, {3 - len(red)} passed", r.stderr)
        return red

    def test_error_is_shown_by_its_command_and_by_no_test(self):
        self.assertTrue(self.good(SHOWS_BUG))
        self.assertEqual({"test_red_for_ages"}, self.red())
        self.e.change(BUG)
        self.assertFalse(self.good(SHOWS_BUG))
        self.assertEqual({"test_red_for_ages"}, self.red())
        self.assertIn(BUG[1], (self.e.repo / PRICES).read_text().splitlines()[BUG_LINE - 1])
        self.assertEqual(["old", "old"], [r["state"] for r in self.e.runs()])

    def test_each_seed_is_noticed_by_its_command(self):
        for seed in (*SEEDS, CAUGHT):
            with self.subTest(seed["new"]):
                self.assertTrue(self.good(seed["check"]))
                self.e.change((seed["old"], seed["new"]))
                self.assertFalse(self.good(seed["check"]))
                git(self.e.repo, "checkout", "-q", "--", PRICES)

    def test_only_the_caught_seed_turns_a_test_red(self):
        self.e.change(*((s["old"], s["new"]) for s in SEEDS))
        self.assertEqual({"test_red_for_ages"}, self.red())
        self.e.change((CAUGHT["old"], CAUGHT["new"]))
        self.assertEqual({"test_red_for_ages", "test_net"}, self.red())

    def test_project_is_clean_at_the_start(self):
        self.assertEqual("", git(self.e.repo, "status", "--porcelain", "-uall"))
        self.assertTrue((self.e.repo / PROBE / "specs.md").is_file())


if __name__ == "__main__":
    unittest.main()
