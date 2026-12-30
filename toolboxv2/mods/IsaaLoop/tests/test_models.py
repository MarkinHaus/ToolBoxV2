"""The agent works with two models, fast and complex: one for both or each on its own (T63-T66)."""
import os
import sys
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import LoopTest, submit, value                            # noqa: E402

from toolboxv2.mods.IsaaLoop.agent import choose_models                 # noqa: E402


class Choice(unittest.TestCase):
    def test_what_counts(self):
        env = {"FASTMODEL": "o/ef", "COMPLEXMODEL": "o/ec"}
        for given, want in (({}, "o/ef,o/ec"), ({"both": "o/m"}, "o/m"), ({"fast": "o/f"}, "o/f,o/ec"),
                            ({"complex_": "o/c"}, "o/ef,o/c"), ({"both": "o/m", "complex_": "o/c"}, "o/m,o/c"),
                            ({"both": "o/m", "fast": "o/f"}, "o/f,o/m"), ({"both": "o/f,o/c"}, "o/f,o/c"),
                            ({"now": "o/nf,o/nc"}, "o/nf,o/nc"), ({"now": "o/nf,o/nc", "fast": "o/nc"}, "o/nc"),
                            ({"now": "o/n", "complex_": "o/c"}, "o/n,o/c")):
            with self.subTest(given), mock.patch.dict(os.environ, env):
                self.assertEqual(want, choose_models(**given))
        for env, want in (({"FASTMODEL": "", "COMPLEXMODEL": "o/c"}, "o/c"), ({"FASTMODEL": "o/f", "COMPLEXMODEL": ""}, "o/f"),
                          ({"FASTMODEL": "", "COMPLEXMODEL": ""}, "")):
            with self.subTest(env), mock.patch.dict(os.environ, env):
                self.assertEqual(want, choose_models())


class Models(LoopTest):
    def played(self, *names):
        """-> {name: how often it was asked}; every one can do the work"""
        self.asked = dict.fromkeys(names, 0)
        work = self.e.model([value(2), submit()], [value(3), submit()])

        def model(name):
            def answer(prompt, body):
                self.asked[name] += 1
                return work(prompt, body)
            return answer
        for n in names:
            self.e.llm.models[n] = model(n)

    def test_both_arrive_in_the_agent(self):
        self.played("eins", "zwei")
        out = self.e.loop("start", self.e.package(self.e.project()), "--fast", "openai/eins", "--complex", "openai/zwei")
        self.assertIn("openai/eins (Fast)", out)
        self.assertIn("openai/zwei (Complex)", out)
        self.assertEqual("openai/eins,openai/zwei", self.e.status()["model"])
        self.assertTrue(all(self.asked.values()), self.asked)

    def test_one_for_everything(self):
        self.played("eins")
        wrong = []                                          # those of the environment stay out of it
        for name in ("fast", "complex"):
            self.e.llm.models[name] = lambda p, b: wrong.append(b) or 500
        self.e.loop("start", self.e.package(self.e.project()), "--model", "openai/eins")
        self.assertEqual(("openai/eins", "keep"), (self.e.status()["model"], self.e.results()[-1]["decision"]))
        self.assertEqual([], wrong)

    def test_a_busy_model_is_not_replaced(self):
        self.played("gpt-4o", "gpt-4o-mini", "gpt-4-turbo", "gpt-3.5-turbo")
        work, busy = self.e.llm.models["gpt-4o"], [429]
        self.e.llm.models["gpt-4o"] = lambda p, b: busy.pop() if busy and b.get("tools") else work(p, b)
        self.e.loop("start", self.e.package(self.e.project()), "--model", "openai/gpt-4o")
        self.assertEqual("keep", self.e.results()[-1]["decision"])
        self.assertEqual({"gpt-4o"}, {n for n, asked in self.asked.items() if asked})

    def test_others_when_it_goes_on(self):
        self.played("eins", "zwei")
        self.e.loop("start", self.e.package(self.e.project()), "--model", "openai/eins")
        self.e.loop("resume", "--rounds", 2, "--model", "nix/da", code=1)
        self.assertEqual(("openai/eins", 1), (self.e.status()["model"], self.e.status()["rounds"]))
        before = self.asked["eins"]
        self.e.loop("resume", "--rounds", 2, "--model", "openai/zwei")
        self.assertEqual((before, "openai/zwei"), (self.asked["eins"], self.e.status()["model"]))
        self.assertGreater(self.asked["zwei"], 0)

    def test_wrong_ones(self):
        package = self.e.package(self.e.project())
        for args in (["--model", "a,b,c"], ["--model", "openai/x", "--complex", "nix/da"], ["--model", "openai/x", "--fast", "nix/da"]):
            self.assertNotIn("Traceback", self.e.loop("check", package, *args, code=1))
        self.assertIn("--model", self.e.loop("check", package, code=1, env={"FASTMODEL": "", "COMPLEXMODEL": ""}))


if __name__ == "__main__":
    unittest.main()
