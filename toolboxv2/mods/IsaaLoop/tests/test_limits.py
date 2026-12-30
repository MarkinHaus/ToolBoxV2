"""How many rounds and how long: from the package, at the start, and later for a run that is there already (T49-T52)."""
import sys
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import LoopTest, submit, value                            # noqa: E402

from toolboxv2.mods.IsaaLoop.package import load                        # noqa: E402


class Limits(LoopTest):
    def copy(self):
        return load(Path(self.e.status()["folder"]) / "package")

    def test_other_limits_at_the_start(self):
        package = self.e.package(self.e.project(), stop={"rounds": 1})
        before = (package / "env.yaml").read_text()
        self.e.model([value(2), submit()], [value(3), submit()])
        self.e.start(package, "--rounds", 2, "--minutes", 7.5)
        self.assertEqual([0, 1, 2], [r["round"] for r in self.e.results()])
        self.assertEqual((2, 7.5), (self.copy().stop.rounds, self.copy().time.round_min))
        self.assertEqual(2, self.e.status()["rounds"])
        self.assertEqual(before, (package / "env.yaml").read_text())

    def test_a_run_that_is_done_goes_on(self):
        self.e.model([value(2), submit()], [value(3), submit()], [value(4), submit()])
        self.e.start(self.e.package(self.e.project(), stop={"rounds": 1}))
        self.e.loop("resume", code=1)
        for rounds in (2, 3):
            self.e.loop("resume", "--rounds", rounds)
            s = self.e.status()
            self.assertEqual(("fertig", rounds, rounds, "rounds"), (s["state"], s["round"], s["rounds"], s["reason"]))
        self.assertEqual([(n, "keep") for n in (1, 2, 3)], self.e.decisions()[-3:])
        self.e.loop("apply")
        self.assertEqual([], self.e.containers())

    def test_after_a_plateau_too(self):
        self.e.model([submit()], [submit()], [value(3), submit()])
        self.e.start(self.e.package(self.e.project(), stop={"plateau": 2}))
        self.e.loop("resume", "--rounds", 3)
        self.assertEqual((3, "keep"), self.e.decisions()[-1])

    def test_what_cannot_be(self):
        self.e.model([value(2), submit()], [value(3), submit()])
        self.e.start(self.e.package(self.e.project(), stop={"rounds": 2, "score": 2}))
        for args, word in ((["--rounds", 1], "--rounds"), (["--rounds", 9], "score"), (["--minutes", 9], "score")):
            self.assertIn(word, self.e.loop("resume", *args, code=1))
        for args in (["--rounds", 0], ["--rounds", "x"], ["--minutes", "nan"], ["--minutes", -1]):
            self.e.loop("resume", *args, code=2)
        s = self.e.status()
        self.assertEqual(("fertig", 1, 2), (s["state"], s["round"], s["rounds"]))
        self.assertEqual(2, self.copy().stop.rounds)

    def test_a_refusal_changes_nothing(self):
        self.e.model([value(3), submit()])
        self.e.start(self.e.package(self.e.project(), stop={"score": 2}))
        env = Path(self.e.status()["folder"]) / "package/env.yaml"
        before = env.read_text()
        self.e.loop("resume", "--rounds", 50, code=1)
        self.assertEqual(before, env.read_text())

    def test_ended_by_hand_stays_ended(self):
        model = self.e.model([value(2), submit()], [lambda b: 401])
        self.e.start(self.e.package(self.e.project(), stop={"rounds": 3}), code=1)
        self.e.loop("stop")
        self.e.loop("resume", "--rounds", 9, code=1)
        self.assertEqual("abgebrochen", self.e.status()["state"])
        self.assertEqual(2, len(model.first))

    def test_a_paused_run_gets_other_limits(self):
        model = self.e.model([value(2), submit()], [lambda b: 401])
        self.e.start(self.e.package(self.e.project(), stop={"rounds": 9}), code=1)
        model.rounds[1:] = [[value(3), submit()]]
        self.e.loop("resume", "--rounds", 2, "--minutes", 3)
        self.assertEqual((2, "fertig"), (self.e.status()["round"], self.e.status()["state"]))
        env = yaml.safe_load((Path(self.e.status()["folder"]) / "package/env.yaml").read_text())
        self.assertEqual(3, env["time"]["round_min"])


if __name__ == "__main__":
    unittest.main()
