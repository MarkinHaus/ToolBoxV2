"""Who gets the best state, without containers: luck that does not hold, falling scores, runs from before."""
import asyncio
import json
import sys
import tarfile
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import LoopTest, git, submit, value                        # noqa: E402

from toolboxv2.mods.IsaaLoop import loop
from toolboxv2.mods.IsaaLoop.evalrun import Verdict
from toolboxv2.mods.IsaaLoop.package import Mode, Package
from toolboxv2.mods.IsaaLoop.source import Workspace

BASE = {"round": 0, "agent": 0, "score": 10, "commit": "base"}


class Exchange(unittest.TestCase):
    def package(self, agents=3, share="all", direction="max"):
        return Package(name="x", source={"edit": ["."]}, image="i", time={"round_min": 1, "eval_min": 1}, stop={"rounds": 9},
                       mode=Mode(agents=agents, share=share), score={"direction": direction, "min_delta": 1})

    def state(self, package, *scores):
        """agent n went from the base to `scores[n]` in round 1; None = nothing found"""
        state = {"base": BASE, "best": BASE, **loop._alone(BASE, len(scores))}
        for a, score in zip(state["agents"], scores):
            if score is not None:
                before = {k: a[k] for k in ("round", "score", "commit", "idea", "idle")}
                a.update(round=1, score=score, commit=f"c{a['agent']}", before=before)
        state["best"] = loop._best(package, BASE, state["agents"])
        return state

    def go(self, package, state, again, number=2):
        """again: {commit: score of the second measurement, None = does not pass}"""
        measured = []

        def measure(commit):
            measured.append(commit)
            return Verdict(again[commit] is not None, again[commit])
        to = asyncio.run(asyncio.wait_for(loop._exchange(package, SimpleNamespace(same=str), SimpleNamespace(measure=measure, failed=0),
                                                         state, number), 10))
        return to, measured

    def test_luck_that_does_not_hold_goes_back_to_the_state_before(self):
        for second in (10.5, None):
            p = self.package()
            s = self.state(p, 50, 20, None)
            self.assertEqual(([1, 3], ["c1", "c2"]), self.go(p, s, {"c1": second, "c2": 20}))
            self.assertEqual((0, 10, "base"), tuple(s["agents"][0][k] for k in ("round", "score", "commit")))
            self.assertEqual((2, 20), (s["best"]["agent"], s["best"]["score"]))

    def test_what_was_measured_once_is_measured_before_it_goes_out(self):
        p = self.package()
        s = self.state(p, 50, None, None)
        before = {"round": 1, "score": 30, "commit": "b1", "idea": "", "idle": 0, "sure": False}
        s["agents"][0].update(round=2, before=before)
        self.assertEqual(([2, 3], ["c1", "b1"]), self.go(p, s, {"c1": 12, "b1": 25}, 3))
        self.assertEqual((25, "b1", True), tuple(s["agents"][0][k] for k in ("score", "commit", "sure")))

    def test_nobody_stays_below_the_start(self):
        p = self.package()
        s = self.state(p, 50, None, None)
        before = {"round": 1, "score": 30, "commit": "b1", "idea": "", "idle": 0, "sure": False}
        s["agents"][0].update(round=2, before=before)
        self.go(p, s, {"c1": 12, "b1": 6}, 3)
        self.assertEqual((10, "base"), tuple(s["agents"][0][k] for k in ("score", "commit")))

    def test_nobody_has_anything_left(self):
        p = self.package()
        s = self.state(p, 50, None, None)
        self.assertEqual(([], ["c1"]), self.go(p, s, {"c1": 9}))
        self.assertEqual(BASE, s["best"])

    def test_lower_is_better(self):
        p = self.package(direction="min")
        s = self.state(p, 2, 6, None)
        self.assertEqual(([1, 3], ["c1", "c2"]), self.go(p, s, {"c1": 7, "c2": 5}))
        self.assertEqual([7, 6, 10], [a["score"] for a in s["agents"]])     # the worse value counts

    def test_only_once(self):
        p = self.package(share="half")
        s = self.state(p, 50, None, None)
        self.assertEqual(1, len(self.go(p, s, {"c1": 50})[0]))
        self.assertEqual(([], []), self.go(p, s, {}, 3))

    def test_a_run_from_before_goes_on(self):
        with tempfile.TemporaryDirectory() as d, mock.patch.object(loop, "root", lambda: Path(d)):
            (Path(d) / "alt").mkdir()
            best = {"round": 3, "agent": 1, "score": 5, "commit": "c"}
            for name, data in (("run", {"id": "alt"}), ("state", {"round": 4, "best": best, "base": BASE})):
                (Path(d) / "alt" / f"{name}.json").write_text(json.dumps(data))
            (agent,) = loop.Run("alt").state["agents"]
            self.assertEqual(best, {k: agent[k] for k in best})

    def test_when_one_fails_the_others_have_ended(self):
        ended = []

        async def fails():
            await asyncio.sleep(0.05)
            raise ValueError("x")

        async def works():
            try:
                await asyncio.sleep(30)
            finally:
                await asyncio.sleep(0.05)
                ended.append(1)

        async def both():
            with self.assertRaises(ValueError):
                await loop._all([works(), fails(), works()])
            return len(ended)
        self.assertEqual(2, asyncio.run(asyncio.wait_for(both(), 10)))


class Files(LoopTest):
    def test_a_project_keeps_its_own_peers_folder(self):
        project = self.e.project()
        (project / ".peers").mkdir()
        (project / ".peers/eigen.txt").write_text("vom projekt")
        git(project, "add", "-A")
        git(project, "commit", "-qm", "peers")
        package = self.package(project)
        space = Workspace(self.e.root / "lauf", package)
        base = space.create()["base"]
        with tarfile.open(space.pack(base, self.e.root / "hin.tar", base)) as tar:
            names = tar.getnames()
            tar.extractall(self.e.root / "box", filter="data")
        self.assertIn(".peers/best/src/value.txt", names)
        self.assertNotIn("./.peers/eigen.txt", names)
        (self.e.root / "box/src/value.txt").write_text("5")
        with tarfile.open(self.e.root / "her.tar", "w") as tar:
            tar.add(self.e.root / "box", arcname=".")
        new = space.take(self.e.root / "her.tar", base, base, "x")
        self.assertEqual(["src/value.txt"], space.changed(base, new))

    def package(self, project):
        from toolboxv2.mods.IsaaLoop.package import load
        return load(self.e.package(project, source={"path": str(project), "edit": ["."]}))

    def test_lines_of_a_round_that_was_cut_off_do_not_stay(self):
        model = self.e.model([value(2), submit()], [lambda body: 401])
        self.e.start(self.e.package(self.e.project(), stop={"rounds": 2}), code=1)
        folder = Path(self.e.status()["folder"])
        for name in ("results.jsonl", "exchange.jsonl"):
            with (folder / name).open("a") as f:
                f.write(json.dumps({"round": 2, "decision": "keep"}) + "\n")
        model.rounds[1:] = [[], [value(3), submit()]]
        self.e.loop("resume")
        lines = (folder / "results.jsonl").read_text().splitlines()
        self.assertEqual([0, 1, 2], [json.loads(x)["round"] for x in lines])
        self.assertEqual("", (folder / "exchange.jsonl").read_text())


if __name__ == "__main__":
    unittest.main()
