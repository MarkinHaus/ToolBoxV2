"""The loop package: agenttask.md, eval.py, env.yaml (specs S8, S9, S12, S36)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import EVAL, LoopTest                                       # noqa: E402


class Package(LoopTest):
    """In the process, over the function that every command uses."""

    def setUp(self):
        super().setUp()
        from toolboxv2.mods.IsaaLoop import package
        self.p = package
        self.project = self.e.project()

    def refused(self, **changes):
        with self.assertRaises(self.p.PackageError) as c:
            self.p.load(self.e.package(self.project, **changes))
        return str(c.exception)

    def test_a_complete_package_loads_with_defaults(self):
        got = self.p.load(self.e.package(self.project))
        self.assertEqual(("tempo", ["src"], ["src/fixed"]), (got.name, got.source.edit, got.source.forbid))
        self.assertEqual((1, "off", True), (got.mode.agents, got.mode.team, got.network))
        self.assertEqual((2, 1), (got.time.round_min, got.time.eval_min))

    def test_an_unknown_field_is_named(self):
        self.assertIn("rundenzeit", self.refused(rundenzeit=5))
        self.assertIn("round_minutes", self.refused(time={"round_min": 5, "eval_min": 1, "round_minutes": 5}))

    def test_everything_missing_is_named_at_once(self):
        folder = self.e.package(self.project, image=None, score=None, time=None)
        (folder / "eval.py").unlink()
        with self.assertRaises(self.p.PackageError) as c:
            self.p.load(folder)
        for word in ("image", "score", "time", "eval.py"):
            self.assertIn(word, str(c.exception))

    def test_without_a_stop_nothing_starts(self):
        for stop in (None, {}):
            self.assertIn("stop", self.refused(stop=stop))

    def test_paths_stay_inside_of_the_source(self):
        for edit in (["../anderes"], ["/etc"], ["src", "gibtsnicht"], []):
            self.assertIn("edit", self.refused(source={"path": str(self.project), "edit": edit}))

    def test_a_folder_inside_of_a_repository_names_the_right_way(self):
        text = self.refused(source={"path": str(self.project / "src"), "edit": ["fixed"]})
        self.assertIn(str(self.project), text)
        self.assertIn("src/fixed", text)

    def test_senseless_values_are_refused(self):
        for field, value in (("time", {"round_min": 0, "eval_min": 1}), ("score", {"direction": "hoch"}),
                             ("stop", {"rounds": 0}), ("mode", {"agents": 0}), ("name", "../weg"),
                             ("limits", {"cpus": -1})):
            self.assertIn(field, self.refused(**{field: value}), field)


class Check(LoopTest):
    """`check` names everything that is missing at once, without starting anything."""

    def test_a_good_package(self):
        out = self.e.loop("check", self.e.package(self.e.project()), "--model", "openai/loop")
        self.assertIn("tempo", out)
        self.assertEqual([], self.e.llm.requests)

    def test_all_that_is_missing_at_once(self):
        (self.e.u.block / "agent_sandbox.py").write_text("raise ImportError('gesperrt')")
        (self.e.root / "bin/docker").write_text("#!/bin/sh\necho 'Cannot connect to the Docker daemon' >&2\nexit 1\n")
        out = self.e.loop("check", self.e.package(self.e.project()), "--model", "gibtsnicht/modell", code=1)
        for word in ("docker", "agent-sandbox", "gibtsnicht/modell"):
            self.assertIn(word, out.lower())

    def test_a_setup_step_that_fails_is_shown(self):
        out = self.e.loop("check", self.e.package(self.e.project(), setup=["false"]), "--model", "openai/loop", code=1)
        self.assertIn("false", out)
        self.assertIn("exit code: 1", out)

    def test_a_broken_package_is_no_traceback(self):
        self.assertIn("bloedsinn", self.e.loop("check", self.e.package(self.e.project(), bloedsinn=1), code=1))

    def test_a_base_that_does_not_pass_stops_before_the_agent(self):
        model = self.e.model([])
        out = self.e.start(self.e.package(self.e.project(start="kaputt"), EVAL), code=1)
        self.assertIn("keine Zahl", out)
        self.assertEqual([], model.bodies)


if __name__ == "__main__":
    unittest.main()
