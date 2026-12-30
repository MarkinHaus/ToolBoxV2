"""One agent, round by round: eval, keep or discard, what the agent gets (specs S16-S27, S35)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
import base64
import time

from loop_env import KEY, LoopTest, call, sh, submit, value              # noqa: E402


class Rounds(LoopTest):
    def go(self, *rounds, project=None, **kw):
        kw.setdefault("stop", {"rounds": len(rounds)})
        self.model = self.e.model(*rounds)
        self.e.start(self.e.package(project or self.e.project(), **kw))
        return [r["decision"] for r in self.e.results()[1:]]

    def test_only_a_better_state_is_kept(self):
        got = self.go([value(2), submit("verdoppeln")], [value(2.05), submit("hauch")], [value("kaputt"), submit()],
                      [sh("cp src/value.txt src/vorher.txt"), value(3), submit("drei")], [submit("nichts getan")])
        self.assertEqual(["keep", "discard", "discard", "keep", "discard"], got)
        self.assertEqual("2", self.e.at_best("src/vorher.txt"))     # round 4 began with the best state
        rows = self.e.results()
        self.assertEqual(("base", 0, 1), (rows[0]["decision"], rows[0]["round"], rows[0]["score"]))
        self.assertEqual({"round", "agent", "commit", "score", "metrics", "decision", "idea", "notes", "tokens",
                          "seconds"}, set(rows[1]))
        self.assertEqual((2, {"value": 2}, "verdoppeln"), (rows[1]["score"], rows[1]["metrics"], rows[1]["idea"]))
        self.assertGreater(rows[1]["tokens"], 0)
        self.assertIn("keine Zahl", rows[3]["notes"])
        best = self.e.status()["best"]
        self.assertEqual((4, 3, rows[4]["commit"], "3"), (best["round"], best["score"], best["commit"], self.e.at_best()))
        self.assertEqual(5, len(self.e.runs()[1]))              # base + 4: without a change there is nothing to measure

    def test_smaller_can_be_better(self):
        self.assertEqual(["discard", "keep"], self.go([value(2), submit()], [value(0.5), submit()],
                                                      score={"direction": "min", "min_delta": 0.1}))

    def test_an_eval_that_dies_or_hangs_costs_only_the_round(self):
        got = self.go([value(7), submit()], [value(8), submit()], [value(2), submit()],
                      time={"round_min": 2, "eval_min": 0.1})
        self.assertEqual(["crash", "crash", "keep"], got)
        rows = self.e.results()
        self.assertIn("absturz im eval", rows[1]["notes"])
        self.assertIn("0.1", rows[2]["notes"])
        self.assertEqual([], self.e.containers())

    def test_the_eval_runs_locked_in(self):
        self.go([value(2), submit()])
        agents, evals = self.e.runs()
        for args in evals:
            text = " ".join(args).replace("=", " ")
            for part in ("--network none", "--cpus 1", "--memory 1g"):
                self.assertIn(part, text)
        self.assertIn("--memory 1g", " ".join(agents[0]).replace("=", " "))

    def test_what_the_agent_is_told(self):
        self.go([value(2), submit("IDEE-EINS")], [value(1), submit("IDEE-ZWEI")], [submit()],
                time={"round_min": 47, "eval_min": 1})
        self.assertIn("MARKE-AUFGABE", self.model.prompt(1))
        self.assertIn("47", self.model.prompt(1))
        third = self.model.prompt(3)
        for part in ("MARKE-AUFGABE", "IDEE-EINS", "keep", "IDEE-ZWEI", "discard"):
            self.assertIn(part, third)
        self.assertFalse([m for m in self.model.first[2]["messages"] if m["role"] in ("assistant", "tool")])

    def test_the_tools(self):
        self.go([value(2), submit()])
        tools = {t["function"]["name"] for t in self.model.first[0]["tools"]}
        wanted = {"sandbox_shell", "sandbox_edit", "sandbox_view", "sandbox_code", "sandbox_browser", "web_search",
                  "look", "submit"}
        self.assertEqual(set(), wanted - tools)
        listed = {t for t in tools if t.startswith(("vfs", "sandbox", "fs_", "web", "exec", "look"))}
        self.assertEqual(set(), listed - wanted)
        self.assertNotIn("spawn_sub_agent", tools)              # team: off

    def test_a_tool_that_is_not_offered_does_nothing(self):
        project = self.e.project()
        mark = self.e.root / "host.txt"
        self.go([call("vfs_shell", reason="x", command=f"write /x.sh 'touch {mark}'"),
                 call("vfs_shell", reason="x", command="exec /x.sh"),
                 call("sandbox_export", sb_path="src/value.txt", host_path=str(mark)), value(2), submit()],
                project=project)
        self.assertFalse(mark.exists())

    def test_look_shows_a_picture_of_the_sandbox_to_a_model(self):
        png = base64.b64encode(b"\x89PNG\r\n\x1a\n" + b"BILD" * 8).decode()
        self.go([sh(f"echo {png} | base64 -d > bild.png"), call("look", path="bild.png", question="Was ist da?"),
                 value(2), submit()])
        self.assertIn(png, str(self.e.llm.requests))
        self.assertNotIn("Error executing look", str(self.e.llm.requests))

    def test_no_key_in_the_container(self):
        self.go([value(2), sh("env > src/env.txt"), submit()])
        self.assertNotIn(KEY, self.e.at_best("src/env.txt"))

    def test_the_agent_stays_out_of_isaa(self):
        self.go([value(2), submit()])
        names = {p.name for p in self.e.u.home.rglob("Agents/*") if p.is_dir()}
        self.assertFalse([n for n in names if "loop" in n.lower() or "tempo" in n.lower()], names)

    def test_when_the_time_is_up_the_state_is_measured_not_lost(self):
        t = time.time()
        got = self.go([value(2), lambda b: None], time={"round_min": 0.1, "eval_min": 1})
        self.assertEqual(["keep"], got)
        self.assertLess(time.time() - t, 60)

    def test_the_agent_is_told_before_the_time_is_up(self):
        def wait(body):                                     # the first prompt may announce the hint
            hints = [str(b["messages"]).count("80 %") for b in (self.model.first[0], body)]
            return submit("RECHTZEITIG") if hints[1] > hints[0] else None
        self.assertEqual(["keep"], self.go([value(2), wait], time={"round_min": 0.25, "eval_min": 1}))
        self.assertEqual("RECHTZEITIG", self.e.results()[1]["idea"])

    def test_waiting_for_the_provider_does_not_use_up_the_round(self):
        begin = []

        def limited(body):
            begin.append(time.time())
            return 429 if time.time() - begin[0] < 9 else value(2)
        self.assertEqual(["keep"], self.go([limited, submit("danach")], time={"round_min": 0.1, "eval_min": 1}))
        self.assertEqual("danach", self.e.results()[1]["idea"])


class Stops(LoopTest):
    def reason(self, stop, rounds=6):
        self.e.model(*([value(2 + min(i, 1)), submit()] for i in range(rounds)))
        self.e.start(self.e.package(self.e.project(), stop=stop))
        s = self.e.status()
        self.assertEqual("fertig", s["state"])
        return s["reason"], s["round"]

    def test_rounds(self):
        self.assertEqual(("rounds", 1), self.reason({"rounds": 1}))

    def test_plateau(self):                                     # better in 1 and 2, then twice nothing
        self.assertEqual(("plateau", 4), self.reason({"plateau": 2}))

    def test_target_score(self):
        self.assertEqual(("score", 2), self.reason({"score": 3, "rounds": 6}))

    def test_tokens(self):
        self.assertEqual(("tokens", 1), self.reason({"tokens": 20, "rounds": 6}))

    def test_hours(self):
        self.assertEqual(("hours", 1), self.reason({"hours": 0.0001, "rounds": 6}))


if __name__ == "__main__":
    unittest.main()
