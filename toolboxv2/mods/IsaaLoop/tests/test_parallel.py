"""Several agents in step, the best state goes to some of the others (specs S28-S32, T22-T31)."""
import json
import re
import signal
import sys
import threading
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import EVAL, LoopTest, Model, sh, submit, until, value      # noqa: E402

PEER = ".peers/best"
ALONE = '''
import os, time
from pathlib import Path
lock = Path(%r)
os.close(os.open(lock, os.O_CREAT | os.O_EXCL))         # fails while another eval is running
time.sleep(0.5)
lock.unlink()
'''
LUCKY = '''
from pathlib import Path
from loop_eval import NEW, result
value, seen = float((NEW / "src/value.txt").read_text()), Path(%r)
if value == 9:                                          # only the first measurement is this good
    value = 4 if seen.exists() else 9
    seen.touch()
result(True, value)
'''


def nothing():
    return [submit("nichts")]


class Team:
    """One played model per agent. The prompt says who is asking: "agent 2 of 4"."""

    def __init__(self, scripts):
        self.agents = {n: Model(*rounds) for n, rounds in scripts.items()}

    def __call__(self, prompt, body):
        text = "\n".join(str(m.get("content")) for m in body["messages"])
        return self.agents[int(re.search(r"agent (\d+) of \d+", text, re.I)[1])](prompt, body)

    def prompt(self, agent, number):
        return self.agents[agent].prompt(number)


class Parallel(LoopTest):
    def package(self, agents, rounds, share="half", evaluation=EVAL, **changes):
        return self.e.package(self.e.root / "projekt" if (self.e.root / "projekt").exists() else self.e.project(),
                              evaluation, **{"mode": {"agents": agents, "share": share}, "stop": {"rounds": rounds},
                                             "limits": {"cpus": 1, "memory": "100m"}} | changes)

    def play(self, scripts):
        self.team = self.e.llm.models["loop"] = Team(scripts)

    def go(self, scripts, rounds=None, **more):
        """scripts: {agent: [steps of round 1, steps of round 2, ...]}"""
        self.play(scripts)
        self.e.start(self.package(len(scripts), rounds or len(scripts[1]), **more))

    def table(self):
        """{(round, agent): decision}"""
        return {(r["round"], r["agent"]): r["decision"] for r in self.e.results()}

    def exchanges(self):
        file = Path(self.e.status()["folder"]) / "exchange.jsonl"
        return [json.loads(x) for x in file.read_text().splitlines()] if file.exists() else []

    def file(self, number, agent, name="src/value.txt"):
        """as it is in the state that this agent handed in"""
        commit = next(r["commit"] for r in self.e.results() if (r["round"], r["agent"]) == (number, agent))
        return self.e.repo("show", f"{commit}:{name}")

    # -- every one for itself ----------------------------------------------------------
    def test_each_goes_on_with_its_own_state(self):
        before = sh("cp src/value.txt src/vorher.txt")
        self.go({1: [[value(5), submit()], [before, value(6), submit()]],
                 2: [[value(3), submit()], [before, value(4), submit()]],
                 3: [[value(0.5), submit()], [before, value(2), submit()]]}, share="none")
        self.assertEqual({(0, 0): "base", (1, 1): "keep", (1, 2): "keep", (1, 3): "discard",
                          (2, 1): "keep", (2, 2): "keep", (2, 3): "keep"}, self.table())
        self.assertEqual(["5", "3", "1"], [self.file(2, a, "src/vorher.txt") for a in (1, 2, 3)])
        s = self.e.status()
        self.assertEqual((2, 1, 6), (s["best"]["round"], s["best"]["agent"], s["best"]["score"]))
        self.assertEqual([(1, 6), (2, 4), (3, 2)], [(a["agent"], a["score"]) for a in s["agents"]])
        self.assertEqual([], self.exchanges())
        self.assertEqual(sum(r["tokens"] for r in self.e.results()), s["tokens"])

    def test_they_work_at_the_same_time_in_separate_containers(self):
        meet = threading.Barrier(3)

        def together(body):
            meet.wait(60)                                   # BrokenBarrierError when one works after the other
            return submit()
        self.go({a: [[value(1 + a), together]] for a in (1, 2, 3)})
        self.assertEqual({"keep"}, {d for (r, _), d in self.table().items() if r})
        agents, evals = self.e.runs()
        self.assertEqual((3, 4), (len(agents), len(evals)))
        for option in ("--name", "-v"):                     # its own container and its own /global
            self.assertEqual(3, len({a[a.index(option) + 1] for a in agents}))
        self.assertEqual([], self.e.containers())

    def test_only_one_eval_at_a_time(self):
        lock = str(self.e.root / "eval.lock")
        self.go({a: [[value(1 + a), submit()]] for a in (1, 2, 3)}, evaluation=ALONE % lock + EVAL)
        self.assertEqual({"keep"}, {d for (r, _), d in self.table().items() if r})

    # -- exchange ------------------------------------------------------------------------
    def test_half_of_the_others_get_the_best_state(self):
        look = sh(f"cp src/value.txt src/mein.txt; cp {PEER}/src/value.txt src/fremd.txt")
        self.go({1: [[value(91.5), submit("IDEE-BESTE")], nothing()], 2: [[value(3), submit()], nothing()],
                 3: [nothing(), [look, value(2), submit()]], 4: [[value(2), submit()], nothing()]})
        got = self.exchanges()
        self.assertEqual(1, len(got))
        self.assertEqual((2, 1, 91.5), (got[0]["round"], got[0]["from"], got[0]["score"]))
        self.assertEqual(2, len(got[0]["to"]))
        self.assertIn(3, got[0]["to"])                      # the only one without an improvement comes first
        for agent in (2, 3, 4):
            prompt = self.team.prompt(agent, 2)
            for secret in (PEER, "91.5", "IDEE-BESTE", got[0]["commit"][:7]):
                if agent not in got[0]["to"]:
                    self.assertNotIn(secret, prompt)
            if agent in got[0]["to"]:
                self.assertIn(PEER, prompt)
                self.assertIn("91.5", prompt)
        self.assertEqual(("1", "91.5"), (self.file(2, 3, "src/mein.txt"), self.file(2, 3, "src/fremd.txt")))
        self.assertEqual("keep", self.table()[2, 3])        # better than its own state is enough

    def test_taking_it_over_is_no_improvement(self):
        take = [sh(f"cp -r {PEER}/src/. src/"), submit("übernommen")]
        self.go({1: [[value(9), submit()], nothing(), nothing(), nothing()],
                 2: [nothing(), take, nothing(), nothing()], 3: [nothing(), take, nothing(), nothing()]},
                share="all", stop={"rounds": 9, "plateau": 2}, source={"path": str(self.e.root / "projekt"), "edit": ["."]})
        self.assertEqual(("adopted", "adopted"), (self.table()[2, 2], self.table()[2, 3]))
        self.assertEqual([9, 9, 9], [a["score"] for a in self.e.status()["agents"]])
        self.assertEqual(("plateau", 3), (self.e.status()["reason"], self.e.status()["round"]))
        self.assertEqual([2], [x["round"] for x in self.exchanges()])       # who has it does not get it again
        self.assertEqual(3, len(self.e.runs()[1]))          # base, round 1, again before it goes out; no more
        self.assertNotIn(".peers", self.e.repo("ls-tree", "-r", "--name-only", self.e.results()[-1]["commit"]))

    def test_a_lucky_score_does_not_go_out(self):
        self.go({1: [[value(9), submit()], nothing()], 2: [[value(6), submit()], nothing()], 3: [nothing(), nothing()]},
                share="all", evaluation=LUCKY % str(self.e.root / "seen"))
        self.assertEqual([(2, 2, 6, [1, 3])], [(x["round"], x["from"], x["score"], sorted(x["to"])) for x in self.exchanges()])
        s = self.e.status()
        self.assertEqual((2, 6, 4), (s["best"]["agent"], s["best"]["score"], s["agents"][0]["score"]))

    def test_all(self):
        self.go({1: [[value(9), submit()], nothing()], **{a: [nothing(), nothing()] for a in (2, 3, 4)}}, share="all")
        self.assertEqual([2, 3, 4], sorted(self.exchanges()[0]["to"]))

    def test_two_agents_exchange_every_second_round(self):
        self.go({1: [[value(10 * r), submit()] for r in (1, 2, 3, 4)], 2: [nothing() for _ in range(4)]})
        self.assertEqual([(3, [2], 20)], [(x["round"], x["to"], x["score"]) for x in self.exchanges()])

    def test_the_seed_decides_a_tie(self):
        def once(seed):
            self.go({1: [[value(10 * r), submit()] for r in (1, 2, 3, 4)],
                     **{a: [nothing() for _ in range(4)] for a in (2, 3, 4, 5)}}, seed=seed)
            return [sorted(x["to"]) for x in self.exchanges()]
        first = once(1)
        self.assertEqual([2, 2, 2], [len(x) for x in first])
        self.assertEqual(first, once(1))
        self.assertNotEqual(first, once(2))

    # -- end, pause, crash -----------------------------------------------------------------
    def test_plateau_counts_the_best_of_all(self):
        self.go({1: [[value(9), submit()], *[nothing()] * 4], 2: [[value(2 + r), submit()] for r in range(5)]},
                share="none", stop={"rounds": 5, "plateau": 2})
        self.assertEqual(("plateau", 3), (self.e.status()["reason"], self.e.status()["round"]))
        self.assertEqual("keep", self.table()[3, 2])

    def begin(self, scripts, rounds):
        """-> process, when agent 2 is in round 2 and does not come to an end"""
        self.play(scripts)
        p, two = self.e.spawn_start(self.package(len(scripts), rounds, share="none")), self.team.agents[2]
        until(lambda: two.at == 1 and len(two.rounds[1]) == 1 and self.e.status()["round"] == 1)
        return p

    def test_ctrl_c_ends_all_of_them(self):
        hangs = [lambda body: None]
        p = self.begin({a: [[value(1 + a), submit()], hangs] for a in (1, 2, 3)}, 2)
        p.send_signal(signal.SIGINT)
        self.assertEqual(130, p.wait(40))
        self.assertEqual(("pausiert", 1, []), (self.e.status()["state"], self.e.status()["round"], self.e.containers()))

    def test_after_a_crash_each_goes_on_with_its_own_state(self):
        again = [sh("cp src/value.txt src/vorher.txt"), value(9), submit()]
        p = self.begin({1: [[value(5), submit()], [value(6), submit()], list(again)],
                        2: [[value(3), submit()], [lambda body: None], list(again)]}, 2)
        p.kill()
        p.wait()
        self.team.agents[1].rounds[1:] = [list(again)] * (2 - self.team.agents[1].at) + [list(again)]
        self.team.agents[2].rounds[1] = []
        self.e.loop("resume")
        self.assertEqual({(0, 0), (1, 1), (1, 2), (2, 1), (2, 2)}, set(self.table()))
        self.assertEqual(len(self.table()), len(self.e.results()))          # no line twice
        self.assertEqual(["5", "3"], [self.file(2, a, "src/vorher.txt") for a in (1, 2)])
        self.assertEqual([], self.e.containers())

    def test_a_dead_model_of_one_pauses_all(self):
        self.play({1: [[value(5), submit()], [value(6), submit()]], 2: [[value(3), submit()], [lambda body: 401]]})
        self.e.start(self.package(2, 2, share="none"), code=1)
        s = self.e.status()
        self.assertEqual(("pausiert", 1, []), (s["state"], s["round"], self.e.containers()))
        self.assertIn("openai/loop", s["reason"])
        self.assertEqual({0, 1}, {r["round"] for r in self.e.results()})


if __name__ == "__main__":
    unittest.main()
