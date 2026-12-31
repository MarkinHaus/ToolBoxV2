"""An agent with helpers in the same folder or in copies (specs S33, T41-T48)."""
import json
import re
import sys
import threading
import time
import types
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import LoopTest, Model, call, sh, submit, value            # noqa: E402

TASK = "Your task: "


def answer(text):
    return call("final_answer", answer=text, success=True)


def told(body, role="tool"):
    return "\n".join(str(m.get("content")) for m in body["messages"] if m["role"] == role)


class Crew:
    """One played model for the agent(s) and one per helper; a helper is known by the task in its first message."""

    def __init__(self, main, helpers):
        self.main = {n: Model(*rounds) for n, rounds in main.items()}
        self.helpers = {task: Model(steps) for task, steps in helpers.items()}

    def __call__(self, prompt, body):
        first = next(str(m["content"]) for m in body["messages"] if m["role"] == "user")
        for task, model in self.helpers.items():
            if TASK + task in first:
                return model(prompt, body)
        number = re.search(r"agent (\d+) of \d+", first, re.I)
        return self.main[int(number[1]) if number else 1](prompt, body)


class TeamTest(LoopTest):
    def play(self, team, main, helpers, agents=1, **more):
        self.crew = self.e.llm.models["loop"] = Crew(main if isinstance(main, dict) else {1: [main]}, helpers)
        self.e.start(self.e.package(self.e.project(), **{"mode": {"agents": agents, "share": "none", "team": team},
                                                         "limits": {"cpus": 1, "memory": "100m"}} | more))

    def last(self, name):
        return (self.crew.helpers[name] if name in self.crew.helpers else self.crew.main[1]).bodies[-1]

    def both(self, a, b, **kw):
        """Two helpers that are only answered when both are there."""
        meet = threading.Barrier(2)

        def together(step):
            return lambda body: meet.wait(60) is not None and step
        return {"AAA": [together(a[0]), *a[1:]], "BBB": [together(b[0]), *b[1:]]}

    def test_shared_all_work_in_one_folder_at_the_same_time(self):
        self.play("shared", [call("team", tasks=["AAA", "BBB"]), sh("cat src/value.txt src/b.txt"), submit("TEAM-IDEE")],
                  self.both([sh("echo AUS-A; sleep 1; echo 5 > src/value.txt"), answer("ANTWORT-A")],
                            [sh("echo AUS-B; sleep 1; echo bbb > src/b.txt"), answer("ANTWORT-B")]))
        self.assertEqual([(0, "base"), (1, "keep")], self.e.decisions())
        self.assertEqual(("5", "bbb"), (self.e.at_best(), self.e.at_best("src/b.txt")))
        for text in ("ANTWORT-A", "ANTWORT-B", "bbb"):
            self.assertIn(text, told(self.last("main")))
        for mine, other in (("A", "B"), ("B", "A")):            # both used the shell "A", and do not see each other
            out = told(self.last(mine * 3))
            self.assertIn(f"AUS-{mine}", out)
            self.assertNotIn(f"AUS-{other}", out)
        self.assertEqual((1, []), (len(self.e.runs()[0]), self.e.containers()))

    def test_isolated_only_what_the_agent_takes_counts(self):
        def take(body):
            folders = re.findall(r"/work/[\w-]+", told(body))
            self.folders = list(dict.fromkeys(folders))
            return sh(f"cp {self.folders[0]}/src/value.txt src/value.txt")
        look = sh("cat src/value.txt src/neu.txt")
        self.play("isolated", [sh("echo mein > src/neu.txt"), call("team", tasks=["AAA", "BBB"]), look, take, submit()],
                  self.both([look, value(5), answer("a")], [look, value(3), sh("touch src/b.txt"), answer("b")]))
        self.assertEqual(2, len(self.folders))
        self.assertEqual("5", self.e.at_best())
        self.assertEqual("mein", self.e.at_best("src/neu.txt"))
        self.assertNotIn("b.txt", self.e.repo("ls-tree", "-r", "--name-only", self.e.status()["best"]["commit"]))
        for helper in ("AAA", "BBB"):                            # each began with the state as it was
            self.assertIn("mein", told(self.crew.helpers[helper].bodies[1]))
        self.assertRegex(told(self.crew.main[1].bodies[3]), r"1\\nmein")          # its own folder is as before

    def test_what_nobody_takes_is_lost(self):
        self.play("isolated", [call("team", tasks=["AAA"]), submit()], {"AAA": [value(5), answer("a")]})
        self.assertEqual([(0, "base"), (1, "discard")], self.e.decisions())

    def test_what_a_helper_can_and_knows(self):
        def tools(body):
            return {t["function"]["name"] for t in body["tools"]}
        self.play("shared", [call("team", tasks=["AAA"]), submit()], {"AAA": [answer("a")]})
        main, helper = self.crew.main[1].bodies[0], self.crew.helpers["AAA"].bodies[0]
        self.assertLessEqual({"team", "submit", "look", "web_search", "sandbox_shell"}, tools(main))
        self.assertEqual({"team", "submit"}, tools(main) - tools(helper))
        for body in (main, helper):                     # nothing to load, and no word about what is not there
            self.assertFalse({"load_tools", "list_tools", "list_skills", "task_guid"} & tools(body))
            self.assertIn("- sandbox_shell(reason: str", told(body, "system"))
            for text in ("load_tools", "vfs_", "No dynamic tools"):
                self.assertNotIn(text, told(body, "system"))
        first = told(helper, "user")
        for text in ("MARKE-AUFGABE", "src/fixed", "src"):
            self.assertIn(text, first)
        self.assertNotIn("submit", first)

    def test_a_helper_that_fails_and_too_many_tasks(self):
        self.play("shared", [call("team", tasks=[f"T{i}" for i in range(5)]), call("team", tasks=["AAA", "BBB"]),
                             value(2), submit()], {"AAA": [400] * 9, "BBB": [answer("ANTWORT-B")]})
        said = told(self.last("main"))
        self.assertIn("Error", said)
        self.assertIn("400", said)
        self.assertIn("ANTWORT-B", said)
        self.assertEqual((1, "keep"), self.e.decisions()[-1])

    def test_two_calls_in_one_answer_share_the_limit(self):
        import bench_betrieb                            # the played provider
        names, now, most, lock, dumps = [f"T{i}T" for i in range(6)], [0], [0], threading.Lock(), json.dumps

        def slow(body):
            with lock:
                now[0] += 1
                most[0] = max(most[0], now[0])
            time.sleep(2)
            with lock:
                now[0] -= 1
            return answer("ok")

        def two(o, *a, **kw):
            """team(tasks=[[first call], [second call]]) goes out as two calls"""
            m = ((o.get("choices") or [{}])[0] if isinstance(o, dict) else {})
            m = m.get("message") or m.get("delta") or {}
            for c in m.get("tool_calls") or []:
                tasks = json.loads(c["function"]["arguments"]).get("tasks") if c["function"]["name"] == "team" else None
                if tasks:
                    m["tool_calls"] = [{**c, "index": i, "id": f"c{i}", "function": {"name": "team", "arguments": dumps({"tasks": t})}}
                                       for i, t in enumerate(tasks)]
            return dumps(o, *a, **kw)
        with mock.patch.object(bench_betrieb, "json", types.SimpleNamespace(dumps=two, loads=json.loads)):
            self.play("shared", [call("team", tasks=[names[:3], names[3:]]), value(3), submit()], {n: [slow] for n in names})
        self.assertEqual(4, most[0])

    def test_the_end_of_the_round_ends_the_helpers(self):
        self.play("shared", [call("team", tasks=["AAA"])],
                  {"AAA": [value(4), sh("sleep 5; echo 9 > src/value.txt")]}, time={"round_min": 0.06, "eval_min": 1})
        self.assertEqual(("4", []), (self.e.at_best(), self.e.containers()))

    def test_tokens_and_log_belong_to_the_whole_team(self):
        self.play("shared", [call("team", tasks=["AAA"]), submit()], {"AAA": [value(4), answer("a")]})
        with_team = self.e.results()[-1]["tokens"]
        log = [json.loads(x) for x in (Path(self.e.status()["folder"]) / "agent-1/log/round-1.jsonl").read_text().splitlines()]
        self.assertIn(("1", "sandbox_shell"), {(e.get("who"), e["tool"]) for e in log})
        self.assertIn((None, "team"), {(e.get("who"), e["tool"]) for e in log})
        self.crew.main[1].rounds.append([submit()])
        self.e.start(self.e.package(self.e.root / "projekt"))
        self.assertGreater(with_team, self.e.results()[-1]["tokens"])

    def test_several_agents_each_with_a_team(self):
        for team in ("shared", "isolated"):
            with self.subTest(team):
                def main(a, v):
                    def take(body):
                        folder = re.findall(r"/work/[\w-]+", told(body))
                        return sh(f"cp {folder[0]}/src/value.txt src/value.txt" if team == "isolated" else "true")
                    return [[call("team", tasks=[f"HELFER-{a}"]), take, submit()]]
                self.crew = self.e.llm.models["loop"] = Crew({a: main(a, a + 1) for a in (1, 2)},
                                                             {f"HELFER-{a}": [value(a + 1), answer("ok")] for a in (1, 2)})
                project = self.e.root / "projekt"
                self.e.start(self.e.package(project if project.exists() else self.e.project(), limits={"cpus": 1, "memory": "100m"},
                                            mode={"agents": 2, "share": "none", "team": team}))
                self.assertEqual({(1, 2.0, "keep"), (2, 3.0, "keep")},
                                 {(r["agent"], r["score"], r["decision"]) for r in self.e.results() if r["round"]})


if __name__ == "__main__":
    unittest.main()
