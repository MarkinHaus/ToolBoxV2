"""The web UI from outside, over HTTP (specs S38, S39, T32-T40)."""
import base64
import json
import os
import signal
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import LOOP, LoopTest, call, git, sh, submit, until, value  # noqa: E402
from test_generator import files, say, self_test                         # noqa: E402
from test_parallel import Team                                           # noqa: E402

PNG = ("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mNk+M9QDwADhgGAWjR9awAAAABJRU5ErkJggg==")


class WebCase(LoopTest):
    def setUp(self):
        super().setUp()
        self.serve()

    def serve(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        log = (self.e.root / "ui.log").open("ab")
        self.addCleanup(log.close)
        self.ui = subprocess.Popen([sys.executable, "-m", LOOP, "ui", "--port", str(self.port)], cwd=self.e.root,
                                   env=self.e.env(FASTMODEL="openai/loop", COMPLEXMODEL="openai/loop"), stdin=subprocess.DEVNULL,
                                   stdout=log, stderr=log, start_new_session=True)
        self.addCleanup(self.close)
        for _ in range(300):
            try:
                return self.http("/api/config")
            except (urllib.error.URLError, ConnectionError):
                if self.ui.poll() is not None:
                    break
                time.sleep(0.2)
        self.fail("the UI does not start: " + (self.e.root / "ui.log").read_text(errors="replace")[-3000:])

    def close(self):
        if self.ui.poll() is None:
            os.killpg(self.ui.pid, signal.SIGINT)       # like Ctrl+C in a terminal: the whole group
            try:
                self.ui.wait(60)
            except subprocess.TimeoutExpired:
                self.ui.kill()
                self.ui.wait()

    def http(self, path, data=None, raw=False, **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{'/isaaloop' if path.startswith('/api/') else ''}{path}",
                                     data=None if data is None else json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=60) as r:
            return (r.headers, r.read()) if raw else json.loads(r.read())

    def refused(self, code, path, data=None, **headers):
        """-> the answer to a request that must fail with this status"""
        with self.assertRaises(urllib.error.HTTPError) as c:
            self.http(path, data, **headers)
        self.assertEqual(code, c.exception.code)
        body = c.exception.read()
        return json.loads(body) if body.startswith(b"{") else {}

    def start(self, package, **more):
        """-> id of the run"""
        got = self.http("/api/runs", {"package": str(package), "model": "openai/loop", **more})["id"]

        def begun():
            d = self.http("/api/runs")
            failed = [s for s in d["starts"] if s["failed"]]
            self.assertEqual([], failed)
            return d["started"].get(got)
        return until(begun)

    def run_(self, id_):
        return self.http(f"/api/runs/{id_}")

    def reaches(self, id_, *states):
        return until(lambda: (r := self.run_(id_))["state"] in states and r, 90)


class Runs(WebCase):
    def test_from_start_to_the_branch(self):
        project = self.e.project()
        self.e.model([sh("echo MARKE-LOG"), value(3), submit("schneller")], [value(5), submit("noch mehr")],
                     [value(2), submit("zu wenig")])
        id_ = self.start(self.e.package(project, stop={"rounds": 3}))
        r = self.reaches(id_, "fertig")
        self.assertEqual([("base", 1), ("keep", 3), ("keep", 5), ("discard", 2)], [(x["decision"], x["score"]) for x in r["rows"]])
        self.assertEqual((5, 1, "git", "rounds"), (r["best"]["score"], r["base"]["score"], r["kind"], r["reason"]))
        self.assertIn("MARKE-AUFGABE", r["task"])

        def diff(number, to):
            commit = next(x["commit"] for x in r["rows"] if x["round"] == number)
            return self.http(f"/api/runs/{id_}/diff?commit={commit}&to={to}")["diff"]
        self.assertIn("-3\n+5", diff(2, "before"))
        self.assertIn("-1\n+5", diff(2, "start"))
        self.assertIn("-5\n+2", diff(3, "before"))
        self.assertEqual("", diff(0, "before"))
        log = self.http(f"/api/runs/{id_}/log?agent=1&number=1")
        self.assertIn("MARKE-LOG", json.dumps([e for e in log["events"] if "input" in e]))
        self.assertIn("MARKE-LOG", json.dumps([e for e in log["events"] if "output" in e]))
        self.assertIn("submit", [e["tool"] for e in log["events"]])
        self.assertEqual(("begin", "end"), (log["events"][0]["tool"], log["events"][-1]["tool"]))
        for tool in ("sandbox_shell", "submit"):                        # each call says when it began and when it ended
            begun, ended = ([e["id"] for e in log["events"] if e["tool"] == tool and k in e] for k in ("input", "output"))
            self.assertEqual((True, sorted(begun)), (bool(begun), sorted(ended)))
        rest = self.http(f"/api/runs/{id_}/log?agent=1&number=1&after={log['count'] - 1}")
        self.assertEqual(log["events"][-1:], rest["events"])
        said = self.http(f"/api/runs/{id_}/apply", {})["text"]
        self.assertIn("loop/tempo", said)
        self.assertEqual("5", git(project, "show", "loop/tempo:src/value.txt"))
        self.assertEqual(id_, self.e.status()["id"])                # the terminal sees the same run

    def test_a_round_without_a_change_shows_none(self):
        self.e.model([value(3), submit()], [submit("nichts")])
        id_ = self.start(self.e.package(self.e.project(), stop={"rounds": 2}))
        rows = self.reaches(id_, "fertig")["rows"]
        diff = [self.http(f"/api/runs/{id_}/diff?commit={r['commit']}&to=before&number={r['round']}&agent=1")["diff"] for r in rows[1:]]
        self.assertIn("-1\n+3", diff[0])
        self.assertEqual("", diff[1])

    def test_go_on_while_the_last_process_still_cleans_up(self):
        docker = self.e.root / "bin/docker"
        docker.write_text(docker.read_text().replace("import runpy, sys", "import runpy, sys, time\nif sys.argv[1] == 'rm': time.sleep(1.5)"))
        self.e.model([value(3), submit()], [value(4), submit()])
        id_ = self.start(self.e.package(self.e.project(), stop={"rounds": 2}))
        self.http(f"/api/runs/{id_}/pause", {})
        self.assertEqual(1, self.reaches(id_, "pausiert")["round"])
        self.http(f"/api/runs/{id_}/resume", {})
        self.assertEqual(2, self.reaches(id_, "fertig")["round"])

    def test_open_changes_need_a_decision(self):
        project = self.e.project()
        (project / "src/value.txt").write_text("4\n")
        package = self.e.package(project)
        for changes, score in ((True, 4), (False, 1)):
            self.e.model([submit("nichts")])
            got = self.refused(409, "/api/runs", {"package": str(package), "model": "openai/loop"})
            self.assertEqual(1, got["undecided"])
            r = self.reaches(self.start(package, changes=changes), "fertig")
            self.assertEqual(score, r["base"]["score"])

    def test_a_start_that_fails_says_why(self):
        package = self.e.package(self.e.project(), evaluation="raise SystemExit('KAPUTTES-EVAL')")
        id_ = self.http("/api/runs", {"package": str(package), "model": "openai/loop"})["id"]
        s = until(lambda: next((s for s in self.http("/api/runs")["starts"] if s["failed"]), None))
        self.assertEqual(id_, s["id"])
        self.assertTrue(s["text"])
        self.assertNotIn("Traceback (most recent call last)", s["text"])
        self.http(f"/api/starts/{id_}/forget", {})
        self.assertEqual([], self.http("/api/runs")["starts"])

    def test_the_run_goes_on_when_the_ui_ends(self):
        go = []
        self.e.model([value(3), lambda b: submit() if go else None])
        id_ = self.start(self.e.package(self.e.project()))
        self.close()
        self.assertEqual("läuft", self.e.status()["state"])
        go.append(1)
        until(lambda: self.e.status()["state"] == "fertig")
        self.serve()
        self.assertEqual(3, self.run_(id_)["best"]["score"])

    def test_pause_resume_stop(self):
        go = []
        model = self.e.model([value(2), lambda b: submit() if go else None], [value(3), lambda b: submit() if len(go) > 1 else None])
        id_ = self.start(self.e.package(self.e.project(), stop={"rounds": 3}))
        until(lambda: model.first)
        self.http(f"/api/runs/{id_}/pause", {})
        go.append(1)
        self.assertEqual(1, self.reaches(id_, "pausiert")["round"])
        self.http(f"/api/runs/{id_}/resume", {})
        until(lambda: len(model.first) == 2)
        self.assertEqual("läuft", self.run_(id_)["state"])
        self.http(f"/api/runs/{id_}/stop", {})
        self.assertEqual(2, self.reaches(id_, "abgebrochen")["best"]["score"])
        until(lambda: not self.e.containers())
        self.assertTrue(self.refused(400, f"/api/runs/{id_}/resume", {})["error"])

    def test_without_a_project_apply_needs_a_folder(self):
        package = self.e.package(None, source={"edit": ["."]}, evaluation=(
            "from loop_eval import NEW, result\nf = NEW / 'a.txt'\nresult(True, float(f.read_text()) if f.exists() else 0.0)"))
        self.e.model([sh("echo 4 > a.txt"), submit()])
        id_ = self.start(package)
        self.assertEqual("none", self.reaches(id_, "fertig")["kind"])
        self.assertTrue(self.refused(400, f"/api/runs/{id_}/apply", {})["error"])
        self.assertIn("ergebnis", self.refused(400, f"/api/runs/{id_}/apply", {"to": "ergebnis"})["error"])
        to = self.e.root / "ergebnis"
        self.http(f"/api/runs/{id_}/apply", {"to": str(to)})
        self.assertEqual("4\n", (to / "a.txt").read_text())

    def test_pictures_the_agent_looked_at(self):
        self.e.model([sh(f"echo {PNG} | base64 -d > bild.png"), call("look", path="bild.png", question="?"), submit()])
        id_ = self.start(self.e.package(self.e.project()))
        self.reaches(id_, "fertig")
        name = next(e["picture"] for e in self.http(f"/api/runs/{id_}/log?agent=1&number=1")["events"] if "picture" in e)
        headers, data = self.http(f"/api/runs/{id_}/picture/1/{name}", raw=True)
        self.assertEqual(("image/png", base64.b64decode(PNG)), (headers["Content-Type"], data))

    def test_several_agents(self):
        scripts = {1: [[value(5), submit()], [submit("nichts")]], 2: [[value(2), submit()], [value(3), submit()]],
                   3: [[submit("nichts")], [submit("nichts")]]}
        self.e.llm.models["loop"] = Team(scripts)
        id_ = self.start(self.e.package(self.e.project(), mode={"agents": 3, "share": "all"}, stop={"rounds": 2},
                                        limits={"cpus": 1, "memory": "100m"}))
        r = self.reaches(id_, "fertig")
        self.assertEqual((3, "all", [(2, 1, [2, 3])]), (r["count"], r["share"], [(e["round"], e["from"], e["to"]) for e in r["exchange"]]))
        self.assertEqual([[1, 5, 5], [1, 2, 3], [1, 1, 1]], r["course"])
        for agent, mark in ((1, "echo 5"), (2, "echo 2")):
            self.assertIn(mark, json.dumps(self.http(f"/api/runs/{id_}/log?agent={agent}&number=1")))


class Doors(WebCase):
    def test_only_this_computer_and_only_known_things(self):
        for h in ({"Origin": "https://boese.example"}, {"Host": "boese.example"}):
            self.refused(403 if "Origin" in h else 401, "/api/runs", {"package": "x"}, **h)
        self.refused(401, "/api/runs", Host="boese.example")
        self.e.model([submit()])
        id_ = self.start(self.e.package(self.e.project()))
        self.reaches(id_, "fertig")
        for path in ("/api/runs/nix", "/api/runs/..%2F..", f"/api/runs/{id_}/diff?commit=HEAD", f"/api/runs/{id_}/picture/1/..%2Frun.json",
                     f"/api/runs/{id_}/picture/1/round-1.jsonl", "/api/talks/nix"):
            self.refused(404, path)
        for path, data, code in ((f"/api/runs/{id_}/loeschen", {}, 404), ("/api/runs", {"package": ""}, 400),
                                 ("/api/runs", {"package": "/gibt/es/nicht"}, 400), ("/api/runs", [1], 400),
                                 ("/api/talks", {"package": "../raus"}, 400), ("/api/talks", {"package": ""}, 400)):
            self.assertTrue(self.refused(code, path, data)["error"], path)

    def test_the_page(self):
        page = self.http("/", raw=True)[1].decode()
        self.assertIn("<h2>Läufe</h2>", page)
        self.assertNotIn("{{", page)


class Talking(WebCase):
    def talk(self, steps, name="mein", **more):
        self.model = self.e.model(steps)
        self.id = self.http("/api/talks", {"package": name, "model": "openai/loop", **more})["id"]
        return self.waits("asks")

    def waits(self, state):
        return until(lambda: (t := self.http(f"/api/talks/{self.id}"))["state"] == state and t, 90)

    def answer(self, text, then):
        self.http(f"/api/talks/{self.id}", {"text": text})
        return self.waits(then)

    def said(self, t, who="program"):
        return "\n".join(e["text"] for e in t["events"] if e["who"] == who)

    def test_from_the_goal_to_a_run(self):
        project = self.e.project()
        self.talk([say("FRAGE-1"), *files(), self_test(), say("Fertig.")], source=str(project))
        t = self.answer("ZEILE-A\nZEILE-B", "asks")                    # several lines are one answer
        self.assertIn("FRAGE-1", self.said(t))
        self.assertIn("ZEILE-A\nZEILE-B", self.model.prompt(1))
        self.assertEqual("ZEILE-A\nZEILE-B", self.said(t, "user"))
        self.assertEqual(["begin", "end"], [s["tool"] for s in t["steps"] if s["tool"] in ("begin", "end")][-2:])
        t = self.answer("ja mach", "approve")
        self.assertIn("src/fixed", self.said(t))
        steps = self.http(f"/api/talks/{self.id}")["steps"]
        self.assertEqual(["agenttask.md", "eval.py", "env.yaml"], [s["about"] for s in steps if s["tool"] == "write" and "input" in s])
        self.assertEqual(1, len([s for s in steps if s["tool"] == "self_test" and s.get("output", "").startswith("Passed")]))
        self.assertEqual(steps[3:], self.http(f"/api/talks/{self.id}?steps=3")["steps"])
        self.assertNotIn("agenttask.md written", self.said(t))          # steps are no part of the talk
        package = Path(t["folder"])
        self.assertEqual([True], [p["draft"] for p in self.http("/api/config")["packages"]])
        self.assertTrue(self.answer("j", "over")["approved"])
        self.assertEqual([(str(package), False)], [(p["path"], p["draft"]) for p in self.http("/api/config")["packages"]])
        self.e.model([value(3), submit()])
        self.assertEqual(3, self.reaches(self.start(package), "fertig")["best"]["score"])

    def test_interrupted_and_continued(self):
        t = self.talk([say("FRAGE-1"), say("nie")], source=str(self.e.project()))
        self.answer("ZIEL-MARKE", "asks")
        self.refused(400, "/api/talks", {"package": "mein"})          # nobody else works on it meanwhile
        folder = self.http(f"/api/talks/{self.id}")["folder"]           # not in a terminal either
        self.assertRegex(self.e.loop("new", folder, "--model", "openai/loop", input="", code=1), r"Prozess \d+")
        self.http(f"/api/talks/{self.id}/stop", {})
        self.assertFalse(self.waits("over")["approved"])
        self.refused(400, f"/api/talks/{self.id}", {"text": "zu spät"})
        self.assertTrue(Path(t["folder"]).is_dir())
        self.talk([say("WEITER")], source=str(self.e.root / "projekt"))
        self.answer("weiter", "asks")
        self.assertIn("ZIEL-MARKE", self.model.prompt(1))

    def test_a_talk_ends_with_the_ui(self):
        self.talk([lambda b: time.sleep(1) or say("spät")], source=str(self.e.project()))
        self.http(f"/api/talks/{self.id}", {"text": "ziel"})
        until(lambda: self.model.bodies)
        self.close()
        self.assertEqual(0, self.ui.returncode)
        left = subprocess.run(["pgrep", "-f", f"IsaaLoop new {self.e.root}"], capture_output=True, text=True).stdout
        self.assertEqual(("", []), (left, self.e.containers()))

    def test_two_models(self):
        c = self.http("/api/config")
        self.assertEqual(("openai/loop", ""), (c["model"], c["complex"]))
        self.e.llm.models["zwei"] = self.e.model([value(3), submit()], [value(4), submit()])
        id_ = self.start(self.e.package(self.e.project()), complex="openai/zwei")
        self.assertEqual("openai/loop,openai/zwei", self.reaches(id_, "fertig")["model"])
        self.http(f"/api/runs/{id_}/resume", {"rounds": 2, "model": "openai/zwei"})
        r = until(lambda: (r := self.run_(id_))["round"] == 2 and r)
        self.assertEqual("openai/zwei", r["model"])

    def test_limits_have_to_be_numbers(self):
        package = str(self.e.package(self.e.project()))
        for d in ({"rounds": "0"}, {"rounds": "2.5"}, {"rounds": "--x"}, {"minutes": "nan"}, {"minutes": "-1"}):
            self.assertIn("positive", self.refused(400, "/api/runs", {"package": package, **d}).get("error"))
        self.assertEqual([], self.http("/api/runs")["starts"])


if __name__ == "__main__":
    unittest.main()
