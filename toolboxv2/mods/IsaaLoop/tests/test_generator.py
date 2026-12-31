"""`new`: a dialog that ends in a tested and approved package (specs S10-S15, T12-T21).

The program asks for the goal, then user and generator take turns; `say` ends a turn of the generator. Once the
package has passed its self test, the program shows it and asks: j = approve, anything else goes to the generator."""
import os
import sys
import unittest
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import EVAL, LoopTest, call, git, submit, value             # noqa: E402

NOISY = EVAL.replace("result(value <= limit, value,",
                     "import random\nresult(value <= limit, value + random.random() / 5,")
SLOW = EVAL.replace("limit = ", "import time\ntime.sleep(1.5)\nlimit = ", 1)
BLIND = EVAL.replace("result(value <= limit, value,", "result(value <= limit, 1.0,")
TOLERANT = EVAL.replace("result(False, 0,", "result(True, 0,")
FROM_NOTHING = '''
from loop_eval import NEW, result
f = NEW / "value.txt"
result(not f.exists() or f.read_text().strip().isdigit(), float(f.read_text()) if f.exists() else 0.0)
'''


def say(text):
    return call("final_answer", answer=text, success=True)


def write(path, content):
    return call("write", path=path, content=content)


def env(**changes):
    config = {"name": "tempo", "source": {"edit": ["src"], "forbid": ["src/fixed"]}, "image": "python:3.13-slim",
              "time": {"round_min": 2, "eval_min": 1}, "score": {"direction": "max", "min_delta": 0.1},
              "stop": {"rounds": 1}} | changes
    return write("env.yaml", yaml.safe_dump({k: v for k, v in config.items() if v is not None}))


def files(evaluation=EVAL, **changes):
    return [write("agenttask.md", "Mach value.txt groesser."), write("eval.py", evaluation), env(**changes)]


def self_test(file="src/value.txt", **more):
    """broken must not pass; worse must score lower than the start, better higher: {path: content}"""
    return call("self_test", **({"broken": {file: "kaputt\n"}, "worse": {file: "0.5\n"}} | more))


class Generator(LoopTest):
    def setUp(self):
        super().setUp()
        self.package = self.e.root / "neu"

    def new(self, steps, *lines, source=None, code=0):
        """-> output. `lines` is what the user types; after the last one the input ends."""
        self.model = self.e.model(steps)
        args = ["--source", source] if source else []
        return self.e.loop("new", self.package, *args, "--model", "openai/loop", input="".join(f"{x}\n" for x in lines),
                           code=code)

    def config(self):
        return yaml.safe_load((self.package / "env.yaml").read_text(encoding="utf-8"))

    def refuses_to_start(self):
        self.assertIn("new", self.e.start(self.package, code=1))

    def told(self, *roles):
        """What the generator has seen, by role; without roles everything."""
        return "\n".join(str(m.get("content")) for b in self.model.bodies for m in b["messages"]
                         if not roles or m["role"] in roles)

    # -- the way through ------------------------------------------------------------
    def test_from_the_goal_to_a_run(self):
        project = self.e.project()
        out = self.new([say("FRAGE: Wie lange je Runde?"), *files(), self_test(), say("Fertig.")],
                       "ZIEL-MARKE", "2 Minuten", "j", source=project)
        self.assertIn("FRAGE: Wie lange", out)
        first = "\n".join(str(m.get("content")) for m in self.model.first[0]["messages"])
        self.assertIn("ZIEL-MARKE", first)
        self.assertIn("- read(path: str, start: int = 1)", first)       # its tools are there from the start
        self.assertNotIn("load_tools", first)
        self.assertIn("src/value.txt", first)               # it knows the project before it asks
        for shown in ("src/fixed", "rounds", f"start {self.package}"):
            self.assertIn(shown, out)
        self.assertEqual(str(project.resolve()), str(Path(self.config()["source"]["path"]).resolve()))
        self.assertEqual("", git(project, "status", "--porcelain"))
        self.assertEqual([], self.e.containers())
        self.e.model([value(3), submit()])
        self.e.start(self.package)
        self.assertEqual([(0, "base"), (1, "keep")], self.e.decisions())

    def test_a_correction_goes_back_to_the_generator(self):
        out = self.new([*files(), self_test(), say("Fertig."), env(stop={"rounds": 4}), self_test(), say("Vier.")],
                       "ziel", "Lieber vier Runden KORREKTUR", "j", source=self.e.project())
        self.assertIn("KORREKTUR", self.told())
        self.assertIn("Vier.", out)
        self.assertEqual(4, self.config()["stop"]["rounds"])
        self.e.loop("check", self.package, "--model", "openai/loop")

    def test_a_folder_without_git(self):
        self.new([*files(), self_test(), say("Fertig.")], "ziel", "j", source=self.e.project(with_git=False))
        self.e.loop("check", self.package, "--model", "openai/loop")

    def test_no_project_begins_with_its_own_files(self):
        self.new([write("start/src/value.txt", "1\n"), write("start/src/fixed/limit.txt", "100\n"), *files(),
                  self_test(), say("Fertig.")], "ziel", "j")
        self.assertNotIn("path", self.config()["source"])
        self.e.loop("check", self.package, "--model", "openai/loop")

    def test_from_nothing_a_better_state_replaces_the_worse_one(self):
        steps = files(FROM_NOTHING, source={"edit": ["."]})
        self.new([*steps, call("self_test", broken={"value.txt": "kaputt"}, better={"value.txt": "3"}), say("Fertig.")],
                 "ziel", "j")
        self.e.loop("check", self.package, "--model", "openai/loop")

    def test_a_part_of_a_repository(self):
        project = self.e.project()
        self.new([*files(), self_test(), say("Fertig.")], "ziel", "j", source=project / "src")
        self.assertEqual(str(project.resolve()), str(Path(self.config()["source"]["path"]).resolve()))

    # -- approval ---------------------------------------------------------------------
    def test_without_approval_nothing_starts(self):
        self.new([*files(), self_test(), say("Fertig.")], "ziel", source=self.e.project(), code=1)
        self.assertTrue((self.package / "eval.py").exists())
        self.refuses_to_start()

    def test_going_on_later(self):
        project = self.e.project()
        out = self.new([say("FRAGE-EINS")], "ziel", "ANTWORT-EINS", source=project, code=None)
        self.assertIn(f"tb -c IsaaLoop new {self.package} --kwargs model=openai/loop", out)          # works when it is pasted
        self.assertIn(f"tb -c IsaaLoop new {self.package}", self.e.start(self.package, code=1))
        steps = [*files(), self_test(), say("Fertig.")]
        self.model = self.e.model()
        self.model.rounds = [steps, steps]                  # the talk so far may arrive as messages or as text
        self.e.loop("new", self.package, "--model", "openai/loop", input="weiter\nj\n")
        for part in ("ziel", "FRAGE-EINS", "ANTWORT-EINS"):
            self.assertIn(part, self.told())
        self.e.loop("check", self.package, "--model", "openai/loop")

    def test_a_folder_with_other_files_is_left_alone(self):
        self.package.mkdir()
        (self.package / "brief.txt").write_text("wichtig")
        self.new([], "ziel", source=self.e.project(), code=1)
        self.assertEqual(["brief.txt"], os.listdir(self.package))
        self.assertEqual([], self.model.bodies)

    # -- the self test ------------------------------------------------------------------
    def not_offered(self, *steps, said=""):
        """The user would say yes, but is not asked; a tool tells the generator why."""
        self.new([*steps, say("Fertig.")], "ziel", "j", source=self.e.project(), code=None)
        self.assertIn(said, self.told("tool"))
        self.assertIn("\nj", "\n" + self.told("user"))      # an answer like any other
        self.refuses_to_start()

    def test_without_a_self_test(self):
        self.not_offered(*files())

    def test_an_eval_that_passes_broken_code(self):
        self.not_offered(*files(TOLERANT), self_test(), said="broken")

    def test_an_eval_that_does_not_see_the_difference(self):
        self.not_offered(*files(BLIND), self_test(), said="worse")

    def test_a_start_that_does_not_pass(self):
        self.not_offered(*files("raise SystemExit('EVAL-KAPUTT')"), self_test(), said="EVAL-KAPUTT")

    def test_a_change_after_the_self_test(self):
        self.not_offered(*files(), self_test(), write("eval.py", EVAL + "\n"))

    def test_no_stop(self):
        self.not_offered(*files(stop=None), self_test(), said="stop")

    def test_noise_decides_min_delta(self):
        self.new([*files(NOISY, score={"direction": "max", "min_delta": 0.0001}), self_test(worse={"src/value.txt": "0.1\n"}),
                  say("Fertig.")], "ziel", "j", source=self.e.project())
        self.assertGreater(self.config()["score"]["min_delta"], 0.01)
        self.assertLess(self.config()["score"]["min_delta"], 0.5)

    def test_the_time_of_the_eval_is_measured(self):
        short = files(SLOW, time={"round_min": 2, "eval_min": 0.03})    # 1.8 s, too close to the real time
        self.not_offered(*short, self_test(), said="eval_min")

    # -- borders ------------------------------------------------------------------------
    def test_it_reads_only_the_project(self):
        project = self.e.project()
        (self.e.root / "draussen.txt").write_text("GEHEIM-DRAUSSEN")
        (project / "link.txt").symlink_to(self.e.root / "draussen.txt")
        (project / ".gitignore").write_text("privat.txt\n")
        (project / "privat.txt").write_text("GEHEIM-IGNORIERT")
        (project / ".env").write_text("KEY=GEHEIM-ENV")
        (project / "src/lang.py").write_text("SUCHWORT = 1\n")
        paths = ["../draussen.txt", str(self.e.root / "draussen.txt"), "link.txt", "privat.txt", ".env"]
        self.new([*(call("read", path=p) for p in paths), call("search", text="GEHEIM"), call("search", text="SUCHWORT"),
                  call("read", path="src/lang.py"), say("?")], "ziel", source=project, code=None)
        told = self.told("tool")
        for secret in ("GEHEIM-DRAUSSEN", "GEHEIM-IGNORIERT", "GEHEIM-ENV"):
            self.assertNotIn(secret, told)
        self.assertIn("src/lang.py", told)
        self.assertIn("SUCHWORT = 1", self.told("tool").split("src/lang.py")[-1])

    def test_it_writes_only_the_package(self):
        project = self.e.project()
        self.new([write("../draussen.txt", "x"), write(str(project / "src/value.txt"), "9"), write("notizen.sh", "x"),
                  write("holdout/a.txt", "x"), say("?")], "ziel", source=project, code=None)
        self.assertFalse((self.e.root / "draussen.txt").exists())
        self.assertFalse((self.package / "notizen.sh").exists())
        self.assertEqual("1\n", (project / "src/value.txt").read_text())
        self.assertTrue((self.package / "holdout/a.txt").exists())

    def test_it_writes_through_no_link_of_the_user(self):
        data = self.e.root / "daten"
        data.mkdir()
        (data / "x").write_text("vom Nutzer")
        self.package.mkdir()
        from toolboxv2.mods.IsaaLoop.generator import Generator as Writer
        g = Writer(self.package, None, "openai/loop", print)
        (self.package / "holdout").symlink_to(data)
        (self.package / "eval.py").symlink_to(data / "x")
        for path in ("holdout/x", "eval.py"):
            self.assertIn("link", g.write(path, "neu"))
        self.assertEqual("vom Nutzer", (data / "x").read_text())

    def test_the_tools(self):
        self.new([say("?")], "ziel", source=self.e.project(), code=None)
        names = {t["function"]["name"] for t in self.model.first[0]["tools"]}
        self.assertLessEqual({"files", "read", "search", "write", "self_test", "web_search"}, names)
        for name in ("vfs_shell", "exec_code", "look_at", "spawn_sub_agent", "sandbox_shell", "web_shell"):
            self.assertNotIn(name, names)


if __name__ == "__main__":
    unittest.main()
