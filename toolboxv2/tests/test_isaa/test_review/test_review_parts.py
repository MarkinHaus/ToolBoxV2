"""Single parts of the review that a whole run would only reach with a lot of time or many runs (specs §3, §7, S18, S37, S44)."""
import html
import json
import os
import re
import tempfile
import time
import types
import unittest
from pathlib import Path

from toolboxv2.mods.isaa.extras.review import agents, places, proof, report, seeds

DATA = {"run": 1, "files": ["a.py"], "full": True, "seconds": 5, "reliable": None, "seeds": {"planted": 0, "found": 0}, "place": "docker",
        "findings": [], "facts": {}, "spec_rules": {}, "old": 0, "models": {"fast": "x", "complex": "y"}, "not_checked": [], "tokens": 0}


class Folder(unittest.TestCase):
    def setUp(self):
        t = tempfile.TemporaryDirectory()
        self.addCleanup(t.cleanup)
        self.root = Path(t.name).resolve()
        for state in ("old", "new"):
            (self.root / state).mkdir()
            (self.root / state / "a.py").write_text("one\ntwo\nthree\nfour\nfive\nsix\nseven\n")
        self.old, self.new = self.root / "old", self.root / "new"


class InLocalUI(unittest.TestCase):
    """S46, S57"""
    FINDING = {"id": "F1", "level": "proven", "kind": "spec", "file": "a.py", "line": 3, "effect": "<img src=x onerror=alert(1)>",
               "proof": "old 0, new 1", "suggestion": "</div><script>1</script>"}

    def page(self, **more):
        return report.page({**DATA, "rate": {"planted": 0, "found": 0}, "findings": [self.FINDING], **more}, "+ <b>")

    def buttons(self, page):
        return [json.loads(html.unescape(x)) for x in re.findall('hx-vals="([^"]*)"', page)]

    def test_buttons_know_run_finding_and_models(self):
        both = {"run": "1", "fast": "x", "complex": "y"}
        self.assertEqual([{**both, "fix": "F1", "local": True}, {**both, "reject": "F1", "local": True}], self.buttons(self.page(place="local")))
        fix = {"finding": "F1", "run": 1, "patch": "/x/F1.patch", "said": "", "verdict": "ok", "reason": ""}
        self.assertEqual([], self.buttons(self.page(fix=fix)))
        self.assertIn("+ &lt;b&gt;", self.page(fix=fix))

    def test_text_of_a_model_stays_text(self):
        for bad in ("<img", "</div><script>1"):
            self.assertNotIn(bad, self.page())

    def test_localui_can_start_it_and_shows_the_page(self):
        from toolboxv2.flows.isaa import code_review
        from toolboxv2.tb_core.localUI import catalog, runner
        flow = catalog._flow_file(Path(code_review.__file__).read_text(encoding="utf-8"))
        self.assertTrue(flow["callable"], flow["reason"])
        self.assertGreater(flow["timeout"], max(code_review.LIMIT.values()))
        out = report.Outcome({"status": "clean"}, "<p>x</p>")
        self.assertEqual(({"type": "html", "value": "<p>x</p>"}, {"status": "clean"}), (runner.output(out), out))
        self.assertEqual("json", runner.output(dict(out))["type"])
        self.assertEqual((2, "why"), (code_review.Refused("why").code, str(code_review.Refused("why"))))


class HiddenErrors(Folder):
    def test_more_of_them_in_a_large_change(self):
        """S37"""
        judge = types.SimpleNamespace(files=["a.py"])
        self.assertEqual({"spec": 2, "security": 1}, seeds.Planter(judge, 1000).left)
        self.assertEqual({"spec": 3, "security": 2}, seeds.Planter(judge, 1001).left)

    def test_place_of_a_suspicion(self):
        """S42: lines of the copy with the errors, counted in the clean state; two lines away still counts."""
        hidden = [seeds.Seed("spec", "a.py", "two", "two\nmore\nmore", 2), seeds.Seed("spec", "a.py", "seven", "7", 7)]
        self.assertEqual([1, 2, 3, 7], [seeds.clean_line(hidden, "a.py", n) for n in (1, 2, 5, 9)])
        self.assertEqual([hidden[0], hidden[0], hidden[1], hidden[1], None],
                         [seeds.meant(hidden, "a.py", n) for n in (2, 4, 5, 7, 10)])
        self.assertIsNone(seeds.meant(hidden, "b.py", 2))


class Rate(unittest.TestCase):
    def test_only_from_twenty_on_and_as_a_range(self):
        """S44"""
        for planted, shown in ((19, False), (20, True)):
            text = report.render({**DATA, "rate": {"planted": planted, "found": 15}})
            self.assertEqual(shown, "%" in text, text)
        self.assertEqual((53, 89), report.span(15, 20))
        self.assertEqual((84, 100), report.span(20, 20))


class WithoutRunning(Folder):
    def test_reads_only_the_two_states(self):
        """S13"""
        (self.root / "secret.txt").write_text("PRIVATE")
        os.symlink(self.root / "secret.txt", self.new / "link.txt")
        box = places.ReadBox({"old": self.old, "new": self.new})
        self.assertIn("2: two", box.show("new/a.py", 1))
        self.assertEqual("new/a.py:3: three", box.find("three", "new/"))
        for name in ("new/../secret.txt", "secret.txt", "/etc/passwd", "new/link.txt", ""):
            self.assertIn("Error", box.show(name, 1), name)

    def test_agent_is_not_told_about_tools_it_does_not_have(self):
        """S14a"""
        judge = proof.Judge(None, self.old, self.new, ["a.py"], [], False, 1)
        text = agents.role(agents.ROLE_B, runs=False)
        have = {f.__name__ for f in agents.tools_b(judge, agents.Verdict(), False)}
        for name in ("proof_command", "proof_gap", "proof_quote", "reasoned", "nothing_wrong"):
            self.assertEqual(name in have, f"{name}(" in text, name)
        self.assertNotIn("sandbox_shell", text)
        full = agents.role(agents.ROLE_B, runs=True)
        self.assertIn("proof_command(", full)
        self.assertNotIn(agents.PROOFS, full)


class Local(Folder):
    def test_nothing_starts_after_the_end(self):
        """S16: a thread that is still at work must not leave a new container or folder behind."""
        noted = []
        temp = types.SimpleNamespace(folder=self.root, id="t", closed=True, places=[], note_box=noted.append)
        for kind in (places.LocalPlace, places.DockerPlace):
            with self.subTest(kind.__name__), self.assertRaisesRegex(places.ReviewError, places.T("Der Lauf ist zu Ende")):
                kind(temp, "x", "none:0", self.old, self.new).box("b")
        self.assertEqual(["review_t_x"], noted)                         # noted before it can start
        self.assertEqual({"old", "new"}, {p.name for p in self.root.iterdir()})

    def box(self):
        temp = types.SimpleNamespace(folder=self.root, id="t", closed=False, places=[])
        return places.LocalPlace(temp, "x", "", self.old, self.new).box("b")

    @unittest.skipIf(os.name == "nt", "bash")
    def test_time_is_over(self):
        """S18: the command and everything it started ends."""
        box, start = self.box(), time.monotonic()
        code, _ = box.run("(sleep 3; touch late) & sleep 30", timeout=0.5)
        self.assertEqual(places.TIMED_OUT, code)
        self.assertLess(time.monotonic() - start, 3)
        time.sleep(3)
        self.assertFalse((box.root / "new/late").exists())

    def test_tests_without_a_result_say_why(self):
        """S4: neither a timeout nor a crash is "nothing red"."""
        for code, out in ((places.TIMED_OUT, "3 passed"), (1, "ImportError: no conftest"), (127, ""), (130, "3 passed"),
                          (1, "INTERNALERROR> x\n3 passed")):
            with self.subTest(code):
                self.assertTrue(proof.run_tests(types.SimpleNamespace(run=lambda *a, r=(code, out): r), "new", ["x"], False, 1).problem)
        ok = proof.run_tests(types.SimpleNamespace(run=lambda *a: (1, "FAILED t/test_a.py::A::test_b - x\n1 failed, 2 passed")), "new", ["x"], False, 1)
        self.assertEqual(({"t/test_a.py::A::test_b"}, ""), (ok.red, ok.problem))

    @unittest.skipIf(os.name == "nt", "bash; Windows cannot ask a program to stop")
    def test_time_over_keeps_what_was_red_until_then(self):
        """S19: the command is asked to stop first, so that `tb --test` can still say it."""
        code, out = self.box().run("trap 'echo FAILED t/test_a.py::test_b; exit 130' TERM; while :; do sleep 0.1; done", timeout=0.5)
        self.assertEqual((places.TIMED_OUT, "FAILED t/test_a.py::test_b"), (code, out.strip()))
        run = proof.run_tests(types.SimpleNamespace(run=lambda *a: (code, out)), "new", ["x"], False, 1)
        self.assertEqual({"t/test_a.py::test_b"}, run.red)
        self.assertTrue(run.problem)

    def test_old_state_runs_only_what_is_red_now(self):
        """S19: a test that `old` does not have was never red there, and does not make pytest run everything."""
        (self.old / "conftest.py").write_text("AREAS = {'probe': ('t',)}\n")
        (self.old / "t").mkdir()
        (self.old / "t/test_a.py").write_text("def test_b(): pass\n")
        written, commands = {}, []

        def run(command, state, timeout):
            commands.append(command)
            return 1, "FAILED t/test_a.py::test_b\n1 failed"
        box = types.SimpleNamespace(run=run, write=lambda state, name, content: written.update({(state, name): content}))
        got = proof.run_only(box, "old", self.old, {"t/test_a.py::test_b", "t/test_a.py::test_new", "t/test_c.py::test_d"}, False, 1)
        self.assertEqual({"t/test_a.py::test_b"}, got.red)
        self.assertEqual([{"t/test_a.py::test_b": True}], [json.loads(x) for x in written.values()])
        self.assertEqual(1, len(commands))
        self.assertIn("--test probe --fast -- --lf", commands[0])
        self.assertEqual(set(), proof.run_only(box, "old", self.old, {"t/test_c.py::test_d"}, False, 1).red)
        self.assertEqual(1, len(commands))

    def test_a_file_that_did_not_load_had_no_green_tests(self):
        """S19"""
        (self.old / "conftest.py").write_text("AREAS = {'probe': ('t',)}\n")
        (self.old / "t").mkdir()
        (self.old / "t/test_a.py").write_text("import gone\ndef test_b(): pass\n")
        box = types.SimpleNamespace(run=lambda *a: (1, "ERROR t/test_a.py - ImportError\n1 error"), write=lambda *a: None)
        self.assertEqual({"t/test_a.py::test_b"}, proof.run_only(box, "old", self.old, {"t/test_a.py::test_b"}, False, 1).red)

    def test_no_keys_in_the_surroundings(self):
        """S14: the code that is reviewed does not get the keys of the user."""
        from unittest.mock import patch
        with patch.dict(os.environ, {"SHOP_API_KEY": "MARK-1", "SHOP_TOKEN": "MARK-2"}):
            _, out = self.box().run("set" if os.name == "nt" else "env")
        self.assertNotIn("MARK-", out)


if __name__ == "__main__":
    unittest.main()
