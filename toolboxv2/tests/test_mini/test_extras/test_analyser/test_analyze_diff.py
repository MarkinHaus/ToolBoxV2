"""tb analyze diff: only what is new between two states, and never "0 new" for something that was not checked."""
import json
import os
import subprocess
import sys

from toolboxv2.tb_core import lang
from toolboxv2.tests.test_mini.test_extras.test_analyser.analyze_env import MODULE, ROOT, AnalyzeCase
from toolboxv2.utils.extras.code_analyzer.tb_analyze import diff_analyze, diff_analyze_git
from toolboxv2.utils.extras.code_analyzer.tb_analyze_diff import render

# Rules of its own, so the settings of this repository do not count
RULES = '[tool.ruff.lint]\nselect = ["E7", "F"]\n'


def deep(name, n, indent=""):
    return f"{indent}def {name}(x):\n" + "".join(f"{indent}    if x == {i}:\n{indent}        x += 1\n" for i in range(n - 1)) \
        + f"{indent}    return x\n"


class Folders(AnalyzeCase):
    def states(self, old: dict, new: dict):
        return self.write({"pyproject.toml": RULES, **old}, "old"), self.write({"pyproject.toml": RULES, **new}, "new")

    def diff(self, old: dict, new: dict, *metrics, **kw):
        return diff_analyze(*self.states(old, new), metrics=list(metrics) or None, **kw)

    def found(self, r):
        return [(i.file, i.line, i.rule) for i in r.issues]

    def cli(self, *args):
        return subprocess.run([sys.executable, "-m", MODULE, "diff", *map(str, args)], capture_output=True, text=True, encoding="utf-8",
                              timeout=60, env={**os.environ, "PYTHONPATH": str(ROOT), "TB_HOME": str(self.dir / "home"), "PYTHONIOENCODING": "utf-8"})


class New(Folders):
    def test_moved_code_is_not_new_and_the_line_is_the_new_one(self):
        old = "def a(x):\n    return eval(x)\n\n\ndef b(x):\n    return missing\n"
        new = '"""Doc."""\n\n\ndef b(x):\n    return missing\n\n\ndef c(x):\n    exec(x)\n\n\ndef a(x):\n        return   eval(x)\n'
        r = self.diff({"m.py": old}, {"m.py": new}, "lint", "security")
        self.assertEqual(self.found(r), [("m.py", 9, "B102")])
        self.assertEqual((r.exit_code, r.metrics["lint"].new, r.metrics["security"].new), (1, 0, 1))
        self.assertEqual(self.found(self.diff({"m.py": new}, {"m.py": "\n\n" + new})), [])

    def test_the_same_line_once_more(self):
        """Of three equal lines the added one is shown."""
        old = "def a(x):\n    eval(x)\n\n\ndef z(x):\n    eval(x)\n"
        new = "def a(x):\n    eval(x)\n\n\ndef m(x):\n    eval(x)\n\n\ndef z(x):\n    eval(x)\n"
        self.assertEqual(self.found(self.diff({"m.py": old}, {"m.py": new}, "security")), [("m.py", 6, "B307")])

    def test_other_name_on_the_same_line(self):
        """Before "a" was unused, now "b": one finding with the same rule and line each, but another one."""
        r = self.diff({"m.py": "from os import path, sep\nprint(sep)\n"}, {"m.py": "from os import path, sep\nprint(path)\n"}, "lint")
        self.assertEqual([i.message for i in r.issues], ["`os.sep` imported but unused"])

    def test_a_new_file_and_unchanged_files(self):
        r = self.diff({"same.py": "eval('1')\n"}, {"same.py": "eval('1')\n", "pkg/new.py": "eval('1')\n", "a.js": "x", "b.md": "x"}, "security")
        self.assertEqual(self.found(r), [("pkg/new.py", 1, "B307")])
        self.assertEqual((r.files["added"], r.metrics["security"].files), (["a.js", "b.md", "pkg/new.py"], 1))
        self.assertEqual([x["file"] for x in r.files["not_checked"]], ["a.js", "b.md"])

    def test_a_renamed_file(self):
        code = "def a(x):\n    y = x + 1\n    return eval(y)\n"
        r = self.diff({"a.py": code}, {"sub/b.py": code + "\n\ndef c(x):\n    exec(x)\n"}, "security")
        self.assertEqual(r.files["renamed"], [{"old": "a.py", "new": "sub/b.py"}])
        self.assertEqual((r.files["added"], r.files["deleted"], self.found(r)), ([], [], [("sub/b.py", 7, "B102")]))

    def test_complexity(self):
        old = {"m.py": deep("fine", 10) + deep("crosses", 14) + deep("worse", 20) + deep("bit", 20) + deep("much", 60)
               + deep("moved", 18) + "class K:\n    pass\n"}
        new = {"m.py": deep("much", 63) + deep("fine", 12) + deep("crosses", 16) + deep("worse", 23) + deep("bit", 22)
               + "class K:\n" + deep("moved", 18, "    ") + "    def outer(self):\n" + deep("inner", 17, "        ")}
        r = self.diff(old, new, "complexity")
        self.assertEqual({i.message.split(":")[0]: (i.old_value, i.value) for i in r.issues},
                         {"crosses": (14, 16), "worse": (20, 23), "K.outer.inner": (None, 17)})
        self.assertEqual(self.diff(new, new | {"x.py": "a = 1\n"}, "complexity").exit_code, 0)

    def test_only_these_files(self):
        old, new = self.states({}, {"a.py": "eval('1')\n", "sub/b.py": "eval('1')\n", "subway.py": "eval('1')\n"})
        self.assertEqual(self.found(diff_analyze(old, new, files=["sub"], metrics=["security"])), [("sub/b.py", 1, "B307")])
        self.assertEqual(self.found(diff_analyze(old, new, files=[str(new / "a.py")], metrics=["security"])), [("a.py", 1, "B307")])

    def test_new_exceptions_and_changed_rules_are_told(self):
        old, new = self.states({"m.py": "a = 1  # noqa\n"}, {"m.py": "b = 1\na = 1  # noqa\neval('1')  # nosec\n",
                                                             "pyproject.toml": '[tool.ruff.lint]\nselect = ["W"]\n'})
        r = diff_analyze(old, new)
        self.assertEqual([(s["file"], s["line"]) for s in r.suppressions], [("m.py", 3)])
        self.assertEqual(r.notes, [{"kind": "ruff_config_changed", "files": ["pyproject.toml"]}])
        for text in ("nosec", "pyproject.toml"):
            self.assertIn(text, render(r))

    def test_nothing_is_written_into_the_folders(self):
        old, new = self.states({"m.py": "a = 1\n"}, {"m.py": "a = 2\n"})
        diff_analyze(old, new)
        self.assertEqual({p.name for d in (old, new) for p in d.rglob("*")}, {"m.py", "pyproject.toml"})


class Dead(Folders):
    """Vulture looks at one file: what another file uses is not dead."""

    def dead(self, old, new):
        r = self.diff(old, new, "dead_code")
        self.assertEqual(r.metrics["dead_code"].status, "ran")
        return [(i.file, i.message) for i in r.issues]

    def test_used_elsewhere(self):
        lib = "def used():\n    pass\n\n\ndef by_route():\n    pass\n\n\ndef dead():\n    pass\n"
        r = self.dead({"main.py": "import lib\n\nlib.used()\n", "page.html": "<a href='/api/lib/by_route'>"},
                      {"main.py": "import lib\n\nlib.used()\n", "page.html": "<a href='/api/lib/by_route'>", "lib.py": lib})
        self.assertEqual(r, [("lib.py", "unused function 'dead'")])

    def test_a_second_definition_is_no_use(self):
        r = self.dead({"other.py": "def twice():\n    pass\n"}, {"other.py": "def twice():\n    pass\n", "lib.py": "def twice():\n    pass\n"})
        self.assertEqual(r, [("lib.py", "unused function 'twice'")])

    def test_the_last_use_was_removed(self):
        lib = "def helper():\n    pass\n"
        old = {"lib.py": lib, "main.py": "import lib\n\nlib.helper()\n"}
        self.assertEqual(self.dead(old, {"lib.py": lib + "\n\nx = 1\nprint(x)\n", "main.py": "print(1)\n"}),
                         [("lib.py", "unused function 'helper'")])

    def test_local_names_and_imports_are_not_used_by_others(self):
        other = "import json\nimport os\n\nlocal = os.sep\nprint(local, json)\n"
        lib = "import json\nimport os\n\nfrom x import offered\n\n\nprint(os)\n\n\ndef f():\n    local = 1\n\n\nf()\n"
        user = "from lib import (\n    offered,\n)\n\nprint(offered)\n"
        self.assertEqual(self.dead({"other.py": other, "user.py": user}, {"other.py": other, "user.py": user, "lib.py": lib}),
                         [("lib.py", "unused import 'json'"), ("lib.py", "unused variable 'local'")])

    def test_a_changed_line_does_not_make_it_newly_dead(self):
        self.assertEqual(self.dead({"m.py": "def f(a):\n    print(a)\n"}, {"m.py": "def f(a, b=1):\n    print(a, b)\n"}), [])

    def test_code_after_return(self):
        self.assertEqual(self.dead({}, {"a.py": "def f():\n    return 1\n    print(2)\n\n\nf()\n"}), [("a.py", "unreachable code after 'return'")])


class NotChecked(Folders):
    def test_broken_tools(self):
        old, new = self.states({}, {"m.py": "def a(x):\n    eval(x)\n    return missing\n"})
        self.broken("ruff", "bandit")
        r = diff_analyze(old, new)
        for m in ("lint", "security"):
            s = r.metrics[m]
            self.assertEqual((s.status, s.new), ("failed", None))
            self.assertIn("exit 2: boom", s.reason)
        self.assertEqual((r.exit_code, r.metrics["complexity"].status, r.metrics["dead_code"].new), (2, "ran", 1))
        c = self.cli(old, new)
        self.assertEqual(c.returncode, 2, c.stderr)
        self.assertRegex(c.stdout, r"lint +NICHT GEPRÜFT: ruff failed, exit 2: boom")
        self.assertNotRegex(c.stdout, r"(lint|security) +0")

    def test_missing_tools_are_not_installed(self):
        old, new = self.states({}, {"m.py": "eval('1')\n"})
        calls = self.dir / "calls"
        self.no_tools(f"open({str(calls)!r}, 'a').write('x')")
        r = diff_analyze(old, new, metrics=["lint", "security"])
        self.assertEqual({m: s.reason for m, s in r.metrics.items()},
                         {t: f"'{n}' is not installed. Install it: pip install {n}" for t, n in (("lint", "ruff"), ("security", "bandit"))})
        self.assertFalse(calls.exists())

    def test_a_worker_that_breaks(self):
        old, new = self.states({}, {"m.py": "eval('1')\n"})
        self.no_tools("import sys; sys.exit('worker is gone')")
        r = diff_analyze(old, new, metrics=["complexity", "dead_code"])
        self.assertEqual([(s.status, s.new) for s in r.metrics.values()], [("failed", None)] * 2)
        self.assertIn("worker is gone", r.metrics["complexity"].reason)

    def test_a_file_that_does_not_parse(self):
        r = self.diff({}, {"bad.py": "def f(:\n", "good.py": "eval('1')\n"})
        self.assertEqual(r.exit_code, 2)
        for m in ("security", "complexity", "dead_code"):
            self.assertEqual((r.metrics[m].status, r.metrics[m].new, list(r.metrics[m].failed_files)), ("failed", None, ["bad.py"]), m)
            self.assertIn("1 of 2 files, first: bad.py", r.metrics[m].reason)
        self.assertIn(("good.py", 1, "B307"), self.found(r))
        self.assertIn("invalid-syntax", {i.rule for i in r.issues if i.file == "bad.py"})

    def test_the_old_file_did_not_parse(self):
        r = self.diff({"m.py": "def f(:\n"}, {"m.py": "eval('1')\n"})
        self.assertEqual((r.exit_code, r.notes), (1, [{"kind": "old_not_readable", "files": ["m.py"]}]))

    def test_nothing_that_fits(self):
        r = self.diff({}, {"a.js": "eval(1)\n"})
        self.assertEqual({(s.status, s.new) for s in r.metrics.values()}, {("not_applicable", None)})
        self.assertIn("Kein Werkzeug für: 1× .js", render(r))

    def test_wrong_input_is_an_error(self):
        old, new = self.states({}, {"m.py": "a = 1\n"})
        (self.dir / "void").mkdir()
        for args, kw in (((old, self.dir / "nowhere"), {}), ((old, old), {}), ((old, self.dir / "void"), {}),
                         ((old, new), {"files": ["typo.py"]}), ((old, new), {"files": []}), ((old, new), {"metrics": ["lnit"]})):
            with self.subTest(args=args, **kw), self.assertRaises((OSError, ValueError)):
                diff_analyze(*args, **kw)

    def test_wrong_input_ends_the_command_with_2(self):
        old, new = self.states({}, {"m.py": "a = 1\n"})
        for args in ([old, self.dir / "nowhere"], [old], [old, new, "--git", "HEAD"]):
            with self.subTest(cli=args):
                self.assertEqual(self.cli(*args).returncode, 2)


class Command(Folders):
    def test_exit_codes_and_json(self):
        old, new = self.states({"m.py": "a = 1\n"}, {"m.py": "a = 2\n"})
        r = self.cli(old, new, "--json")
        self.assertEqual((r.returncode, json.loads(r.stdout)["exit_code"]), (0, 0), r.stderr)
        (new / "m.py").write_text("eval('1')\n")
        out = self.dir / "out.json"
        r = self.cli(old, new, "--metrics", "security", "--files", "m.py", "--output", out)
        self.assertEqual(r.returncode, 1, r.stderr)
        self.assertIn("m.py:1  B307", r.stdout)
        data = json.loads(out.read_text(encoding="utf-8"))
        self.assertEqual({k: data["issues"][0][k] for k in ("metric", "rule", "file", "line", "severity", "text")},
                         {"metric": "security", "rule": "B307", "file": "m.py", "line": 1, "severity": "medium", "text": "eval('1')"})
        self.assertEqual({k: data["metrics"]["security"][k] for k in ("status", "reason", "files", "new")},
                         {"status": "ran", "reason": None, "files": 1, "new": 1})

    def test_in_english(self):
        lang.use("en")
        self.addCleanup(lang.use, None)
        text = render(self.diff({}, {"m.py": deep("f", 20) + "eval('1')\n", "a.js": ""}, "complexity", "security"))
        for part in ("New compared to", "1 new · 1 files", "f: complexity 20, new function", "No tool for: 1× .js"):
            self.assertIn(part, text)


class Git(Folders):
    def git(self, *args):
        return subprocess.run(["git", "-C", str(self.repo), "-c", "user.name=t", "-c", "user.email=t@t", "-c", "commit.gpgsign=false", *args],
                              check=True, capture_output=True, text=True).stdout

    def setUp(self):
        super().setUp()
        self.repo = self.write({"pyproject.toml": RULES, ".gitignore": "ignored.py\n", "kept.py": "eval('1')\n", "gone.py": "eval('1')\n",
                                "sub/m.py": "def a(x):\n    eval(x)\n", "lib.py": "def helper():\n    pass\n"}, "repo ä")
        self.git("init", "-q")
        self.git("add", "-A")
        self.git("commit", "-qm", "one")

    def test_staged_unstaged_new_and_deleted_files(self):
        self.write({"staged.py": "eval('2')\n", "sub/m.py": "\n\ndef a(x):\n    eval(x)\n    exec(x)\n", "ignored.py": "eval('1')\n"}, "repo ä")
        self.git("add", "staged.py")
        self.write({"neu ü.py": "import lib\n\nlib.helper()\neval('3')\n"}, "repo ä")
        (self.repo / "gone.py").unlink()
        status, index = self.git("status", "--porcelain"), (self.repo / ".git" / "index").read_bytes()
        os.utime(self.repo / "kept.py", (1, 1))     # a plain "git diff" would now write the index
        r = diff_analyze_git("HEAD", self.repo / "sub")
        self.assertEqual({k: r.files[k] for k in ("added", "changed", "deleted")},
                         {"added": ["neu ü.py", "staged.py"], "changed": ["sub/m.py"], "deleted": ["gone.py"]})
        self.assertEqual([x for x in self.found(r) if x[2].startswith("B")],
                         [("neu ü.py", 4, "B307"), ("staged.py", 1, "B307"), ("sub/m.py", 5, "B102")])
        self.assertEqual((self.repo / ".git" / "index").read_bytes(), index)
        self.assertEqual(self.git("status", "--porcelain"), status)

    def test_nothing_changed_and_an_older_commit(self):
        self.assertEqual(diff_analyze_git("HEAD", self.repo).exit_code, 0)
        self.write({"kept.py": "eval('1')\nexec('1')\n"}, "repo ä")
        self.git("commit", "-qam", "two")
        self.assertEqual(diff_analyze_git("HEAD", self.repo).exit_code, 0)
        c = self.cli("--git", "HEAD~1", "--repo", self.repo, "--metrics", "security")
        self.assertEqual(c.returncode, 1, c.stderr)
        self.assertIn("kept.py:2  B102", c.stdout)

    def test_the_same_answer_as_for_two_folders(self):
        old = self.dir / "old"
        subprocess.run(["git", "clone", "-q", str(self.repo), str(old)], check=True, capture_output=True)
        self.write({"lib.py": "import json\nimport sub.m\n\n\ndef helper():\n    return missing\n" + deep("f", 17), "moved.py": "eval('1')\n"}, "repo ä")
        (self.repo / "gone.py").unlink()
        a, b = diff_analyze(old, self.repo), diff_analyze_git("HEAD", self.repo)
        self.assertGreater(len(a.issues), 3)
        self.assertEqual((a.issues, a.files), (b.issues, b.files))

    def test_wrong_commit(self):
        c = self.cli("--git", "nope", "--repo", self.repo)
        self.assertEqual(c.returncode, 2)
        self.assertIn("git rev-parse", c.stderr)
