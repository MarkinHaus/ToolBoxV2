"""tb analyze: what could not be checked is an error, never "0 findings"."""
import json
import os
import shutil
import subprocess
import sys
import time

from toolboxv2.tests.test_mini.test_extras.test_analyser.analyze_env import BAD, MODULE, ROOT, AnalyzeCase, program
from toolboxv2.utils.extras.code_analyzer.tb_analyze import analyze_runtime_touched
from toolboxv2.utils.extras.code_analyzer.tb_analyze_static import analyze_file, analyze_path, generate_html_report


def codes(fm):
    return [i["code"] for i in fm.lint_issues], [i["test_id"] for i in fm.security_issues]


class Loud(AnalyzeCase):
    def cli(self, *args):
        """As by hand: call the command, look at exit code and output."""
        return subprocess.run([sys.executable, "-m", MODULE, "static", *map(str, args)], capture_output=True, text=True,
                              encoding="utf-8", timeout=60, env={**os.environ, "PYTHONPATH": str(ROOT), "TB_HOME": str(self.dir / "home"),
                                                                 "PYTHONIOENCODING": "utf-8"})

    def test_working_tools_find_something(self):
        fm = analyze_file(self.write({"a.py": BAD}) / "a.py", metrics=["lint", "security"])
        self.assertIn("F821", codes(fm)[0])
        self.assertEqual(codes(fm)[1], ["B307"])
        self.assertEqual(fm.errors, [])

    def test_broken_tools_are_an_error(self):
        path = self.write({"a.py": BAD}) / "a.py"
        self.broken("ruff", "bandit")
        for fm in (analyze_file(path, metrics=["lint", "security"]), analyze_path(path).files[0]):
            text = "\n".join(fm.errors)
            self.assertIn("lint: ruff failed, exit 2: boom", text)
            self.assertIn("security: bandit failed, exit 2: boom", text)

    def test_a_tool_without_an_answer_is_an_error(self):
        path = self.write({"a.py": BAD}) / "a.py"
        program(self.dir / "fake", "ruff", "")       # exit 0 and nothing else
        self.env(PATH=f"{self.dir / 'fake'}{os.pathsep}{os.environ['PATH']}")
        self.assertIn("no valid JSON", " ".join(analyze_file(path, metrics=["lint"]).errors))

    def test_command_with_broken_tools(self):
        path = self.write({"a.py": BAD}) / "a.py"
        self.broken("ruff", "bandit")
        r = self.cli(path)
        self.assertEqual(r.returncode, 2, r.stderr)
        self.assertIn("lint=failed | security=failed", r.stdout)
        self.assertIn("boom", r.stdout)

    def test_command_with_working_tools(self):
        r = self.cli(self.write({"a.py": BAD}) / "a.py", "--metrics", "security")
        self.assertEqual(r.returncode, 0, r.stderr)
        self.assertIn("lint=- | security=1 | dead=-", r.stdout)

    def test_a_broken_ruff_config_is_an_error(self):
        d = self.write({"a.py": BAD, "pyproject.toml": "[tool.ruff]\nnonsense = 1\n"})
        self.assertIn("lint: ruff failed, exit 2", " ".join(analyze_file(d / "a.py", metrics=["lint"]).errors))

    def test_a_file_that_does_not_parse_is_an_error_in_every_metric(self):
        d = self.write({"syntax.py": "import os\ndef f(:\n    eval(1)\n", "null.py": "import os\nx = 1 \0\n"})
        for name in ("syntax.py", "null.py"):
            fm = analyze_file(d / name)
            failed = {e.split(":")[0] for e in fm.errors}
            self.assertEqual(failed, {"raw", "complexity", "dead_code", "security", "imports"}, name)
            self.assertIn("invalid-syntax", codes(fm)[0])       # lint reports it as an issue

    def test_the_name_of_a_folder_does_not_hide_a_file_from_bandit(self):
        d = self.write({"me.github.io/a.py": BAD, "CVS_import/a.py": BAD})
        for f in ("me.github.io/a.py", "CVS_import/a.py"):
            self.assertEqual(codes(analyze_file(d / f, metrics=["security"])), ([], ["B307"]), f)

    def test_a_file_with_bom_is_checked(self):
        fm = analyze_file(self.write({"a.py": b"\xef\xbb\xbf" + BAD.encode()}) / "a.py")
        self.assertEqual((fm.errors, fm.dependencies, [b["name"] for b in fm.complexity]), ([], ["os"], ["run"]))

    def test_tools_next_to_python_are_found_without_path(self):
        """venv/bin/python -m toolboxv2 … without activating the venv."""
        path = self.write({"a.py": BAD}) / "a.py"
        self.no_tools("raise SystemExit('no pip here')")
        program(self.dir / "empty", "ruff", "print('[]')")
        self.env(PATH=str(self.dir / "nothing"))
        self.assertEqual(analyze_file(path, metrics=["lint"]).errors, [])

    def test_an_installer_that_only_says_ok_is_an_error_and_asked_once(self):
        d = self.write({f"m{i}.py": BAD for i in range(5)}, "src")
        calls = self.dir / "calls"
        said_ok = f"open({str(calls)!r}, 'a').write('x')"
        self.no_tools(said_ok)
        for n in ("uv", "uvx"):
            program(self.dir / "empty", n, said_ok)
        files = [analyze_file(p, metrics=["lint"]) for p in sorted(d.iterdir())]
        self.assertTrue(all("Failed to install 'ruff'" in " ".join(f.errors) for f in files), files[0].errors)
        self.assertLessEqual(len(calls.read_text()), 2)

    def test_a_missing_tool_without_network_is_quick(self):
        path = self.write({"a.py": BAD}) / "a.py"
        self.no_tools("import sys; sys.exit('No matching distribution')")
        t0 = time.monotonic()
        self.assertIn("No matching distribution", " ".join(analyze_file(path, metrics=["security"]).errors))
        self.assertLess(time.monotonic() - t0, 5)

    def test_unknown_metric(self):
        d = self.write({"a.py": BAD})
        for call in (lambda: analyze_path(d, metrics=["lnit"]), lambda: analyze_file(d / "a.py", metrics=["lnit"])):
            with self.assertRaisesRegex(ValueError, "lnit"):
                call()

    def test_left_out_files_are_named(self):
        d = self.write({"a.py": "x = 1\n", "b.py": "x = 1\n", "huge.py": "x = 1  # " + "x" * 500_001, "empty.py": ""})
        s = analyze_path(d, metrics=["raw"]).summary
        self.assertEqual([(os.path.basename(x["path"]), "larger than" in x["reason"]) for x in s["skipped_files"]], [("huge.py", True)])
        s = analyze_path(d, metrics=["raw"], max_files=1).summary
        self.assertIn("max_files=1 reached", " ".join(x["reason"] for x in s["skipped_files"]))
        self.assertIn("max_files=1 reached", self.cli(d, "--metrics", "raw", "--max-files", "1").stdout)

    def test_a_metric_that_does_not_fit_has_no_number(self):
        d = self.write({"a.js": "eval(1)\n"})
        s = analyze_path(d, languages=["javascript"]).summary
        self.assertEqual({m: x["status"] for m, x in s["metrics"].items()},
                         {"raw": "ran", "complexity": "ran", "dead_code": "not_applicable", "lint": "not_applicable",
                          "security": "not_applicable", "imports": "not_applicable"})
        self.assertIn("lint=n/a", self.cli(d, "--languages", "javascript").stdout)
        self.assertIn("not one of the chosen languages", str(analyze_path(d / "a.js").summary["skipped_files"]))

    def test_complexity_of_functions_inside_functions(self):
        """radon alone leaves them out: tools of an agent are written this way."""
        branches = "\n".join(f"            if x == {i}: pass" for i in range(20))
        code = f"def outer():\n    class A:\n        def method(self, x):\n{branches}\n    def inner(x):\n{branches}\n"
        fm = analyze_file(self.write({"a.py": code}) / "a.py", metrics=["complexity"])
        self.assertEqual({b["name"]: b["complexity"] for b in fm.complexity},
                         {"outer": 1, "outer.A.method": 21, "outer.inner": 21})

    def test_the_html_report_names_what_is_missing(self):
        d = self.write({"a.py": BAD}, "src")
        self.assertNotIn("Incomplete", generate_html_report(analyze_path(d)))
        self.broken("ruff")
        html = generate_html_report(analyze_path(d))
        self.assertIn("Incomplete: 1 not checked", html)
        self.assertIn("boom", html)

    def test_many_files_in_few_calls_give_the_same_result(self):
        d = self.write({f"m{i}.py": BAD + f"\n\ndef f{i}():\n    pass\n" for i in range(6)}, "src")
        one_by_one = [analyze_file(p) for p in sorted(d.iterdir())]
        calls = self.dir / "calls"
        for n in ("ruff", "bandit"):
            program(self.dir / "fake", n, "import subprocess, sys\n"
                    f"open({str(calls)!r}, 'a').write('{n}\\n')\n"
                    f"sys.exit(subprocess.run([{shutil.which(n)!r}, *sys.argv[1:]]).returncode)\n")
        self.env(PATH=f"{self.dir / 'fake'}{os.pathsep}{os.environ['PATH']}")
        together = sorted(analyze_path(d).files, key=lambda f: f.path)
        self.assertEqual([f.to_dict() for f in together], [f.to_dict() for f in one_by_one])
        self.assertLessEqual(calls.read_text().count("bandit"), min(os.cpu_count() or 1, 6))
        self.assertEqual(calls.read_text().count("ruff"), 1)

    def test_files_touched_at_runtime(self):
        path = self.write({"a.py": BAD}) / "a.py"
        (self.dir / "modules.jsonl").write_text('{"modules": [{"file": %s}]}\n' % json.dumps(str(path)), encoding="utf-8")
        self.assertEqual(codes(analyze_runtime_touched(self.dir).files[0])[1], ["B307"])
        self.broken("bandit")
        report = analyze_runtime_touched(self.dir)
        self.assertEqual(report.summary["metrics"]["security"]["status"], "failed")
