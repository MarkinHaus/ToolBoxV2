"""The calls without a screen: `tb`, `tb status`, `tb help`, unknown and gone names, the tools (specs.md §1, §7; A1, A7, D4)."""
import json
import re
import sys
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import REPO

from ._terminal import CLICase, package_copy

BANNER = re.compile(r"PID|Starting .* as|\bID ->")


class StatusTest(CLICase):

    def test_json(self):
        p = self.home.tb("status", "--json")
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        self.assertEqual(1, len(p.stdout.splitlines()), p.stdout)
        s = json.loads(p.stdout)
        self.assertLessEqual({"version", "device", "profile", "admin", "services", "errors", "jobs"}, set(s))
        self.assertEqual("server", s["profile"])
        self.assertEqual({"running": 0, "expected": 0}, s["services"])
        self.assertEqual((0, 0), (s["errors"], s["jobs"]))

    def test_text_and_without_terminal(self):
        p, bare = self.home.tb("status"), self.home.tb()
        for q in (p, bare):
            self.assertEqual(0, q.returncode, q.stderr[-1500:])
            for word in ("ToolBox", "Server", "Dienste", "Fehler"):
                self.assertIn(word, q.stdout)
            self.assertLess(len(q.stdout.splitlines()), 25)

    def test_counts_errors_and_running_jobs(self):
        self.home.python("""
from toolboxv2 import tb_logger
tb_logger.start()
tb_logger.get_logger().error("Ofen kalt")
tb_logger.flush(5)
from toolboxv2.tb_core.localCLI import jobs
jobs.start(["-c", "Probe", "slow", "--kwargs", "path=/dev/null", "seconds=60"])
out(1)""")
        s = json.loads(self.home.tb("status", "--json").stdout)
        self.assertEqual(1, s["jobs"])
        self.assertGreaterEqual(s["errors"], 1)

    def test_a_service_that_should_run_is_counted(self):
        """Only services with autostart and running ones count: a stopped one is 0 of 1, not 0 of 12."""
        self.home.python("""
from toolboxv2.utils.clis.service_manager import ServiceManager
ServiceManager().configure_service("workers", auto_start=True)
out(1)""")
        self.assertEqual({"running": 0, "expected": 1}, json.loads(self.home.tb("status", "--json").stdout)["services"])


class NamesTest(CLICase):

    def test_help_knows_every_command(self):
        """A1: read from the CLI, not from a second list."""
        p = self.home.tb("help")
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        got = self.home.python("import toolboxv2.__main__ as c\nout([k for k in c.RUNNER_KEYS if k != '!'])")
        self.assertEqual([], [n for n in got if not re.search(rf"(^|\s){re.escape(n)}(\s|$)", p.stdout, re.M)])
        self.assertNotRegex(p.stdout, BANNER)

    def test_every_key_has_a_runner(self):
        got = self.home.python("""
import toolboxv2.__main__ as c
have = c.runner_setup()
out([k for k in c.RUNNER_KEYS if k != "!" and not callable(have.get(k))])""")
        self.assertEqual([], got)

    def test_unknown_names_the_nearest(self):
        p = self.home.tb("worker")
        self.assertEqual(1, p.returncode)
        self.assertIn("workers", p.stdout + p.stderr)

    def test_a_function_may_be_called_like_a_command(self):
        """B16: `Probe.login` is not `tb login`."""
        p = self.home.tb("-c", "Probe", "login", "--kwargs", "user=ada", "password=x")
        self.assertEqual(0, p.returncode, p.stderr[-800:])
        self.assertIn("hallo ada", p.stdout)

    def test_gone(self):
        for name in ("default", "event"):
            with self.subTest(name):
                p = self.home.tb(name)
                self.assertEqual(1, p.returncode)
                self.assertNotIn("Traceback", p.stderr)

    def test_the_old_files_and_lists_are_gone(self):
        for f in ("first_run", "local_cli", "user_dashboard"):
            self.assertFalse((REPO / "toolboxv2" / "utils" / "clis" / f"{f}.py").exists(), f)
        import toolboxv2.__main__ as cli
        for name in ("CATEGORIES", "run_interactive_help", "status_helper"):
            self.assertFalse(hasattr(cli, name), name)

    def test_no_start_block_without_debug(self):
        """B7."""
        self.assertNotRegex(self.home.tb("version").stdout, BANNER)
        self.assertRegex(self.home.tb("--debug", "version").stdout, BANNER)

    def test_db_without_terminal(self):
        """B6."""
        p = self.home.tb("db")
        self.assertNotIn("Traceback", p.stderr + p.stdout)
        self.assertNotEqual(0, p.returncode)
        self.assertIn("Terminal", p.stderr + p.stdout)

    def test_devices_without_one(self):
        p = self.home.tb("@")
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        self.assertIn("Gerät", p.stdout)
        self.assertNotEqual(0, self.home.tb("@web1", "status").returncode)


class ToolCallTest(CLICase):
    """D4: with a sub command the tools are what they were, output and exit code."""

    BEFORE = {"data": "toolboxv2.tb_data.cli:main", "logs": "toolboxv2.tb_logger.cli:main",
              "manifest": "toolboxv2.utils.clis.manifest_cli:cli_manifest_main"}

    def before(self, name, *argv):
        import subprocess
        module, fn = self.BEFORE[name].split(":")
        call = f"{fn}()" if name == "manifest" else f"{fn}({list(argv)!r})"
        return subprocess.run([sys.executable, "-c", f"import sys\nsys.argv = {['tb ' + name, *argv]!r}\n"
                               f"from {module} import {fn}\nsys.exit({call})"], cwd=self.home.root, env=self.home.env(),
                              stdin=subprocess.DEVNULL, capture_output=True, text=True, timeout=60)

    @staticmethod
    def seen(run):
        """Exit code and output; the database grows between two calls, so its size in bytes is left out."""
        return run.returncode, re.sub(r"(?m)^size: \d+$", "size", run.stdout)

    def test_same_output_and_exit_code(self):
        for call in ("data status", "data gibtsnicht", "data conflicts list", "data import fehlt.tar --key x",
                     "logs tail gibtsnicht", "logs show --since quatsch", "logs send on gibtsnicht",
                     "manifest get app.profile", "manifest get app.gibtsnicht", "manifest set app.profile quatsch",
                     "manifest validate"):
            name, *argv = call.split()
            with self.subTest(call):
                old, new = self.before(name, *argv), self.home.tb(name, *argv)
                self.assertEqual(self.seen(old), self.seen(new), new.stderr[-800:])

    def test_without_sub_command_and_terminal(self):
        self.assertEqual(2, self.home.tb("data").returncode)
        self.assertEqual(2, self.home.tb("logs").returncode)


class NewToolTest(CLICase):
    """D1, D2 on a copy of the package, because a tool is a file in it."""

    def setUp(self):
        super().setUp()
        self.copy = package_copy(self)
        self.tools = self.copy / "toolboxv2" / "tb_core" / "cliAdapter" / "tools"
        self.home.extra["PYTHONPATH"] = str(self.copy)

    def test_one_file_is_enough(self):
        from toolboxv2.tb_core.cliAdapter.tests.test_contract import TOOL
        (self.tools / "lager.py").write_text(TOOL.replace("{actions}", ""), encoding="utf-8")
        p = self.home.tb("lager", "zaehlen")
        self.assertEqual((3, "gezählt\n"), (p.returncode, p.stdout), p.stderr[-800:])
        self.assertIn("lager", self.home.tb("help").stdout)
        ids = self.home.python("from toolboxv2.tb_core.localUI import commands\nout([e['id'] for e in commands.entries()])")
        self.assertIn("lager zaehlen", ids)

    def test_a_broken_one_only_takes_itself_out(self):
        (self.tools / "lager.py").write_text("def kaputt(:", encoding="utf-8")
        self.assertEqual(0, self.home.tb("status").returncode)
        self.assertEqual(0, self.home.tb("logs", "status").returncode)
        p = self.home.tb("lager")
        self.assertEqual(1, p.returncode)
        self.assertIn("SyntaxError", p.stderr + p.stdout)

    def test_data_has_a_form_in_the_studio(self):
        ids = self.home.python("from toolboxv2.tb_core.localUI import commands\n"
                               "out([e['id'] for e in commands.entries() if not e['free']])")
        self.assertLessEqual({"data status", "data export", "data import", "logs tail", "manifest set"}, set(ids))


if __name__ == "__main__":
    unittest.main()
