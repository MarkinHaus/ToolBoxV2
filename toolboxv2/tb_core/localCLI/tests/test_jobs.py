"""Background jobs (specs.md §3; A4-A6, D8). Every step runs in a process of its own, like a CLI that was closed."""
import os
import shutil
import signal
import stat
import sys
import time
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import alive, wait_for

from ._terminal import CLICase

NOISE = '''
"""Writes a lot."""
import subprocess, sys, time
from toolboxv2 import get_app
Name = "Noise"
version = "0.0.1"
export = get_app("Noise.Export").tb


@export(mod_name=Name, version=version)
def flood(mb: int = 7) -> str:
    """Many lines."""
    for i in range(int(mb) * 1000):
        print(f"{i:06} " + "x" * 993)
    print("LETZTE-ZEILE")
    return "ok"


@export(mod_name=Name, version=version)
def family(path: str) -> str:
    """Starts a child that does not want to end, and waits."""
    p = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(15, 1); time.sleep(300)"])
    open(path, "w").write(str(p.pid))
    time.sleep(300)
    return "ok"


@export(mod_name=Name, version=version)
def echo(password: str) -> str:
    """Repeats what it should not."""
    print("ich sage " + password)
    return password


@export(mod_name=Name, version=version)
def ask() -> str:
    """Wants an answer."""
    return "Antwort " + input("Name? ")
'''


class JobsCase(CLICase):
    PROFILE = "local"

    def setUp(self):
        super().setUp()
        self.home.mod("Noise", NOISE)
        self.folder = self.home.path / ".info" / "jobs"

    def start(self, *argv, shown=None):
        return self.home.python(f"from toolboxv2.tb_core.localCLI import jobs\n"
                                f"out(jobs.start({list(map(str, argv))!r}, {shown!r}))")

    def call(self, code):
        return self.home.python("from toolboxv2.tb_core.localCLI import jobs\n" + code)

    def output(self, id):
        return self.call(f"out(jobs.output({id!r}))")


class JobsTest(JobsCase):

    def test_runs_on_without_the_cli_that_started_it(self):
        """A4: the starting process has ended before the job has."""
        mark = self.home.root / "mark"
        id = self.start("-c", "Probe", "slow", "--kwargs", f"path={mark}", "seconds=3")
        self.assertEqual("running", self.job(id)["status"])
        self.assertFalse(mark.exists())
        job = self.finished(id)
        self.assertEqual(("ok", 0), (job["status"], job["code"]))
        self.assertGreaterEqual(job["seconds"], 3)
        self.assertEqual("fertig", mark.read_text())

    def test_starting_does_not_wait(self):
        """Measured inside one process: the start itself, without the start of Python."""
        self.assertLess(self.call("""
import time
t = time.monotonic()
jobs.start(["-c", "Probe", "slow", "--kwargs", "path=/dev/null", "seconds=20"])
out(time.monotonic() - t)"""), 0.5)

    def test_exit_code_and_output_of_a_failure(self):
        id = self.start("logs", "tail", "gibtsnicht")
        job = self.finished(id)
        self.assertEqual(("error", 2), (job["status"], job["code"]))
        self.assertIn("invalid choice", self.output(id))
        self.assertTrue(job["last"])
        self.assertIn("tb logs tail gibtsnicht", job["line"])

    def test_output_is_there_while_it_runs(self):
        id = self.start("-c", "Noise", "family", "--kwargs", f"path={self.home.root / 'child'}")
        wait_for((self.home.root / "child").exists, 60, "child runs")
        self.assertEqual("running", self.job(id)["status"])
        self.assertIsInstance(self.output(id), str)

    def test_several_at_once(self):
        ids = [self.start("logs", "status") for _ in range(4)]
        self.assertEqual(4, len(set(ids)))
        self.assertEqual(["ok"] * 4, [self.finished(i)["status"] for i in ids])
        self.assertEqual(list(reversed(ids)), [j["id"] for j in self.jobs()])

    def test_stop_ends_the_whole_family(self):
        """A5, first half."""
        child = self.home.root / "child"
        id = self.start("-c", "Noise", "family", "--kwargs", f"path={child}")
        wait_for(lambda: child.exists() and child.read_text(), 60, "child runs")
        pid = int(child.read_text())
        self.assertTrue(alive(pid))
        self.call(f"jobs.stop({id!r})\nout(1)")
        wait_for(lambda: not alive(pid), 15, "child ends")
        self.assertEqual("stopped", self.finished(id)["status"])

    @unittest.skipIf(sys.platform == "win32", "process groups")
    def test_a_foreign_process_is_never_ended(self):
        """A5, second half: the number of the job now belongs to somebody else."""
        import subprocess
        other = subprocess.Popen(["sleep", "120"], start_new_session=True)
        self.addCleanup(other.wait)
        self.addCleanup(other.kill)
        id = self.start("-c", "Probe", "slow", "--kwargs", "path=/dev/null", "seconds=120")
        pid = self.job(id)["pid"]
        os.killpg(pid, signal.SIGKILL)
        wait_for(lambda: not alive(pid), 10, "job is gone")
        changed = 0
        for f in (self.folder / id).iterdir():
            text = f.read_text(errors="replace")
            if str(pid) in text:
                f.write_text(text.replace(str(pid), str(other.pid)))
                changed += 1
        self.assertTrue(changed, "the job does not remember its process")
        self.assertEqual("lost", self.job(id)["status"])
        self.call(f"""
try:
    jobs.stop({id!r})
except Exception as e:
    print(e)
out(1)""")
        time.sleep(1)
        self.assertIsNone(other.poll())

    @unittest.skipIf(sys.platform == "win32", "process groups")
    def test_a_vanished_process_is_not_running(self):
        id = self.start("-c", "Probe", "slow", "--kwargs", "path=/dev/null", "seconds=120")
        os.killpg(self.job(id)["pid"], signal.SIGKILL)
        self.assertEqual("lost", self.finished(id, 10)["status"])

    def test_a_question_does_not_hang(self):
        job = self.finished(self.start("-c", "Noise", "ask"))
        self.assertNotEqual("running", job["status"])
        self.assertTrue(job["asked"], "the CLI has to know that this command wants the terminal")
        self.assertFalse(self.finished(self.start("logs", "status"))["asked"])


class KeepTest(JobsCase):

    def test_secrets_are_nowhere(self):
        """A6: neither in the folder of the job nor in what the CLI shows."""
        id = self.start("-c", "Probe", "login", "--kwargs", "user=ada", "password=geheim-4711",
                        shown=["-c", "Probe", "login", "--kwargs", "user=ada", "password=•••"])
        job = self.finished(id)
        self.assertEqual("ok", job["status"], self.output(id))
        self.assertIn("password=•••", job["line"])
        self.assertNotIn("geheim-4711", str(job))
        for f in self.home.path.rglob("*"):
            if f.is_file():
                self.assertNotIn(b"geheim-4711", f.read_bytes(), f)

    def test_a_secret_that_the_command_prints_is_hidden_too(self):
        """A usage error repeats its arguments, and so do some functions."""
        id = self.start("-c", "Noise", "echo", "--kwargs", "password=geheim-4711",
                        shown=["-c", "Noise", "echo", "--kwargs", "password=•••"])
        self.assertEqual("ok", self.finished(id)["status"])
        self.assertIn("ich sage •••", self.output(id))
        for f in (self.folder / id).iterdir():
            self.assertNotIn(b"geheim-4711", f.read_bytes(), f)

    def test_commands_that_print_a_secret_are_refused(self):
        """D8: the last check sits where the job starts, not in the menu."""
        got = self.call("""
from toolboxv2.tb_core.cliAdapter import ToolError
res = []
for argv in (["data", "export", "x.tar"], ["session", "generate-secret"], ["user", "rotate-minio"], ["manifest", "show"]):
    try:
        res.append(jobs.start(argv))
    except ToolError as e:
        res.append("refused")
out(res)""")
        self.assertEqual(["refused"] * 4, got)
        self.assertEqual([], self.jobs())

    @unittest.skipIf(sys.platform == "win32", "file rights of POSIX")
    def test_only_the_user_can_read_it(self):
        self.finished(self.start("logs", "status"))
        for p in (self.folder, *self.folder.rglob("*")):
            self.assertEqual(0, stat.S_IMODE(p.stat().st_mode) & 0o077, p)

    def test_output_is_limited(self):
        id = self.start("-c", "Noise", "flood")
        self.assertEqual("ok", self.finished(id)["status"])
        size = sum(f.stat().st_size for f in (self.folder / id).iterdir())
        self.assertLess(size, 5_300_000)
        self.assertGreater(size, 1_000_000)
        self.assertIn("gekürzt", self.output(id))

    def test_only_the_last_fifty_stay(self):
        first = self.start("logs", "status")
        self.finished(first)
        running = self.start("-c", "Probe", "slow", "--kwargs", "path=/dev/null", "seconds=60")
        for i in range(60):                             # finished ones, newer than both
            shutil.copytree(self.folder / first, self.folder / f"{int(time.time() * 1000) + i:013d}-abcdef")
        time.sleep(0.1)
        last = self.start("logs", "status")
        self.finished(last)
        ids = [j["id"] for j in self.jobs()]
        self.assertLessEqual(len(ids), 51)
        self.assertGreaterEqual(len(ids), 50)
        self.assertNotIn(first, ids)
        self.assertIn(last, ids)
        self.assertIn(running, ids)                     # the oldest one, but it still runs

    def test_failure_is_logged_success_is_not(self):
        """§3 "Fehlgeschlagen", B14."""
        from_log = "from toolboxv2.tb_core.localUI import hub\nout([e['text'] for e in hub.errors()])"
        self.finished(self.start("logs", "status"))
        self.assertFalse([t for t in self.home.python(from_log) if "logs status" in t])
        self.finished(self.start("logs", "tail", "gibtsnicht"))
        wait_for(lambda: [t for t in self.home.python(from_log) if "logs tail" in t], 15, "failure is in the log")

    def test_damaged_folder_does_not_hide_the_others(self):
        id = self.start("logs", "status")
        self.finished(id)
        (self.folder / "0000000000001-abcdef").mkdir()
        (self.folder / "muell").write_text("x")
        self.assertIn(id, [j["id"] for j in self.jobs()])


if __name__ == "__main__":
    unittest.main()
