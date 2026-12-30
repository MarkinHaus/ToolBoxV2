"""What "Beenden" ends and what it never touches (specs.md §4; A2, A3, A7, A13)."""
import os
import signal
import subprocess
import sys
import textwrap
import time
import unittest

from toolboxv2.tb_core.localCLI.tests._terminal import NO_PTY, Terminal
from toolboxv2.tb_core.localUI.tests._helpers import UI, Home, alive, wait_for

from ._env import BAR, LINUX, NAP, BarCase, TrayCase


@BAR
class EverythingTest(BarCase):

    @NO_PTY
    def test_nothing_is_left_but_the_open_cli(self):
        """A2: daemon, service, localUI, job and icon; the terminal of the person stays."""
        cli = Terminal(self, self.home.cmd(), self.home.env(), self.home.root)
        cli.until("F8", 40)
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        pids = [self.service(), self.service("daemon_nap"), self.job(), ui.proc.pid]
        daemon = subprocess.Popen(self.home.cmd("-bgr", "-m", "bg"), cwd=self.home.root, env=self.home.env(),
                                  stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(daemon.wait)
        self.addCleanup(daemon.kill)
        pids += [daemon.pid, self.start()]              # not started as a service, so no PID file names it
        time.sleep(3)
        self.assertTrue(all(map(alive, pids)), pids)
        p = self.tray("quit", "--yes")
        self.assertEqual(0, p.returncode, (p.stdout + p.stderr)[-1500:])
        for p in (ui.proc, daemon):
            p.poll()
        self.assertEqual([], [x for x in pids if alive(x)])
        self.assertEqual([cli.pid], self.own())
        self.assertFalse(cli.ended())


class LimitsTest(TrayCase):

    def quit(self):
        return self.tray("quit", "--yes")

    def test_another_tb_home_goes_on(self):
        other = Home(samples=False)
        self.addCleanup(other.close)
        other.mod("Nap", NAP)
        mine, self.home = self.home, other
        ui, service = UI(other), self.service()
        self.home = mine
        self.addCleanup(ui.stop)
        self.addCleanup(lambda: alive(service) and os.kill(service, signal.SIGKILL))
        ui.ready()
        pid = self.service()
        self.assertEqual(0, self.quit().returncode)
        self.gone(pid, 1)
        self.assertTrue(alive(service))
        self.assertIsNone(ui.proc.poll())

    def stranger(self):
        """Somebody else's process that got the number of a service that ended long ago."""
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)"])
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        f = self.pid_file("ruhe")
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(str(p.pid))
        os.utime(f, (time.time() - 3600,) * 2)
        return p, f

    def test_a_reused_number_is_not_our_process(self):
        """A3, `tb tray quit`."""
        self.service(running=False)
        p, f = self.stranger()
        self.assertEqual("stopped", self.proc("service:ruhe")["state"])
        self.assertEqual(0, self.quit().returncode)
        self.assertIsNone(p.poll())
        self.assertFalse(f.exists())

    def test_a_reused_number_for_the_services(self):
        """A3, `tb services stop`: the same check for every way."""
        self.service(running=False)
        p, f = self.stranger()
        self.home.tb("services", "stop", "ruhe")
        self.assertIsNone(p.poll())
        self.assertFalse(f.exists())

    @LINUX
    def test_one_that_does_not_answer_is_ended_hard(self):
        """Frozen, so it never sees the request."""
        pid = self.service()
        os.kill(pid, signal.SIGSTOP)
        started = time.monotonic()
        self.assertEqual(0, self.quit().returncode)
        self.assertFalse(alive(pid))
        self.assertLess(time.monotonic() - started, 30)

    def test_a_job_needs_the_yes(self):
        """A7, A8: without a terminal nothing is asked and nothing is changed."""
        service, job = self.service(), self.job()
        p = self.tray("quit")
        self.assertNotEqual(0, p.returncode)
        self.assertIn("--yes", p.stderr)
        time.sleep(2)
        self.assertTrue(alive(service) and alive(job))
        self.assertEqual(0, self.quit().returncode)
        self.assertFalse(alive(service) or alive(job))


@BAR
class LeftoverTest(BarCase):

    def test_what_comes_back_is_named_and_the_icon_stays(self):
        """A13: a guard of the person's own starts the service again and again."""
        self.service(running=False)
        guard = self.home.root / "guard.py"
        guard.write_text(textwrap.dedent(f"""
            import subprocess, sys, time
            from pathlib import Path
            f = Path({str(self.pid_file("ruhe"))!r})
            f.parent.mkdir(parents=True, exist_ok=True)
            while True:
                p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(300)"])
                f.write_text(str(p.pid))
                while p.poll() is None:
                    f.exists() or f.write_text(str(p.pid))
                    time.sleep(0.02)
            """))
        env = {**self.home.env(), "TB_HOME": ""}
        p = subprocess.Popen([sys.executable, guard], env=env, start_new_session=True)
        self.addCleanup(p.wait)
        self.addCleanup(lambda: os.killpg(p.pid, signal.SIGKILL))
        wait_for(self.pid_file("ruhe").exists, 10, "the guard runs")
        icon = self.start()
        done = self.tray("quit", "--yes")
        self.assertEqual(1, done.returncode)
        self.assertIn("ruhe", done.stderr)
        self.assertTrue(alive(icon))
        self.bar.until(lambda: any("ruhe" in n for n in self.bar.notes), 5, "the person is told")


if __name__ == "__main__":
    unittest.main()
