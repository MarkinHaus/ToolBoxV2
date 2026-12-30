"""When the icon starts, and that there is only ever one (specs.md §3; A4, A5, A6)."""
import os
import signal
import subprocess
import unittest

from toolboxv2.tb_core.localCLI.tests._terminal import NO_PTY, Terminal
from toolboxv2.tb_core.localUI.tests._helpers import UI, alive, wait_for

from ._env import BAR, Bar, BarCase, TrayCase, later


@BAR
class OnlyOneTest(BarCase):

    def test_ten_starts_give_one_icon(self):
        runs = [subprocess.Popen(self.home.cmd("tray", "start"), cwd=self.home.root, env=self.home.env(),
                                 stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
                for _ in range(10)]
        self.assertEqual([0] * 10, [p.wait(90) for p in runs])
        self.bar.icon()
        self.assertEqual(1, len(later(3, self.bar.icons)))

    def test_ten_at_the_same_moment(self):
        """`ensure()`, as CLI, localUI and daemon call it."""
        self.home.python("""
import threading
from toolboxv2.tb_core import tray
tray.why_not()
gate = threading.Barrier(10)
all = [threading.Thread(target=lambda: (gate.wait(), tray.ensure())) for _ in range(10)]
[t.start() for t in all]
[t.join() for t in all]
out(1)""")
        self.bar.icon()
        self.assertEqual(1, len(later(4, self.bar.icons)))

    def test_after_a_crash_it_starts_again(self):
        """The lock falls with the process, nothing has to be cleaned up."""
        import psutil
        first = self.start()
        psutil.Process(first).kill()
        wait_for(lambda: not self.bar.icons(), 10, "the icon is gone")
        second = self.start()
        self.assertNotEqual(first, second)
        self.assertEqual(1, len(self.bar.icons()))

    def test_stop_ends_only_the_icon(self):
        pid = self.service()
        icon = self.start()
        self.assertEqual(0, self.tray("stop").returncode)
        self.gone(icon, 10, "icon")
        self.assertTrue(alive(pid))


@BAR
class StartersTest(BarCase):

    def cli(self):
        t = Terminal(self, self.home.cmd(), self.home.env(), self.home.root)
        t.until("F8", 40)
        return t

    @NO_PTY
    def test_cli_starts_it_and_it_outlives_the_cli(self):
        """A process of its own, no thread of the CLI."""
        t = self.cli()
        self.bar.icon()
        os.killpg(t.pid, signal.SIGKILL)                # everything that hangs on this terminal
        self.assertEqual(1, len(later(3, self.bar.icons)))

    def test_localui_starts_it(self):
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        self.bar.icon()
        self.assertNotEqual(ui.proc.pid, self.status()["icon"]["pid"])

    def test_services_start_it(self):
        """The way after the login: `tb --sm`."""
        self.assertEqual(0, self.tray("autostart", "on").returncode)
        self.home.tb("--sm")
        self.bar.icon()

    @NO_PTY
    def test_switched_off_nobody_starts_it(self):
        self.tray("autostart", "on")
        self.manifest(tray={"enabled": False})
        self.home.tb("--sm")
        self.cli()
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        self.assertEqual([], later(6, self.bar.icons))
        p = self.tray("start")
        self.assertEqual(1, p.returncode)
        self.assertIn("tray.enabled", p.stderr)

    def test_switched_off_a_running_one_closes(self):
        pid, icon = self.service(), self.start()
        self.manifest(tray={"enabled": False})
        self.gone(icon, 10, "icon")
        self.assertTrue(alive(pid))
        self.assertEqual("running", self.proc("service:ruhe")["state"])     # looking and stopping still work


class NoIconTest(TrayCase):
    """No icon, but a reason, and everything else goes on."""

    def refused(self, word, **env):
        p = self.tray("start", **env)
        self.assertEqual(1, p.returncode, p.stdout[-800:])
        self.assertIn(word, p.stderr)
        self.assertNotIn("Traceback", p.stderr)
        icon = self.status(**env)["icon"]
        self.assertFalse(icon["running"])
        self.assertIn(word, icon["reason"])

    @BAR
    def test_over_ssh(self):
        self.refused("SSH", **{**Bar(self).env, "SSH_CONNECTION": "10.0.0.1 1 10.0.0.2 22"})

    @BAR
    def test_on_a_server(self):
        self.PROFILE = "server"
        self.manifest()
        self.refused("Server", **Bar(self).env)

    def test_without_a_desktop(self):
        self.refused("Desktop", DBUS_SESSION_BUS_ADDRESS="", SSH_CONNECTION="", SSH_TTY="")

    @BAR
    def test_desktop_without_a_bar_points_to_the_cli(self):
        """Plain GNOME."""
        self.refused("tb tray", **Bar(self, icons=False).env)


if __name__ == "__main__":
    unittest.main()
