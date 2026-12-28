"""When the tray starts and what its menu says (specs.md §5; A12). A real icon needs a desktop: by hand (OODA 5)."""
import os
import sys
import types
import unittest
from unittest import mock

from toolboxv2.utils.extras import fallback_tray as tray

from ._terminal import NO_PTY, CLICase


class Item:
    def __init__(self, text, action=None, enabled=True, **_):
        self.text, self.action, self.enabled = text, action, enabled


class Menu:
    SEPARATOR = Item("---")

    def __init__(self, *items):
        self.items = items


class WantedTest(unittest.TestCase):
    """`wanted(profile)`: may this CLI start a tray? pystray is the desktop library, replaced at its import."""

    def wanted(self, profile="developer", installed=True, running=False, autostart=None, **env):
        clean = {k: v for k, v in os.environ.items()
                 if k not in ("DISPLAY", "WAYLAND_DISPLAY", "SSH_CONNECTION", "SSH_TTY", "SSH_CLIENT")}
        module = types.ModuleType("pystray") if installed else None
        with mock.patch.dict(os.environ, {**clean, **env}, clear=True), \
                mock.patch.dict(sys.modules, {"pystray": module}):
            return tray.wanted(profile, running=running, autostart=autostart)

    @unittest.skipUnless(sys.platform.startswith("linux"), "DISPLAY decides only on Linux")
    def test_only_on_a_desktop(self):
        self.assertTrue(self.wanted(DISPLAY=":0"))
        self.assertTrue(self.wanted(WAYLAND_DISPLAY="wayland-0"))
        self.assertFalse(self.wanted())

    def test_never(self):
        desk = {"DISPLAY": ":0"}
        self.assertFalse(self.wanted("server", **desk))
        self.assertFalse(self.wanted(SSH_CONNECTION="a 1 b 2", **desk))
        self.assertFalse(self.wanted(installed=False, **desk))
        self.assertFalse(self.wanted(running=True, **desk))
        self.assertFalse(self.wanted(autostart=False, **desk))


class MenuTest(unittest.TestCase):

    def items(self, jobs):
        module = types.ModuleType("pystray")
        module.MenuItem, module.Menu = Item, Menu
        from toolboxv2.tb_core.localCLI import jobs as J
        with mock.patch.dict(sys.modules, {"pystray": module}), mock.patch.object(J, "all", return_value=jobs), \
                mock.patch.object(tray, "fetch_tray_state", return_value=None):
            return list(tray.build_menu_items(types.SimpleNamespace(daemon_app=None)))

    def test_terminal_and_jobs(self):
        rows = self.items([{"id": "2", "line": "tb build all", "status": "running", "seconds": 42},
                           {"id": "1", "line": "tb logs status", "status": "ok", "seconds": 1}])
        self.assertIn("Terminal öffnen", [i.text for i in rows])
        jobs = next(i for i in rows if i.text.startswith("Aufträge"))
        self.assertIn("1", jobs.text)
        text = " ".join(i.text for i in jobs.action.items)
        self.assertIn("build all", text)
        self.assertIn("logs status", text)

    def test_notice_for_long_jobs_once(self):
        """`job_notices(jobs, known)`: texts for jobs that ended since the last look and took more than 10 s."""
        def job(id, status, seconds):
            return {"id": id, "line": f"tb {id}", "status": status, "seconds": seconds}
        known = {}
        self.assertEqual([], tray.job_notices([job("alt", "ok", 99)], known))      # ended before the tray started
        self.assertEqual([], tray.job_notices([job("a", "running", 5), job("b", "running", 5)], known))
        got = tray.job_notices([job("a", "ok", 12), job("b", "ok", 6)], known)
        self.assertEqual(1, len(got))
        self.assertIn("tb a", got[0])
        self.assertEqual([], tray.job_notices([job("a", "ok", 12), job("b", "ok", 6)], known))
        tray.job_notices([job("c", "running", 1)], known)
        self.assertIn("fehlgeschlagen", tray.job_notices([job("c", "error", 30)], known)[0])

    def test_terminal_command_is_visible(self):
        """B10: a terminal program with the command in it, not a hidden process."""
        with mock.patch("shutil.which", side_effect=lambda n: "/usr/bin/" + n if n == "xterm" else None):
            if sys.platform.startswith("linux"):
                argv = tray.terminal_command(["tb", "workers", "live"])
                self.assertEqual("/usr/bin/xterm", argv[0])
                self.assertEqual(["tb", "workers", "live"], argv[-3:])
        with mock.patch("shutil.which", return_value=None):
            if sys.platform.startswith("linux"):
                self.assertIsNone(tray.terminal_command(["tb"]))


@NO_PTY
class NoTrayTest(CLICase):
    """A12 with the real program: on a server and over SSH there is no tray afterwards."""

    PROFILE = "developer"

    def test_none_over_ssh_and_on_a_server(self):
        for profile, env in (("server", {"DISPLAY": ":0"}), ("developer", {"DISPLAY": ":0", "SSH_CONNECTION": "a 1 b 2"})):
            with self.subTest(profile):
                self.profile(profile)
                t = self.open(**env)
                t.settle(1)
                t.kill()
                self.assertFalse(list((self.home.path / ".info" / "pids").glob("tray*")))


if __name__ == "__main__":
    unittest.main()
