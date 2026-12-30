"""`tb tray` for servers and terminals (specs.md §5, §3 autostart; A8, A9, A10)."""
import unittest

from toolboxv2.tb_core.localCLI.tests._terminal import ENTER, NO_PTY, Terminal, marked
from toolboxv2.tb_core.localUI.tests._helpers import alive, wait_for

from ._env import LINUX, TrayCase, later


class CommandTest(TrayCase):

    PROFILE = "server"

    def test_status_as_one_json_line(self):
        pid, job = self.service(), self.job()
        s = self.status()
        row = next(p for p in s["processes"] if p["id"] == "service:ruhe")
        self.assertEqual(("service", "running", pid, True), (row["kind"], row["state"], row["pid"], row["can_stop"]))
        self.assertGreater(row["since"], 1.7e9)
        self.assertIn(job, [p["pid"] for p in s["processes"] if p["kind"] == "job"])
        self.assertFalse(s["icon"]["running"])

    def test_status_for_people(self):
        self.service()
        p = self.tray("status")
        self.assertEqual(0, p.returncode)
        self.assertIn("ruhe", p.stdout)
        self.assertNotIn("Traceback", p.stderr)

    def test_without_a_terminal_it_is_the_status(self):
        self.service()
        p = self.tray()
        self.assertEqual(0, p.returncode)
        self.assertIn("ruhe", p.stdout)

    def test_one_process(self):
        first = self.service()
        self.assertEqual(0, self.tray("proc", "restart", "ruhe").returncode)
        self.assertFalse(alive(first))
        second = self.proc("service:ruhe")["pid"]
        self.assertTrue(alive(second))
        self.assertEqual(0, self.tray("proc", "stop", "ruhe").returncode)
        self.assertFalse(alive(second))
        self.assertEqual(0, self.tray("proc", "start", "ruhe").returncode)
        self.assertEqual("running", self.proc("service:ruhe")["state"])

    def test_exit_codes(self):
        p = self.tray("proc", "stop", "gibtsnicht")
        self.assertEqual(1, p.returncode)
        self.assertIn("gibtsnicht", p.stderr)
        self.assertEqual(2, self.tray("proc", "tanzen", "ruhe").returncode)
        self.assertEqual(2, self.tray("gibtsnicht").returncode)

    def test_quit_on_a_server_needs_the_yes(self):
        """It would take the website down."""
        pid = self.service()
        p = self.tray("quit")
        self.assertNotEqual(0, p.returncode)
        self.assertIn("--yes", p.stderr)
        self.assertTrue(alive(pid))

    def test_listed_in_the_help(self):
        self.assertIn("tray", self.home.tb("help").stdout)


@LINUX
class AutostartTest(TrayCase):
    """A10. Windows and macOS: test_windows.py and by hand (phase 9)."""

    def entries(self):
        folder = self.home.root / "xdg" / "c" / "autostart"
        return {f.name: f.read_text(encoding="utf-8") for f in folder.glob("*")} if folder.exists() else {}

    def services(self):
        return self.home.python("from toolboxv2.utils.clis.service_manager import ServiceManager\n"
                                "out(ServiceManager().get_auto_start_services())")

    def test_on_and_off_leave_others_alone(self):
        folder = self.home.root / "xdg" / "c" / "autostart"
        folder.mkdir(parents=True)
        (folder / "musik.desktop").write_text("[Desktop Entry]\nExec=musik\n")
        for _ in range(2):                                      # twice is the same as once
            self.assertEqual(0, self.tray("autostart", "on").returncode)
        new = {k: v for k, v in self.entries().items() if k != "musik.desktop"}
        self.assertEqual(1, len(new))
        line = next(x for x in next(iter(new.values())).splitlines() if x.startswith("Exec="))
        self.assertIn("--sm", line)
        self.assertIn(str(self.home.path), next(iter(new.values())))        # the login shell knows no TB_HOME
        self.assertIn("tray", self.services())
        self.assertEqual(0, self.tray("autostart", "off").returncode)
        self.assertEqual({"musik.desktop": "[Desktop Entry]\nExec=musik\n"}, self.entries())
        self.assertNotIn("tray", self.services())

    def test_nothing_is_entered_unasked(self):
        self.status()
        self.home.tb("--sm")
        self.assertEqual({}, self.entries())


@NO_PTY
class PageTest(TrayCase):
    """A9: the page in localCLI, in a real terminal."""

    PROFILE = "server"

    def page(self):
        t = Terminal(self, self.home.cmd("tray"), self.home.env(), self.home.root)
        t.until(marked("ruhe"), 40)                     # the only line, so no search is needed
        t.settle()
        return t

    def test_stop_start_restart_log(self):
        first = self.service()
        t = self.page()
        t.press("s")
        self.gone(first)
        t.until(lambda s: "steht" in t.line("ruhe") and "gestoppt" in s, 15)
        t.press("s")
        t.until(lambda s: "läuft" in t.line("ruhe") and "gestartet" in s, 25)
        second = self.proc("service:ruhe")["pid"]
        t.press("r")
        self.gone(second)
        wait_for(lambda: (self.proc("service:ruhe") or {}).get("state") == "running", 20, "runs again")
        t.until("neu gestartet", 20)
        t.press("l")
        t.until(lambda s: "Log" in s, 15)

    def test_quit_needs_an_admin(self):
        pid = self.service()
        t = self.page()
        t.press("q")
        t.until("Admin", 15)
        self.assertTrue(alive(pid))

    def test_quit_has_to_be_typed(self):
        self.assertEqual(0, self.home.tb("login").returncode)
        pid = self.service()
        t = self.page()
        t.press("q")
        t.until("beenden", 15)
        t.press("ja" + ENTER)
        self.assertTrue(later(5, lambda: alive(pid)))
        t.settle()
        t.press("\x7f" * 5 + "beenden" + ENTER)
        self.gone(pid)
        t.settle()
        self.assertFalse(t.ended())


if __name__ == "__main__":
    unittest.main()
