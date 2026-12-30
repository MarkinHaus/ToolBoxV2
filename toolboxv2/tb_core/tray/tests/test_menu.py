"""The menu as a person sees and clicks it (specs.md §2; A1, A7, A15)."""
import time
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import REPO, alive, wait_for

from ._env import BAR, BarCase, later


@BAR
class MenuTest(BarCase):

    def test_order_and_only_one_way_to_end(self):
        self.start()
        labels = self.bar.labels()
        self.assertTrue(labels[0].startswith("ToolBox"), labels)
        self.assertLess(labels.index("ToolBox öffnen"), labels.index("Terminal öffnen"))
        self.assertEqual("Beenden", labels[-1])
        self.assertEqual([], [x for x in labels if "toppen" in x])
        self.assertNotIn("App", labels)                 # not installed

    def test_icon_is_the_favicon(self):
        from PIL import Image
        self.start()
        with Image.open(REPO / "toolboxv2/tb_core/localUI/static/favicon.ico") as ico:
            sizes = {}
            for size in ico.info["sizes"]:
                r, g, b, a = ico.ico.getimage(size).convert("RGBA").split()
                sizes[size] = Image.merge("RGBA", (a, r, g, b)).tobytes()
        pictures = self.bar.picture()
        self.assertTrue(pictures)
        for w, h, data in pictures:
            self.assertEqual(sizes[w, h], data, (w, h))

    def test_stop_and_start_a_service(self):
        """A1: a real process ends, and the menu says so within 4 s."""
        pid = self.service()
        self.start()
        self.bar.until(lambda: self.bar.find("Prozesse", "● ruhe"), 4, "running service in the menu")
        self.bar.click("Prozesse", "ruhe", "Stoppen")
        self.gone(pid, 12)
        self.bar.until(lambda: self.bar.find("Prozesse", "○ ruhe"), 4, "stopped service in the menu")
        self.assertEqual(["Starten"], self.bar.labels("Prozesse", "ruhe")[:1])
        self.bar.click("Prozesse", "ruhe", "Starten")
        self.bar.until(lambda: self.bar.find("Prozesse", "● ruhe"), 15, "service runs again")

    def test_a_change_from_outside_arrives_by_itself(self):
        import psutil
        pid = self.service()
        self.start()
        self.bar.until(lambda: self.bar.find("Prozesse", "● ruhe"), 4, "running service in the menu")
        psutil.Process(pid).kill()
        self.bar.until(lambda: self.bar.find("Prozesse", "○ ruhe"), 4, "the end is seen")

    def test_failed_start_is_told(self):
        self.home.python("""
from toolboxv2.utils.clis.service_manager import ServiceManager
ServiceManager().configure_service("kaputt", auto_start=True, custom=True, args=["logs", "tail", "gibtsnicht"])
out(1)""")
        self.start()
        self.bar.click("Prozesse", "kaputt", "Starten")
        self.bar.until(lambda: any("kaputt" in n for n in self.bar.notes), 20, "a message with the reason")
        self.assertIn("gibtsnicht", " ".join(self.bar.notes))

    def test_terminal_and_log(self):
        out = self.home.root / "terminal.txt"
        self.program("x-terminal-emulator", f'#!/bin/sh\necho "$@" >> "{out}"\n')
        self.service()
        self.start()
        self.bar.click("Terminal öffnen")
        wait_for(out.exists, 15, "terminal opens")
        self.bar.click("Prozesse", "ruhe", "Log")
        wait_for(lambda: len(out.read_text().splitlines()) == 2, 15, "log opens")
        self.assertIn("ruhe", out.read_text().splitlines()[1])

    def test_open_starts_localui_in_the_browser(self):
        self.start()
        self.bar.click("ToolBox öffnen")
        wait_for(self.home.opened, 60, "browser opens")
        self.assertIn("127.0.0.1", self.home.opened()[0])
        self.assertEqual("running", self.proc("localui")["state"])

    def test_english(self):
        self.manifest(app={"profile": "developer", "language": "en"})
        self.start()
        self.assertEqual("Quit", self.bar.labels()[-1])


@BAR
class JobsTest(BarCase):

    def test_quit_asks_while_a_job_runs(self):
        """A7: the entry only opens; the line in it ends everything."""
        service, job, icon = self.service(), self.job(), self.start()
        ask = self.bar.until(lambda: self.bar.labels("Beenden"), 4, "the question")
        self.assertEqual(1, len(ask))
        self.assertIn("1 Auftrag", ask[0])
        self.assertTrue(alive(service) and alive(job))
        self.bar.click("Beenden", ask[0])
        for pid in (service, job, icon):
            self.gone(pid)

    def test_quit_without_a_job(self):
        service, icon = self.service(), self.start()
        self.assertEqual([], self.bar.labels("Beenden"))
        self.bar.click("Beenden")
        self.gone(service)
        self.gone(icon)

    def test_stop_a_job(self):
        job = self.job()
        self.start()
        self.bar.until(lambda: self.bar.labels("Aufträge"), 4, "job in the menu")
        self.bar.click("Aufträge", "Nap rest", "Stoppen")
        self.gone(job)

    def test_notice_when_a_long_job_ends(self):
        self.start()
        self.job("short")
        self.bar.until(lambda: any("Nap short" in n for n in self.bar.notes), 40, "a message")
        self.service()                                  # the menu is made anew, the message is not
        self.bar.until(lambda: self.bar.find("Prozesse", "● ruhe"), 5, "next change")
        self.assertEqual(1, len(self.bar.notes))


@BAR
class IdleTest(BarCase):
    """A17: the icon is there all day."""

    SECONDS = 20

    def test_memory_cpu_and_no_child(self):
        import psutil
        self.service()
        p = psutil.Process(self.start())
        self.bar.until(lambda: self.bar.find("Prozesse", "● ruhe"), 4, "menu is complete")
        time.sleep(3)
        a = p.cpu_times()
        time.sleep(self.SECONDS)
        b = p.cpu_times()
        self.assertLessEqual(p.memory_full_info().pss / 2**20, 35)
        self.assertLessEqual((b.user + b.system - a.user - a.system) / self.SECONDS, 0.003)
        self.assertEqual((a.children_user, a.children_system), (b.children_user, b.children_system))
        self.assertEqual([], p.children())


if __name__ == "__main__":
    unittest.main()
