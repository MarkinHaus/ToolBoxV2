"""Ways that phase 6 found (md/P7_bericht.md): Quit through localUI, the packed app, an uninstalled ToolBox, a lock
that is only being looked at. Everything here is real but the packing itself (test_the_packed_app).
"""
import json
import os
import shlex
import shutil
import signal
import subprocess
import sys
import time
import unittest
from unittest import mock

import psutil

from toolboxv2.tb_core.localUI.tests._helpers import UI, alive, free_port, wait_for

from ._env import BAR, LINUX, BarCase, TrayCase, later


class QuitThroughLocalUITest(TrayCase):

    def test_the_clicked_process_ends_too(self):
        """The click runs in localUI, which is ended itself: somebody else has to finish the job."""
        service, job, ui = self.service(), self.job(), UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        status, got = ui.http("POST", "/tray/command", {"command": "menu", "args": {"id": "quit:force"}})
        self.assertEqual((200, True), (status, got.get("ok")), got)
        wait_for(lambda: not self.own(), 40, "nothing is left")
        self.assertFalse(alive(service) or alive(job))


class OverviewTest(TrayCase):
    """What the page and `tb tray status` list (specs.md §5)."""

    def rows(self):
        p = self.tray("status")
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        return {" ".join(x.split()[1:2]): x for x in p.stdout.splitlines()}

    def test_every_service_can_be_found_started_and_stopped(self):
        self.home.python("""
from toolboxv2.utils.clis.service_manager import ServiceManager
ServiceManager().configure_service("leise", auto_start=False, custom=True, args=["-c", "Nap", "rest"])
out(1)""")
        names = self.home.python("from toolboxv2.utils.clis.service_manager import ServiceManager\n"
                                 "out(list(ServiceManager().get_all_status()))")
        rows = self.rows()
        self.assertGreater(len(names), 5)
        self.assertEqual([], [n for n in names if n != "tray" and n not in rows])
        self.assertIn("steht", rows["leise"])
        self.assertEqual(0, self.tray("proc", "start", "leise").returncode)
        self.assertIn("läuft", self.rows()["leise"])
        self.assertEqual(0, self.tray("proc", "stop", "leise").returncode)
        self.assertIn("steht", self.rows()["leise"])

    def test_of_the_jobs_only_the_running_ones(self):
        job = self.job()
        self.assertIn("Auftrag", self.tray("status").stdout)
        psutil.Process(job).kill()
        self.gone(job)
        wait_for(lambda: "Auftrag" not in self.tray("status").stdout, 10, "an ended job is not listed")

    def test_helpers_of_python_are_no_terminal(self):
        """An installation lies in a folder called toolboxv2; not every Python from there is a `tb`."""
        from toolboxv2.tb_core.tray.processes import _what
        python = "/home/x/uv/tools/toolboxv2/bin/python"
        self.assertIsNone(_what([python, "-c", "from multiprocessing.spawn import spawn_main; spawn_main(parent_pid=1)",
                                 "--multiprocessing-fork"]))
        self.assertIsNone(_what([python, "-c", "from multiprocessing.resource_tracker import main;main(5)"]))
        self.assertEqual(("cli", "tb logs tail"), _what([python, "-m", "toolboxv2", "logs", "tail"]))
        self.assertEqual("cli", _what([python, "-c", "import sys; from toolboxv2.flows.isaa.icli import run"])[0])


@unittest.skipIf(os.name == "nt", "Windows has no zombies")
class QuickQuitTest(TrayCase):

    def test_one_that_may_not_be_looked_at_has_not_ended(self):
        from toolboxv2.tb_core.tray.processes import _wait
        p = psutil.Process()
        with mock.patch.object(p, "status", side_effect=psutil.AccessDenied(p.pid)):
            self.assertEqual([p], _wait([p], 0))

    def test_an_ended_one_that_nobody_collected_is_not_waited_for(self):
        """localUI here is a child of the test, which does not ask for its end."""
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        start = time.monotonic()
        self.assertEqual(0, self.tray("quit", "--yes").returncode)
        self.assertLess(time.monotonic() - start, 8)
        self.assertEqual(psutil.STATUS_ZOMBIE, psutil.Process(ui.proc.pid).status())


@BAR
class IconTest(BarCase):

    def test_the_packed_app(self):
        """`tb-worker` is a program without `python -m`. Here: Python under this name, so that `ps` shows the same."""
        exe = self.home.root / "tb-worker"
        exe.write_text(f"#!/bin/bash\nPYTHONPATH={shlex.quote(os.pathsep.join(filter(None, sys.path)))} exec -a \"$0\" "
                       f"{shlex.quote(sys.executable)} -m toolboxv2.tb_core.localUI.desktop \"$@\"\n")
        exe.chmod(0o755)
        installed = self.home.path / "bin" / "tb"
        installed.parent.mkdir()
        installed.write_text(f"#!/bin/sh\nexec {shlex.quote(sys.executable)} -m toolboxv2 \"$@\"\n")
        installed.chmod(0o755)
        service = self.service()
        p = subprocess.run([exe, "--tb-tray", "start"], env=self.home.env(), capture_output=True, text=True, timeout=90)
        self.assertEqual(0, p.returncode, (p.stdout + p.stderr)[-1500:])
        self.bar.icon()
        icon = self.status()["icon"]["pid"]
        with open(f"/proc/{icon}/cmdline") as f:
            self.assertTrue(f.read().startswith(f"{exe}\0"))
        self.assertEqual(["service:ruhe"], [p["id"] for p in self.status()["processes"]])     # not the icon itself
        self.bar.click("Prozesse", "ruhe", "Neu starten")
        self.gone(service, 15, "the old service")
        new = wait_for(lambda: {(self.proc("service:ruhe") or {}).get("pid")} - {None, service}, 20, "the new one").pop()
        self.assertTrue(later(5, lambda: alive(new)), "it only started, it does not run")
        self.bar.click("Beenden")
        self.gone(new, 25, "service")
        self.gone(icon, 15, "icon")

    def test_the_menu_is_there_before_the_icon(self):
        """GNOME reads the menu once when the icon appears; an empty one it never opens and never reads again."""
        p = subprocess.Popen(self.home.cmd("tray", "start"), cwd=self.home.root, env=self.home.env(), stdin=subprocess.DEVNULL)
        self.addCleanup(p.wait)
        end = time.monotonic() + 40
        while not self.bar.items and time.monotonic() < end:
            time.sleep(0.002)
        self.assertEqual("Beenden", self.bar.labels()[-1:] and self.bar.labels()[-1])

    def test_a_left_click_opens_the_menu(self):
        """KDE calls Activate and opens the menu only when that fails; GNOME waits for a double click if it exists."""
        self.start()
        with self.assertRaisesRegex(LookupError, "UnknownMethod"):
            self.bar._do(self.bar._call(self.bar.icon(), "/StatusNotifierItem", "org.kde.StatusNotifierItem", "Activate", "ii", (1, 1)))

    def test_stopping_localui_ends_nothing_else(self):
        """localUI starts the icon and every service that is started on its page: they are its children, not a part of it."""
        self.service(running=False)
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        self.bar.icon()
        icon = self.status()["icon"]["pid"]
        got = ui.http("POST", "/tray/command", {"command": "menu", "args": {"id": "proc:service:ruhe:start"}})
        self.assertTrue(got[1].get("ok"), got)
        service = wait_for(lambda: (self.proc("service:ruhe") or {}).get("pid"), 10, "the service")
        self.assertEqual(ui.proc.pid, psutil.Process(service).ppid())
        self.bar.until(lambda: self.bar.find("Prozesse", "localUI", "Stoppen"), 10, "localUI in the menu")
        self.bar.click("Prozesse", "localUI", "Stoppen")
        self.assertIsNotNone(ui.proc.wait(20))
        self.assertTrue(later(4, lambda: alive(service)), "the service ended too")
        self.assertTrue(alive(icon), "the icon ended too")

    def test_the_browser_stays_open(self):
        """`tb local-ui` opens the page itself. A browser that was not running yet is then its child, with all other tabs."""
        self.program("mybrowser", f"#!/bin/sh\necho $$ > {shlex.quote(str(self.home.root))}/browser.pid\nexec sleep 100\n")
        p = subprocess.Popen(self.home.cmd("local-ui", "--port", str(free_port())), cwd=self.home.root, stdin=subprocess.DEVNULL,
                             env={**self.home.env(), "BROWSER": "mybrowser %s &"}, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        file = self.home.root / "browser.pid"
        browser = int(wait_for(lambda: file.exists() and file.read_text().strip(), 30, "the browser"))
        self.addCleanup(lambda: alive(browser) and os.kill(browser, signal.SIGKILL))
        self.assertEqual(p.pid, psutil.Process(browser).ppid())
        self.bar.until(lambda: self.bar.find("Prozesse", "localUI", "Stoppen"), 20, "localUI in the menu")
        self.assertEqual(0, self.tray("quit", "--yes").returncode)
        self.assertIsNotNone(p.wait(10))
        self.assertTrue(alive(browser))

    def test_an_uninstalled_toolbox_leaves_no_icon(self):
        icon = self.start()
        shutil.rmtree(self.home.path)
        self.gone(icon, 8, "icon")

    def test_an_uninstalled_toolbox_while_a_menu_is_built(self):
        """The `tb tray menu` that runs just then makes the folder again: it is another one."""
        icon = self.start()
        shutil.rmtree(self.home.path)
        (self.home.path / ".info").mkdir(parents=True)
        (self.home.path / ".info" / "tray.lock").touch()
        self.gone(icon, 8, "icon")

    def test_a_full_machine_costs_nothing_more(self):
        """The check every 2 s asks for known numbers only; a search over all programs grows with them."""
        import psutil
        many = [subprocess.Popen(["sleep", "120"]) for _ in range(300)]
        self.addCleanup(lambda: [p.wait() for p in many])
        self.addCleanup(lambda: [p.kill() for p in many])
        p = psutil.Process(self.start())
        time.sleep(4)
        before = sum(p.cpu_times()[:2])
        time.sleep(15)
        self.assertLess((sum(p.cpu_times()[:2]) - before) / 15 * 100, 0.3)

    def test_looking_at_the_lock_does_not_prevent_a_start(self):
        """`tb tray status` holds the lock for a moment. An icon that starts just then must not give up."""
        import fcntl
        info = self.home.path / ".info"
        info.mkdir(exist_ok=True)
        with open(info / "tray.lock", "a+b") as f:
            fcntl.flock(f, fcntl.LOCK_EX)
            icon = self.home.root / "looked"
            code = ("import json, pathlib, sys; from toolboxv2.tb_core.tray import icon; real = icon.lock\n"
                    f"def seen(p):\n    f = real(p); pathlib.Path({str(icon)!r}).touch(); return f\n"
                    "icon.lock = seen; sys.exit(icon.main(*sys.argv[1:]))")
            p = subprocess.Popen([sys.executable, "-c", code, str(info), sys.executable, "-m", "toolboxv2", "tray"],
                                 env=self.home.env())
            self.addCleanup(p.wait)
            self.addCleanup(p.kill)
            wait_for(icon.exists, 20, "it tries the lock")
            time.sleep(0.05)
        self.bar.icon()
        self.assertEqual(p.pid, json.loads((info / "tray.json").read_text())["pid"])


class AppStateTest(TrayCase):
    """What the desktop app learns from GET /tray/state, and what is known of it (specs.md §7)."""

    def setUp(self):
        super().setUp()
        self.ui = UI(self.home)
        self.addCleanup(self.ui.stop)
        self.ui.ready()

    def connect(self, version):
        """The app: a program that lives, and its open event stream."""
        import http.client
        app = subprocess.Popen([sys.executable, "-c", "input()"], stdin=subprocess.PIPE)
        self.addCleanup(app.communicate)
        c = http.client.HTTPConnection("127.0.0.1", self.ui.port)
        c.request("GET", "/tray/events", headers={"X-ToolBox-App": version, "X-ToolBox-Pid": str(app.pid),
                                                  "X-ToolBox-Exe": "/opt/Jörg Müller/ToolBox.AppImage".encode()})
        c.getresponse().readline()
        self.addCleanup(c.close)
        return app, c

    def state(self):
        return self.ui.http("GET", "/tray/state")[1]

    def test_a_restarted_app_stays_known(self):
        """The end of the old connection is noticed only when something is sent."""
        old, connection = self.connect("1.0.0")
        self.assertEqual((True, "1.0.0"), (self.state()["app"]["running"], self.state()["app"]["version"]))
        old.communicate()
        self.assertFalse(self.state()["app"]["running"])
        connection.close()
        self.connect("2.0.0")
        for _ in range(3):
            self.assertEqual(200, self.ui.http("POST", "/tray/notify", {"source": "x", "message": "hi"})[0])
            time.sleep(0.5)
        self.assertEqual((True, "2.0.0"), (self.state()["app"]["running"], self.state()["app"]["version"]))

    def test_a_change_while_the_menu_is_built_is_noticed(self):
        """The menu does not show it, so the icon has to ask once more. Without a change it does not ask."""
        from toolboxv2.tb_core.tray.icon import Shell
        built = self.tray("menu", "--json").stdout.encode()
        shell = Shell(self.home.path / ".info", [])
        shell.take(built)
        self.assertFalse(shell.look())
        self.manifest(tray={"enabled": False})
        shell.take(built)
        self.assertTrue(shell.look())

    def test_what_only_started_the_menu_is_not_in_it(self):
        """tb.exe and the python.exe of a venv start the real Python and wait. Listed, they are gone at once: a new menu, forever."""
        code = "import subprocess, sys; subprocess.run([sys.executable, '-m', 'toolboxv2', *sys.argv[2:]])"
        p = subprocess.run([sys.executable, "-c", code, "toolboxv2", "tray", "menu", "--json"], cwd=self.home.root,
                           env=self.home.env(), capture_output=True, text=True, timeout=60)
        menu = json.loads(p.stdout.splitlines()[-1])
        self.assertTrue(menu["pids"], "localUI")
        self.assertEqual([], [x for x in menu["pids"] if not alive(x)])
        self.assertNotIn("tb tray menu", json.dumps(menu["entries"]))

    @LINUX
    def test_without_a_desktop_there_is_no_icon_to_hope_for(self):
        self.assertIs(False, self.state()["icon"])


class PartsTest(TrayCase):

    def test_what_is_a_part_ends_even_if_it_does_not_want_to(self):
        from toolboxv2.tb_core.tray import processes
        file = self.home.root / "child"
        child = ("import os, signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); "
                 f"open({str(file)!r}, 'w').write(str(os.getpid())); time.sleep(120)")
        p = subprocess.Popen([sys.executable, "-c", "import subprocess, sys, time; "
                              f"subprocess.Popen([sys.executable, '-c', {child!r}]); time.sleep(120)"])
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        pid = int(wait_for(lambda: file.exists() and file.read_text(), 20, "the child"))
        with mock.patch.dict(os.environ, TB_HOME=str(self.home.path)):
            self.assertTrue(processes._end(p.pid))
        self.assertFalse(alive(p.pid) or alive(pid))


class BusyFileTest(TrayCase):
    """Windows refuses to rename or delete a file while another program has it open. Linux never does: a double."""

    def refuse(self, name, times):
        real, left = getattr(os, name), [times]

        def refusing(*a, **k):
            if left[0]:
                left[0] -= 1
                raise PermissionError(5, "Access denied")
            return real(*a, **k)
        p = mock.patch(f"os.{name}", refusing)
        p.start()
        self.addCleanup(p.stop)

    def test_the_icon_survives_somebody_reading(self):
        from toolboxv2.tb_core.tray.icon import Shell
        info = self.home.path / ".info"
        info.mkdir(parents=True, exist_ok=True)
        shell = Shell(info, [])
        self.refuse("replace", 3)
        shell.tell(ready=True)
        self.assertTrue(json.loads((info / "tray.json").read_text())["ready"])
        (info / "tray.stop").touch()
        self.refuse("unlink", 1)
        self.assertEqual([False, True, False], [shell.stopped() for _ in range(3)])
        (info / "tray.note").write_text("Hallo")
        self.refuse("unlink", 1)
        self.assertEqual(["", "Hallo", ""], [shell.note() for _ in range(3)])


@BAR
class ReviewTest(BarCase):
    """What reading everything once more found (phase 9)."""

    def test_an_open_menu_never_hits_another_entry(self):
        self.service()
        self.start()
        self.bar.until(lambda: self.bar.find("Prozesse", "● ruhe"), 4, "the service")

        def numbers(rows, way=()):
            out = {}
            for id, label, _, kids in rows:
                name = (*way, label.lstrip("●○ ").split(" · ")[0])
                out |= ({id: name} if label else {}) | numbers(kids, name)
            return out
        before = numbers(self.bar.menu())
        self.service("anders")                                          # sorted before the first one
        self.bar.until(lambda: self.bar.find("Prozesse", "● anders"), 4, "the second service")
        after = numbers(self.bar.menu())
        self.assertGreater(len(after), len(before))
        self.assertEqual({}, {i: (before[i], after[i]) for i in before if after.get(i, before[i]) != before[i]})

    def test_tb_exe_is_a_tb(self):
        from toolboxv2.tb_core.tray.processes import _what
        self.assertEqual(("localui", ""), _what(["/x/Scripts/tb.exe", "local-ui"]))
        self.assertEqual(("localui", ""), _what(["/x/python.exe", "/x/Scripts/tb.exe", "local-ui"]))
        self.assertEqual(("daemon", "main"), _what(["/x/Scripts/tb.exe", "-bg"]))
        self.assertIsNone(_what(["/x/other.exe", "local-ui"]))

    def test_the_app_is_still_known_after_the_clock_was_set(self):
        from toolboxv2.tb_core.tray import processes
        info = self.home.path / ".info"
        info.mkdir(parents=True, exist_ok=True)
        born = processes._since(os.getpid())
        with mock.patch.dict(os.environ, TB_HOME=str(self.home.path)):
            for shift, there in ((1.0, True), (60.0, False)):
                (info / "app.json").write_text(json.dumps({"exe": sys.executable, "pid": os.getpid(), "born": born + shift}))
                self.assertEqual(there, processes.app()["running"], shift)


@BAR
class NotificationsTest(BarCase):
    """`app.notifications` in the manifest (specs.md §2)."""

    def test_the_switch_works_without_a_new_start(self):
        self.manifest(app={"profile": "developer", "notifications": False})
        self.start()
        log = self.home.path / ".info" / "tray.log"
        self.job("short")
        note = self.home.path / ".info" / "tray.note"
        note.write_text("stumm", encoding="utf-8")
        for text in ("stumm", "Nap short"):
            self.bar.until(lambda t=text: t in log.read_text(errors="replace"), 40, f"{text} in the log")
        self.assertEqual([], self.bar.notes)

        self.manifest(app={"profile": "developer"})                     # on is the default
        time.sleep(5)
        note.write_text("laut", encoding="utf-8")
        self.bar.until(lambda: any("laut" in n for n in self.bar.notes), 5, "a message")
        self.assertEqual(1, len(self.bar.notes))


class NotificationsSwitchTest(TrayCase):

    def test_localui_switches_it(self):
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        self.assertIs(True, ui.http("GET", "/api/local/settings")[1]["tray"]["notifications"])
        for on in (False, True):
            code, got = ui.http("POST", "/api/local/tray", {"notifications": on})
            self.assertEqual((200, on), (code, got["tray"]["notifications"]), got)
            self.assertIs(on, json.loads(self.tray("menu", "--json").stdout)["notifications"])


class JobNameTest(unittest.TestCase):

    def test_only_a_function_loses_its_dot(self):
        from toolboxv2.tb_core.tray import menu, processes
        for label, seen in (("Nap.rest", "● Nap rest"), ("data export notes.v2.txt", "● data export notes.v2.txt")):
            job = processes.Proc("job:1", label, "job", "running", 1)
            jobs = next(e for e in menu.build([job], {"running": False, "installed": False}) if e.id == "jobs")
            self.assertEqual(seen, jobs.children[0].label)


@unittest.skipUnless(sys.platform == "linux" and shutil.which("gio"), "needs Linux and gio, which starts programs like GNOME does")
class LoginLineTest(TrayCase):

    def test_a_folder_with_every_nasty_character(self):
        """The desktop reads the line of the autostart entry itself, not a shell."""
        from toolboxv2.tb_core.tray import autostart
        nasty = self.home.root / """Jörg's "100% $HOME` & Co"""
        with mock.patch.dict(os.environ, TB_HOME=str(nasty), XDG_CONFIG_HOME=str(self.home.root / "c")), \
                mock.patch.object(autostart, "_login", lambda: [sys.executable, "-c", "import os; "
                                  f"open({str(self.home.root / 'seen')!r}, 'w').write(os.environ['TB_HOME'])"]):
            autostart._linux(True)
            subprocess.run(["gio", "launch", autostart._linux_file()], check=True, capture_output=True)
        wait_for(lambda: (self.home.root / "seen").exists() and (self.home.root / "seen").read_text(), 10, "it was started")
        self.assertEqual(str(nasty), (self.home.root / "seen").read_text())


class DesktopWorkerTest(TrayCase):

    def test_programs_asked_by_the_app(self):
        """start_worker and stop_worker of localUI/desktop.py, with a real service."""
        first = self.service()
        ask = "from toolboxv2.tb_core.localUI import desktop\nout(desktop.{})"
        self.home.python(ask.format("_cmd_stop_worker('service:ruhe')"))
        self.gone(first, 12)
        self.home.python(ask.format("_cmd_start_worker('service:ruhe')"))
        wait_for(lambda: self.proc("service:ruhe")["state"] == "running", 15, "it runs again")


@BAR
class SwitchTest(BarCase):
    """Settings in localUI."""

    def test_icon_and_start_after_login(self):
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        self.bar.icon()
        self.assertIs(True, ui.http("GET", "/tray/state")[1]["icon"])
        self.assertEqual({"enabled": True, "autostart": False, "notifications": True, "reason": ""}, ui.get("settings")["tray"])
        entry = self.home.root / "xdg" / "c" / "autostart" / "toolboxv2.desktop"
        for on in (True, False):
            self.assertIs(on, ui.http("POST", "/api/local/tray", {"autostart": on})[1]["tray"]["autostart"])
            self.assertEqual(on, entry.exists())
        ui.http("POST", "/api/local/tray", {"enabled": False})
        wait_for(lambda: not self.bar.icons(), 15, "the icon closes")
        self.assertIs(False, ui.http("GET", "/tray/state")[1]["icon"])
        ui.http("POST", "/api/local/tray", {"enabled": True})
        wait_for(self.bar.icons, 20, "the icon is back")
        self.assertEqual(400, ui.http("POST", "/api/local/tray", {"enabled": "vielleicht"})[0])


if __name__ == "__main__":
    unittest.main()
