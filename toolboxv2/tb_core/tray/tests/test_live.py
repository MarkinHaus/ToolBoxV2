"""A real desktop of Windows or macOS, as a person has it (specs.md §9; A1, A2, A4, A7, A10, A11, A16, A17).

Only with TB_LIVE=1: it operates the menu bar of the machine it runs on and enters a start after login for a moment.
.github/workflows/tray.yml runs it.
"""
import contextlib
import io
import json
import os
import plistlib
import re
import shutil
import subprocess
import sys
import threading
import time
import unittest
from pathlib import Path
from unittest import mock

import psutil

from toolboxv2.tb_core.localUI.tests._helpers import UI, alive, wait_for

from ._env import TrayCase

WINDOWS = sys.platform == "win32"
LIVE = unittest.skipUnless(os.getenv("TB_LIVE") and (WINDOWS or sys.platform == "darwin"), "needs TB_LIVE=1 on Windows or macOS")
if WINDOWS:
    from . import _win_menu as M
elif sys.platform == "darwin":
    from . import _mac_menu as M


@LIVE
class LiveCase(TrayCase):

    def click(self, icon, *way):
        if WINDOWS:
            return M.click(icon, json.loads(self.tray("menu", "--json").stdout)["entries"], *way)
        M.click(icon, *way)

    def picture(self, name):
        """For a person who looks at the run afterwards."""
        folder = os.getenv("TB_LIVE_PICTURES")
        if folder and WINDOWS:
            from PIL import ImageGrab
            ImageGrab.grab().save(Path(folder) / f"{name}.png")
        elif folder:
            subprocess.run(["screencapture", "-x", Path(folder) / f"{name}.png"], check=False)

    def start(self):
        p = self.tray("start")
        log = self.home.path / ".info" / "tray.log"
        self.assertEqual(0, p.returncode, (p.stdout + p.stderr)[-1500:] + (log.read_text(errors="replace") if log.exists() else ""))
        return self.status()["icon"]["pid"]

    def memory(self, pid):
        """MB that belong to this process alone, as Task Manager and Activity Monitor show it."""
        if WINDOWS:
            return psutil.Process(pid).memory_info().private / 2**20
        out = subprocess.run(["footprint", str(pid)], capture_output=True, text=True).stdout
        size, unit = re.search(r"Footprint: ([\d.]+) (KB|MB|GB)", out).groups()
        return float(size) * {"KB": 1 / 1024, "MB": 1, "GB": 1024}[unit]

    def fail_with_log(self, why):
        self.fail(f"{why}\n{(self.home.path / '.info' / 'tray.log').read_text(errors='replace')[-3000:]}")

    def icon_log_is_empty(self):
        self.assertEqual("", (self.home.path / ".info" / "tray.log").read_text(errors="replace").strip())


class IconTest(LiveCase):

    def test_a_day(self):
        pid = self.service()
        starts = [subprocess.Popen(self.home.cmd("tray", "start"), cwd=self.home.root, env=self.home.env(),
                                   stdin=subprocess.DEVNULL) for _ in range(5)]
        self.assertEqual([0] * 5, [p.wait(120) for p in starts])
        icon = self.start()
        labels = M.read(icon)
        print("menu:", labels, flush=True)
        self.picture("menu")
        self.assertTrue(labels[0].startswith("ToolBox"), labels)
        self.assertEqual("Beenden", labels[-1])
        if WINDOWS:
            self.assertEqual([icon], M.icon_processes())
            self.assertEqual(*M.threads(icon))
        else:
            self.assertFalse(M.in_the_dock(icon))

        self.click(icon, "Prozesse", "ruhe", "Stoppen")
        self.gone(pid, 20)
        wait_for(lambda: self.proc("service:ruhe")["state"] == "stopped", 5, "the menu knows it")
        time.sleep(6)
        self.click(icon, "Prozesse", "ruhe", "Starten")
        wait_for(lambda: self.proc("service:ruhe")["state"] == "running", 30, "it runs again")

        time.sleep(8)
        p, seconds, built, last = psutil.Process(icon), 30, {}, None
        paths = json.loads(self.tray("menu", "--json").stdout)["paths"]
        before = p.cpu_times()
        for _ in range(seconds * 4):
            time.sleep(0.25)
            built.update({c.pid: c for c in p.children()})
            now = {x: os.stat(x).st_mtime_ns for x in paths if os.path.exists(x)}
            if last is not None and now != last:
                print("changed:", [x for x in now if now[x] != last.get(x)], flush=True)
            last = now
        after = p.cpu_times()
        mb = self.memory(icon)
        cpu = (after.user + after.system - before.user - before.system) / seconds * 100
        print(f"idle: {mb:.1f} MB, {cpu:.3f} % CPU", flush=True)
        self.assertLessEqual(mb, 150)
        self.assertLessEqual(cpu, 0.5)
        self.assertEqual([], [str(c) for c in built.values()], "a menu is built only when something changed")
        self.icon_log_is_empty()

        job = self.job()
        wait_for(lambda: any(e["children"] for e in json.loads(self.tray("menu", "--json").stdout)["entries"]
                             if e["id"] == "quit"), 20, "quit asks")
        time.sleep(6)
        self.click(icon, "Beenden", "trotzdem")
        self.gone(job, 40)
        self.gone(icon, 40)
        wait_for(lambda: not self.own(), 20, "nothing is left")

    def test_memory_does_not_grow(self):
        """The icon is there all day, and every change in the list gives it a new menu."""
        self.service()
        icon = self.start()

        def changes(n):
            for _ in range(n):
                for what in ("stop", "start"):
                    self.assertEqual(0, self.tray("do", f"proc:service:ruhe:{what}").returncode)
                    time.sleep(3)
            return self.memory(icon)
        start = time.monotonic()
        self.assertEqual(0, self.tray("proc", "stop", "ruhe").returncode)
        took = time.monotonic() - start
        print(f"stopping a service: {took:.1f} s", flush=True)
        self.assertLess(took, 5)
        first, last = changes(2), changes(8)
        print(f"memory: {first:.1f} MB, 16 menus later {last:.1f} MB", flush=True)
        self.assertLessEqual(last - first, 5)
        self.icon_log_is_empty()

    @unittest.skipIf(WINDOWS, "Windows tells it only to the process of the icon: test_windows_shows_a_message")
    def test_macos_shows_a_message(self):
        """For a job that ended (specs.md §2)."""
        self.start()
        since, log = time.strftime("%Y-%m-%d %H:%M:%S"), self.home.path / ".info" / "tray.log"
        self.job("short")
        wait_for(lambda: M.presented(since), 60, "macOS shows the message")
        self.manifest(app={"profile": "developer", "notifications": False})
        time.sleep(8)
        n = M.presented(since)
        (self.home.path / ".info" / "tray.note").write_text("stumm", encoding="utf-8")
        wait_for(lambda: "stumm" in log.read_text(errors="replace"), 10, "in the log")
        time.sleep(5)
        print("messages:", n, flush=True)
        self.assertEqual(n, M.presented(since))

    @unittest.skipUnless(WINDOWS, "needs Windows")
    def test_windows_shows_a_message(self):
        """Windows calls the icon back when a message is on the screen. So the icon runs in here, with a real job."""
        from pystray._util import win32

        from toolboxv2.tb_core.tray import icon_pystray
        from toolboxv2.tb_core.tray.icon import Shell
        shown, info, said = [], self.home.path / ".info", io.StringIO()
        info.mkdir(parents=True, exist_ok=True)
        with mock.patch.dict(os.environ, self.home.env()), contextlib.redirect_stderr(said):
            icon = icon_pystray.Icon(Shell(info, self.home.cmd("tray")))
            old = icon.icon._message_handlers[win32.WM_NOTIFY]

            def spy(w, code):
                if code & 0xFFFF == 0x402:                              # NIN_BALLOONSHOW
                    shown.append(time.monotonic())
                return old(w, code)
            icon.icon._message_handlers[win32.WM_NOTIFY] = spy
            runs = threading.Thread(target=icon.run)
            runs.start()
            try:
                wait_for(lambda: icon.icon.visible, 30, "the icon")
                self.job("short")
                wait_for(lambda: shown, 60, "Windows shows the message")
                self.manifest(app={"profile": "developer", "notifications": False})
                wait_for(lambda: icon.shell.menu["notifications"] is False, 15, "switched off")
                n = len(shown)
                (info / "tray.note").write_text("stumm", encoding="utf-8")
                wait_for(lambda: "stumm" in said.getvalue(), 10, "in the log")
                time.sleep(5)
                self.assertEqual(n, len(shown))
            finally:
                (info / "tray.stop").touch()
                runs.join(20)
        self.assertFalse(runs.is_alive())

    def test_switched_off_and_on(self):
        icon = self.start()
        self.manifest(tray={"enabled": False})
        self.gone(icon, 15)
        self.assertEqual(1, self.tray("start").returncode)
        self.manifest()
        self.assertTrue(alive(self.start()))
        self.assertEqual(0, self.tray("stop").returncode)

    def test_the_start_after_the_login(self):
        """What the system does with the entry, without its environment."""
        self.service(running=False)
        clean = {k: v for k, v in os.environ.items() if not k.startswith(("TB_", "PYTHON"))}
        self.addCleanup(self.tray, "autostart", "off")
        self.assertEqual(0, self.tray("autostart", "on").returncode)
        if WINDOWS:
            import winreg
            with winreg.OpenKey(winreg.HKEY_CURRENT_USER, r"Software\Microsoft\Windows\CurrentVersion\Run") as key:
                line = winreg.QueryValueEx(key, "ToolBoxV2")[0]
            print("Run:", len(line), line, flush=True)
            self.assertLessEqual(len(line), 260)
            subprocess.Popen(line, env=clean, cwd=os.environ["SystemRoot"])
        else:
            file = self.home.root / "Library" / "LaunchAgents" / "com.toolboxv2.tray.plist"
            entry = plistlib.loads(file.read_bytes())
            print(entry, flush=True)
            entry["EnvironmentVariables"]["HOME"] = str(self.home.root)     # else it writes into the profile of the person
            copy = self.home.root / "entry.plist"
            copy.write_bytes(plistlib.dumps(entry))
            us = f"gui/{os.getuid()}"
            subprocess.run(["launchctl", "bootstrap", us, copy], check=True)
            self.addCleanup(subprocess.run, ["launchctl", "bootout", f"{us}/com.toolboxv2.tray"])
        wait_for(lambda: self.status()["icon"]["running"], 60, "the icon after the login")
        wait_for(lambda: self.proc("service:ruhe")["state"] == "running", 30, "the service after the login")
        time.sleep(8)                                               # the program of the entry has ended by now
        self.assertTrue(self.status()["icon"]["running"])
        self.assertEqual("running", self.proc("service:ruhe")["state"])
        self.assertEqual(0, self.tray("quit", "--yes").returncode)
        self.assertFalse(self.own())

    def test_the_installed_command(self):
        """`tb local-ui` typed in a terminal: on Windows that is tb.exe, not `python -m toolboxv2`."""
        tb = shutil.which("tb", path=str(Path(sys.executable).parent))
        self.assertIsNotNone(tb, "tb is not installed beside python")
        p = subprocess.Popen([tb, "local-ui", "--no-browser", "--port", "8931"], cwd=self.home.root, env=self.home.env(),
                             stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(p.kill)
        wait_for(lambda: self.proc("localui"), 60, "localUI in the list")
        self.assertEqual(1, sum(x["kind"] == "localui" for x in self.status()["processes"]))
        self.assertEqual(0, self.tray("quit", "--yes").returncode)
        wait_for(lambda: not self.own(), 20, "nothing is left")


@unittest.skipUnless(os.path.isfile(os.getenv("TB_APP", "")), "needs TB_APP=<the built simple-core>")
class AppTest(LiveCase):

    def seen(self):
        return self.ui.http("GET", "/tray/state")[1]["app"]

    def windows(self):
        if not WINDOWS:
            return [w for w in M.windows(self.pid) if w]
        import ctypes
        out = []
        for h, _, pid in M._windows():
            if pid == self.pid and M.U.IsWindowVisible(h):
                text = ctypes.create_unicode_buffer(200)
                M.U.GetWindowTextW(h, text, 200)
                out += [text.value] if text.value else []
        return out

    def test_the_tray_operates_the_app(self):
        self.ui = UI(self.home)
        self.addCleanup(self.ui.stop)
        self.ui.ready()
        self.home.extra["TB_LOCAL_UI_PORT"] = str(self.ui.port)
        icon = self.start()
        with open(self.home.root / "app.txt", "ab") as log:
            p = subprocess.Popen([os.environ["TB_APP"]], env={**self.home.env(), "RUST_LOG": "info"}, stdin=subprocess.DEVNULL,
                                 stdout=log, stderr=log)
        self.addCleanup(lambda: print((self.home.root / "app.txt").read_text(errors="replace")[-3000:], flush=True))
        self.addCleanup(p.kill)
        self.pid = p.pid
        wait_for(lambda: self.seen()["running"], 60, "the app is seen")
        wait_for(self.windows, 30, "its window")
        time.sleep(8)
        print("windows:", self.windows(), flush=True)
        self.picture("app")
        if WINDOWS:
            self.assertEqual([icon], M.icon_processes())                    # the app brings none of its own
        self.click(icon, "App", "HUD-Modus")
        wait_for(lambda: any("HUD" in w for w in self.windows()), 25, "HUD")
        self.picture("hud")
        self.click(icon, "App", "App-Modus")
        wait_for(lambda: self.windows() and not any("HUD" in w for w in self.windows()), 25, "window")
        self.click(icon, "App", "App schließen")
        self.assertEqual(0, p.wait(20))
        wait_for(lambda: not self.seen()["running"], 10, "gone from the menu")
        time.sleep(6)
        self.click(icon, "App", "App starten")
        wait_for(lambda: self.seen()["running"], 60, "started from the tray")
        time.sleep(6)
        self.click(icon, "Beenden")
        self.gone(icon, 60)
        wait_for(lambda: not self.own(), 20, "nothing is left")


if __name__ == "__main__":
    unittest.main()
