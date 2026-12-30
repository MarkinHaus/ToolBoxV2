"""Ways that phase 6 found (md/P7_bericht.md): Quit through localUI, the packed app, an uninstalled ToolBox, a lock
that is only being looked at. Everything here is real but the packing itself (test_the_packed_app).
"""
import json
import os
import shlex
import shutil
import subprocess
import sys
import time
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import UI, alive, wait_for

from ._env import BAR, BarCase, TrayCase, later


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

    def test_an_uninstalled_toolbox_leaves_no_icon(self):
        icon = self.start()
        shutil.rmtree(self.home.path)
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


if __name__ == "__main__":
    unittest.main()
