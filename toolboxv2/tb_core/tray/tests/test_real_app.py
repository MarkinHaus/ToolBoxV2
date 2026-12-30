"""The real desktop app (simple-core), its windows on a real display, driven by the menu of the tray (specs.md §7; A11).

Needs the built program: TB_APP=<target>/debug/simple-core. How to build it: README.md.
"""
import os
import shutil
import subprocess
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import UI, alive, wait_for

from ._env import BAR, BarCase, later

NEEDS = ("Xvfb", "openbox", "xdotool")


@BAR
@unittest.skipUnless(os.path.isfile(os.getenv("TB_APP", "")) and all(map(shutil.which, NEEDS)),
                     "needs TB_APP=<the built simple-core> and " + ", ".join(NEEDS))
class RealAppTest(BarCase):

    def setUp(self):
        super().setUp()
        r, w = os.pipe()
        x = subprocess.Popen(["Xvfb", "-displayfd", str(w), "-screen", "0", "1280x900x24"], pass_fds=[w],
                             stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(x.wait)
        self.addCleanup(x.kill)
        os.close(w)
        self.home.extra.update(DISPLAY=":" + os.read(r, 20).decode().strip(), GDK_BACKEND="x11", RUST_LOG="info",
                               WEBKIT_DISABLE_COMPOSITING_MODE="1")
        os.close(r)
        wm = subprocess.Popen(["openbox"], env={**os.environ, "DISPLAY": self.home.extra["DISPLAY"]},
                              stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.addCleanup(wm.wait)
        self.addCleanup(wm.kill)
        # a folder with an umlaut and a blank, as in many a user name
        self.exe = self.home.root / "Jörg Müller" / "simple-core"
        self.exe.parent.mkdir()
        shutil.copy(os.environ["TB_APP"], self.exe)
        self.ui = UI(self.home)
        self.addCleanup(self.ui.stop)
        self.ui.ready()
        self.home.extra["TB_LOCAL_UI_PORT"] = str(self.ui.port)

    def xdo(self, *args):
        return subprocess.run(["xdotool", *args], env=self.home.env(), capture_output=True, text=True).stdout.split()

    def windows(self, title):
        return self.xdo("search", "--onlyvisible", "--name", title)

    def app(self):
        with open(self.home.root / "app.txt", "ab") as log:
            p = subprocess.Popen([self.exe], env=self.home.env(), stdin=subprocess.DEVNULL, stdout=log, stderr=log)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        wait_for(lambda: self.windows("SimpleCore - ToolBoxV2") or self.windows("ToolBox"), 40, "the window")
        return p

    def seen(self):
        return self.ui.http("GET", "/tray/state")[1]["app"]

    def close_window(self, title):
        for w in self.windows(title):
            self.xdo("windowactivate", "--sync", w, "key", "alt+F4")

    def test_a_day_with_the_app(self):
        self.start()
        p = self.app()
        self.bar.until(lambda: self.bar.find("App", "HUD-Modus"), 20, "the app is seen")
        state = self.seen()
        self.assertTrue(state["installed"] and state["running"])
        self.assertRegex(state["version"], r"^\d+\.\d+\.\d+$")
        self.assertEqual(1, len(self.bar.icons()))                      # the app brings none of its own

        self.bar.click("App", "HUD-Modus")
        wait_for(lambda: self.windows("SimpleCore HUD") and not self.windows("SimpleCore - ToolBoxV2"), 20, "HUD")
        self.bar.click("App", "App-Modus")
        wait_for(lambda: not self.windows("SimpleCore HUD") and self.windows("SimpleCore - ToolBoxV2"), 20, "window")

        # closed: it stays, the tray brings it back
        self.close_window("SimpleCore - ToolBoxV2")
        wait_for(lambda: not self.windows("SimpleCore"), 10, "the window is closed")
        self.assertIsNone(later(4, p.poll))
        self.bar.click("ToolBox öffnen")
        wait_for(lambda: self.windows("SimpleCore"), 20, "the window is back")
        self.assertEqual([], self.home.opened())

        self.bar.click("App", "App schließen")
        self.assertEqual(0, p.wait(12))
        self.bar.until(lambda: self.bar.labels("App") == ["App starten"], 5, "can be started again")
        self.bar.click("App", "App starten")
        self.bar.until(lambda: self.bar.find("App", "App schließen"), 30, "started from the tray")
        self.bar.click("Beenden")
        wait_for(lambda: not self.own(), 40, "nothing is left")

    def test_without_an_icon_it_ends_with_its_window(self):
        self.manifest(tray={"enabled": False})
        p = self.app()
        wait_for(lambda: self.seen()["running"], 20, "the app is seen")
        self.close_window("SimpleCore")
        self.assertEqual(0, p.wait(15))
        self.assertFalse(alive(p.pid))


if __name__ == "__main__":
    unittest.main()
