"""The icon in a real tray bar, xfce4-panel, clicked with a real mouse pointer (specs.md §9; A1, A2)."""
import os
import shutil
import subprocess
import time
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import wait_for

from ._env import BAR, TrayCase

NEEDS = ("Xvfb", "xfce4-panel", "openbox", "xdotool", "dbus-daemon")
PANEL = '''<?xml version="1.0" encoding="UTF-8"?>
<channel name="xfce4-panel" version="1.0">
  <property name="configver" type="int" value="2"/>
  <property name="panels" type="array">
    <value type="int" value="1"/>
    <property name="panel-1" type="empty">
      <property name="position" type="string" value="p=6;x=0;y=0"/>
      <property name="length" type="uint" value="100"/>
      <property name="size" type="uint" value="32"/>
      <property name="position-locked" type="bool" value="true"/>
      <property name="plugin-ids" type="array"><value type="int" value="1"/></property>
    </property>
  </property>
  <property name="plugins" type="empty"><property name="plugin-1" type="string" value="systray"/></property>
</channel>
'''


@BAR
@unittest.skipUnless(all(map(shutil.which, NEEDS)), "needs " + ", ".join(NEEDS))
class PanelTest(TrayCase):

    def run_program(self, *argv, **kw):
        p = subprocess.Popen(argv, env=self.home.env(), stdin=subprocess.DEVNULL, stderr=subprocess.DEVNULL, **kw)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        return p

    def setUp(self):
        super().setUp()
        conf = self.home.root / "xdg" / "c" / "xfce4" / "xfconf" / "xfce-perchannel-xml"
        conf.mkdir(parents=True)
        (conf / "xfce4-panel.xml").write_text(PANEL)
        r, w = os.pipe()
        self.run_program("Xvfb", "-displayfd", str(w), "-screen", "0", "800x600x24", pass_fds=[w])
        os.close(w)
        self.home.extra.update(DISPLAY=":" + os.read(r, 20).decode().strip(), SSH_CONNECTION="", SSH_TTY="")
        os.close(r)
        bus = self.run_program("dbus-daemon", "--session", "--print-address", "--nofork", stdout=subprocess.PIPE,
                               text=True)
        self.addCleanup(bus.stdout.close)
        self.home.extra["DBUS_SESSION_BUS_ADDRESS"] = bus.stdout.readline().strip()
        self.run_program("openbox", stdout=subprocess.DEVNULL)
        self.run_program("xfce4-panel", stdout=subprocess.DEVNULL)

    def xdo(self, *args):
        return subprocess.run(["xdotool", *args], env=self.home.env(), capture_output=True, text=True).stdout

    def colours(self):
        """How many colours the first square of the bar shows: an empty bar has only a few."""
        from PIL import ImageGrab
        with ImageGrab.grab((0, 0, 32, 32), xdisplay=self.home.extra["DISPLAY"]) as picture:
            return len(picture.getcolors(4096))

    def test_icon_and_quit_with_the_pointer(self):
        wait_for(lambda: self.xdo("search", "--class", "xfce4-panel"), 15, "the bar is there")
        time.sleep(1)
        empty = self.colours()
        pid = self.service()
        p = self.tray("start")
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        icon = self.status()["icon"]["pid"]
        wait_for(lambda: self.colours() > empty + 20, 15, "the icon is drawn")
        self.xdo("mousemove", "16", "16", "click", "3")
        time.sleep(1.5)
        self.xdo("key", "Up", "Return")                 # the last entry: Beenden
        self.gone(pid)
        self.gone(icon)


if __name__ == "__main__":
    unittest.main()
