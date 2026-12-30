"""Environment of the tray tests: a real `tb`, real processes, a real D-Bus with a tray bar of our own on it.

Only the bar is a double (a desktop program, outside of our process): it speaks the protocol of KDE, Xfce and GNOME's
extension, so it sees the icon and the menu exactly like a person does. The real bar: test_panel.py.
"""
# ruff: noqa: F821, F722  (D-Bus types stand in the annotations)
import asyncio
import json
import os
import shutil
import subprocess
import sys
import threading
import time
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import Home, alive, wait_for

START_S = 40
NAP = '''
"""Runs until it is stopped."""
import os, sys, time
from toolboxv2 import get_app
Name = "Nap"
version = "0.0.1"
export = get_app("Nap.Export").tb


@export(mod_name=Name, version=version)
def rest() -> str:
    """Sleeps."""
    open(os.path.join(os.environ["TB_HOME"], "nap.pid"), "a").write(str(os.getpid()) + "\\n")
    time.sleep(300)
    return "awake"


@export(mod_name=Name, version=version)
def short() -> str:
    """Ends by itself after more than 10 s."""
    time.sleep(11)
    return "awake"
'''
LINUX = unittest.skipUnless(sys.platform.startswith("linux"), "D-Bus bar: Linux only")


def has_bar():
    try:
        import dbus_fast  # noqa: F401
    except ImportError:
        return False
    return bool(shutil.which("dbus-daemon"))


BAR = unittest.skipUnless(has_bar(), "needs dbus-daemon and dbus-fast (pip install toolboxv2[tray])")


class TrayCase(unittest.TestCase):
    """One TB_HOME per test; everything that belongs to it is ended afterwards, nothing else."""

    PROFILE = "developer"

    def setUp(self):
        self.home = Home(samples=False)
        self.addCleanup(self.home.close)
        self.addCleanup(self.kill_own)
        self.manifest()
        self.home.mod("Nap", NAP)

    def manifest(self, **sections):
        """Profile and more sections, e.g. manifest(tray={"enabled": False})."""
        data = {"app": {"profile": self.PROFILE}, **sections}
        (self.home.path / "tb-manifest.yaml").write_text(json.dumps(data), encoding="utf-8")       # JSON is YAML

    def own(self):
        """PIDs of every process with this TB_HOME, without the test itself."""
        import psutil
        out = []
        for p in psutil.process_iter(["pid"]):
            try:
                if p.pid != os.getpid() and p.status() != psutil.STATUS_ZOMBIE \
                        and p.environ().get("TB_HOME") == str(self.home.path):
                    out.append(p.pid)
            except (psutil.Error, OSError):
                continue
        return out

    def kill_own(self):
        import psutil
        for pid in self.own():
            try:
                psutil.Process(pid).kill()
            except psutil.Error:
                continue

    # ---------------------------------------------------------------- what a person has running

    def service(self, name="ruhe", running=True):
        """A real service of the user, `tb -c Nap rest`. -> PID of its process"""
        return self.home.python(f"""
from toolboxv2.utils.clis.service_manager import ServiceManager
m = ServiceManager()
m.configure_service({name!r}, auto_start=True, custom=True, args=["-c", "Nap", "rest"])
r = m.start_service({name!r}) if {running} else None
out(r.pid if r and r.success else (r.error if r else None))""")

    def job(self, function="rest"):
        """A real job of localCLI that is still running. -> PID"""
        return self.home.python(f"""
from toolboxv2.tb_core.localCLI import jobs
out(jobs.get(jobs.start(["-c", "Nap", {function!r}]))["pid"])""")

    def program(self, name, text):
        """A program in a PATH that comes first."""
        folder = self.home.root / "bin"
        folder.mkdir(exist_ok=True)
        (folder / name).write_text(text, encoding="utf-8")
        (folder / name).chmod(0o755)
        self.home.extra["PATH"] = f"{folder}{os.pathsep}{os.environ['PATH']}"

    def pid_file(self, name):
        return self.home.path / ".info" / "pids" / f"{name}.pid"

    def tray(self, *args, **env):
        return self.home.tb("tray", *args, **env)

    def status(self, **env):
        p = self.tray("status", "--json", **env)
        self.assertEqual(0, p.returncode, p.stderr[-1500:])
        rows = [x for x in p.stdout.splitlines() if x.strip()]
        self.assertEqual(1, len(rows), p.stdout[-1500:])
        return json.loads(rows[0])

    def proc(self, id, **env):
        return next((p for p in self.status(**env)["processes"] if p["id"] == id), None)

    def gone(self, pid, timeout=25, what="process"):
        wait_for(lambda: not alive(pid), timeout, f"{what} {pid} ends")


class Bar:
    """A tray bar on a session bus of its own."""

    def __init__(self, case, icons=True):
        self.case, self.items, self.notes, self.loop = case, [], [], asyncio.new_event_loop()
        self.daemon = subprocess.Popen(["dbus-daemon", "--session", "--print-address", "--nofork"],
                                       stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, text=True)
        self.address = self.daemon.stdout.readline().strip()
        threading.Thread(target=self.loop.run_forever, daemon=True).start()
        self._do(self._own(icons))
        case.addCleanup(self.close)

    @property
    def env(self):
        return {"DBUS_SESSION_BUS_ADDRESS": self.address, "DISPLAY": ":0", "SSH_CONNECTION": "", "SSH_TTY": ""}

    def _do(self, coro, timeout=10):
        return asyncio.run_coroutine_threadsafe(coro, self.loop).result(timeout)

    async def _own(self, icons):
        from dbus_fast.aio import MessageBus
        self.bus = await MessageBus(bus_address=self.address).connect()
        from dbus_fast import PropertyAccess
        from dbus_fast.service import ServiceInterface, dbus_method, dbus_property
        items, notes = self.items, self.notes

        class Watcher(ServiceInterface):
            def __init__(self):
                super().__init__("org.kde.StatusNotifierWatcher")

            @dbus_method()
            def RegisterStatusNotifierItem(self, service: "s"):
                items.append(service)

            @dbus_property(access=PropertyAccess.READ)
            def IsStatusNotifierHostRegistered(self) -> "b":
                return True

            @dbus_property(access=PropertyAccess.READ)
            def RegisteredStatusNotifierItems(self) -> "as":
                return items

            @dbus_property(access=PropertyAccess.READ)
            def ProtocolVersion(self) -> "i":
                return 0

        class Notes(ServiceInterface):
            def __init__(self):
                super().__init__("org.freedesktop.Notifications")

            @dbus_method()
            def Notify(self, app: "s", id: "u", icon: "s", title: "s", text: "s", actions: "as",
                       hints: "a{sv}", timeout: "i") -> "u":
                notes.append(f"{title} {text}")
                return len(notes)
        self.bus.export("/org/freedesktop/Notifications", Notes())
        await self.bus.request_name("org.freedesktop.Notifications")
        if icons:
            self.bus.export("/StatusNotifierWatcher", Watcher())
            await self.bus.request_name("org.kde.StatusNotifierWatcher")

    async def _call(self, dest, path, interface, member, signature="", body=()):
        from dbus_fast import Message, MessageType
        r = await self.bus.call(Message(destination=dest, path=path, interface=interface, member=member,
                                        signature=signature, body=list(body)))
        if r.message_type is MessageType.ERROR:
            raise LookupError(f"{member}: {r.error_name} {r.body}")
        return r.body

    async def _prop(self, dest, name):
        return (await self._call(dest, "/StatusNotifierItem", "org.freedesktop.DBus.Properties", "Get", "ss",
                                 ("org.kde.StatusNotifierItem", name)))[0].value

    def icons(self):
        """Names of the icons that are there now; a program that ended is not."""
        async def there(name):
            return (await self._call("org.freedesktop.DBus", "/org/freedesktop/DBus", "org.freedesktop.DBus",
                                     "NameHasOwner", "s", (name,)))[0]
        return [n for n in dict.fromkeys(self.items) if self._do(there(n))]

    def icon(self, timeout=START_S):
        return wait_for(self.icons, timeout, "an icon in the bar")[0]

    def picture(self):
        """[(width, height, ARGB bytes)] of the icon."""
        return [(w, h, bytes(data)) for w, h, data in self._do(self._prop(self.icon(), "IconPixmap"))]

    def menu(self):
        """[(id, label, enabled, children)] as the bar would draw it; separators have the label ''."""
        async def read():
            name = self.icons_now[0]
            path = await self._prop(name, "Menu")
            _, root = await self._call(name, path, "com.canonical.dbusmenu", "GetLayout", "iias", (0, -1, []))
            return root

        def node(n):
            id, props, kids = n
            get = lambda k, d: props[k].value if k in props else d          # noqa: E731
            label = "" if get("type", "") == "separator" else get("label", "").replace("__", "_")
            return id, label, get("enabled", True), [node(k.value) for k in kids]
        self.icon()
        self.icons_now = self.icons()
        return node(self._do(read()))[3]

    def find(self, *way):
        """The entry on this way; a part stands in the label, best at its beginning. None if it is not there."""
        rows, hit = self.menu(), None
        for part in way:
            hit = min((r for r in rows if part in r[1]), key=lambda r: (not r[1].startswith(part), len(r[1])), default=None)
            if hit is None:
                return None
            rows = hit[3]
        return hit

    def labels(self, *way):
        return [r[1] for r in ((self.find(*way) or (0, "", 0, []))[3] if way else self.menu()) if r[1]]

    def click(self, *way):
        from dbus_fast import Variant
        hit = self.find(*way)
        self.case.assertIsNotNone(hit, f"no entry {way}: {self.menu()}")
        self.case.assertTrue(hit[2], f"{way} is greyed out")

        async def send():
            name = self.icons_now[0]
            await self._call(name, await self._prop(name, "Menu"), "com.canonical.dbusmenu", "Event", "isvu",
                             (hit[0], "clicked", Variant("i", 0), 0))
        self._do(send())

    def until(self, pred, timeout, what):
        try:
            return wait_for(pred, timeout, what)
        except AssertionError as e:
            raise AssertionError(f"{e}\nmenu: {self.menu() if self.icons() else 'no icon'}") from None

    async def _bye(self):
        self.bus.disconnect()
        await self.bus.wait_for_disconnect()

    def close(self):
        self._do(self._bye())
        self.daemon.terminate()
        self.daemon.wait(5)
        self.daemon.stdout.close()
        self.loop.call_soon_threadsafe(self.loop.stop)


class BarCase(TrayCase):
    """A desktop with a bar; `self.home` runs in it."""

    def setUp(self):
        super().setUp()
        self.bar = Bar(self)
        self.home.extra.update(self.bar.env)

    def start(self):
        p = self.tray("start")
        self.assertEqual(0, p.returncode, (p.stdout + p.stderr)[-2000:])
        self.bar.icon()
        return self.status()["icon"]["pid"]


def later(seconds, then):
    """For 'nothing happens': waits, then gives what is there."""
    time.sleep(seconds)
    return then()
