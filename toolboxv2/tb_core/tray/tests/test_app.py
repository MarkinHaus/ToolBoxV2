"""The desktop app and the tray, and who may talk to it (specs.md §7; A11, A12).

The app is a double: a program that opens the same event stream as subscribe_tray_events in lib.rs and writes down
what it gets. Tray, localUI and the way between them are real. The real app: by hand (phase 9).
"""
import json
import sys
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import UI, alive, wait_for

from ._env import BAR, BarCase, TrayCase

APP = '''#!{python}
import http.client, json, os, sys
log = open({log!r}, "a", buffering=1)
print(json.dumps({{"pid": os.getpid(), "exe": sys.argv[0]}}), file=log)
c = http.client.HTTPConnection("127.0.0.1", {port})
c.request("GET", "/tray/events", headers={{"X-ToolBox-App": "1.2.3", "X-ToolBox-Exe": os.path.abspath(sys.argv[0])}})
r = c.getresponse()
while line := r.readline():
    if line.startswith(b"data: "):
        e = json.loads(line[6:])
        if e.get("type") in ("app", "open_url"):
            print(json.dumps(e), file=log)
            if e.get("do") == "quit":
                sys.exit(0)
'''


@BAR
class AppTest(BarCase):

    def setUp(self):
        super().setUp()
        self.log = self.home.root / "app.log"
        self.ui = UI(self.home)
        self.addCleanup(self.ui.stop)
        self.ui.ready()
        self.addCleanup(self.end_app)

    def install(self, folder=".local/share/ToolBoxV2/app"):
        exe = self.home.root / folder / "simple-core"
        exe.parent.mkdir(parents=True)
        exe.write_text(APP.format(python=sys.executable, log=str(self.log), port=self.ui.port))
        exe.chmod(0o755)
        return exe

    def lines(self):
        return [json.loads(x) for x in self.log.read_text().splitlines()] if self.log.exists() else []

    def pid(self):
        return next((x["pid"] for x in reversed(self.lines()) if "pid" in x), None)

    def end_app(self):
        import psutil
        for x in self.lines():
            if "pid" in x and alive(x["pid"]):
                psutil.Process(x["pid"]).kill()

    def got(self, do):
        return any(x.get("do") == do for x in self.lines())

    def running(self):
        self.bar.click("App", "App starten")
        wait_for(self.pid, 20, "the app starts")
        self.bar.until(lambda: self.bar.find("App", "HUD-Modus"), 10, "the app is seen")

    def test_start_modes_and_close(self):
        self.install()
        self.start()
        self.bar.until(lambda: self.bar.labels("App") == ["App starten"], 5, "installed, not running")
        self.running()
        self.assertEqual(["App-Modus", "HUD-Modus", "App schließen"], self.bar.labels("App"))
        for label, do in (("App-Modus", "mode_app"), ("HUD-Modus", "mode_hud")):
            self.bar.click("App", label)
            wait_for(lambda: self.got(do), 10, f"{do} arrives")          # noqa: B023
        self.assertEqual(1, len(self.bar.icons()))
        self.bar.click("App", "App schließen")
        self.gone(self.pid(), 12, "app")
        self.bar.until(lambda: self.bar.labels("App") == ["App starten"], 5, "can be started again")
        self.assertIsNone(self.ui.proc.poll())

    def test_open_shows_the_window_of_the_app(self):
        self.install()
        self.start()
        self.running()
        self.bar.click("ToolBox öffnen")
        wait_for(lambda: self.got("show"), 10, "show arrives")
        self.assertEqual([], self.home.opened())

    def test_quit_ends_the_app_too(self):
        self.install()
        self.start()
        self.running()
        self.bar.click("Beenden")
        self.gone(self.pid(), 25, "app")
        self.assertTrue(self.got("quit"))                               # asked first, not just killed

    def test_an_app_of_its_own_installer_is_found_again(self):
        """It was never installed by `tb gui install`; it said where it is."""
        import subprocess
        exe = self.install("Programme/ToolBox")
        self.start()
        self.assertEqual([], self.bar.labels("App"))
        p = subprocess.Popen([exe], stdin=subprocess.DEVNULL)
        self.addCleanup(p.wait)
        self.addCleanup(p.kill)
        self.bar.until(lambda: self.bar.find("App", "App schließen"), 15, "the app is seen")
        self.bar.click("App", "App schließen")
        self.assertEqual(0, p.wait(15))
        self.bar.until(lambda: self.bar.labels("App") == ["App starten"], 5, "known from now on")
        self.running()
        self.assertEqual(str(exe), [x["exe"] for x in self.lines() if "exe" in x][-1])


class RoutesTest(TrayCase):
    """A12: these routes stop programs, so only this machine, and no website in its browser."""

    def setUp(self):
        super().setUp()
        self.pid = self.service()
        self.ui = UI(self.home)
        self.addCleanup(self.ui.stop)
        self.ui.ready()

    WRITING = (("/tray/command", {"command": "menu", "args": {"id": "quit:force"}}),
               ("/tray/status", {"worker_id": "x", "running": True}),
               ("/tray/notify", {"source": "x", "message": "boo"}))

    def refused(self, **headers):
        for path, data in self.WRITING:
            with self.subTest(path):
                self.assertIn(self.ui.http("POST", path, data, headers)[0], (401, 403))
        state = self.ui.http("GET", "/tray/state")[1]
        self.assertNotIn("x", json.dumps([state.get("workers"), state.get("notifications")]))
        self.assertTrue(alive(self.pid))

    def test_another_host_name(self):
        """DNS rebinding."""
        self.refused(Host="evil.example")

    def test_another_machine(self):
        """localUI listens on this machine only; behind a proxy or `tb workers` the address of the caller decides."""
        got = self.home.python(f"""
import io, json
from toolboxv2.tb_core.localUI.app import build
from toolboxv2.tb_web.fasttb_handler import FastTBHandler
app, svc = build("t")
wsgi, codes = FastTBHandler(app).as_wsgi_app(), dict()
for ip in ("192.168.0.9", "127.0.0.1"):
    for path, data in json.loads({json.dumps(json.dumps(self.WRITING[1:]))!s}):
        body = json.dumps(data).encode()
        env = dict(REQUEST_METHOD="POST", PATH_INFO=path, QUERY_STRING="", REMOTE_ADDR=ip, HTTP_HOST="127.0.0.1",
                   CONTENT_TYPE="application/json", CONTENT_LENGTH=str(len(body)))
        env["wsgi.input"] = io.BytesIO(body)
        b"".join(wsgi(env, lambda s, h: codes.setdefault(ip, []).append(int(s.split()[0]))))
app.close(); svc.close()
out(codes)""")
        self.assertEqual([200, 200], got["127.0.0.1"])
        self.assertLessEqual(set(got["192.168.0.9"]), {401, 403})

    def test_a_website_in_the_browser_of_this_machine(self):
        """It can send to 127.0.0.1, and the browser says where it comes from."""
        self.refused(Origin="https://evil.example")

    def test_menu_and_click(self):
        """What the app and localUI use."""
        status, menu = self.ui.http("GET", "/tray/menu")
        self.assertEqual(200, status)

        def ids(rows):
            return [i for r in rows for i in [r["id"], *ids(r.get("children", []))]]
        self.assertIn("proc:service:ruhe:stop", ids(menu["entries"]))
        status, got = self.ui.http("POST", "/tray/command",
                                   {"command": "menu", "args": {"id": "proc:service:ruhe:stop"}})
        self.assertEqual((200, True), (status, got.get("ok")), got)
        self.gone(self.pid, 12)

    def test_unknown_entry(self):
        _, got = self.ui.http("POST", "/tray/command", {"command": "menu", "args": {"id": "gibtsnicht"}})
        self.assertNotIn("ok", got)
        self.assertIn("gibtsnicht", got["error"])


if __name__ == "__main__":
    unittest.main()
