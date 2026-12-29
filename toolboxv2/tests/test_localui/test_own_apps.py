"""Own FastTB apps in the running UI: real server, real check process, own TB_HOME (localUI/own_apps.py)."""
import asyncio
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import time
import unittest
import urllib.error
import urllib.request
from pathlib import Path
from unittest.mock import patch

from toolboxv2.tb_core.localUI import own_apps
from toolboxv2.tb_core.localUI.problem import Problem
from toolboxv2.tb_web import FastTB

LAN = {"REMOTE_ADDR": "192.168.1.20"}


HOME = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)     # one for the file: the server keeps its store open


def tearDownModule():
    HOME.cleanup()


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, *a):
        return None


def http(url, method="GET", data=None):
    body = None if data is None else json.dumps(data).encode()
    r = urllib.request.Request(url, data=body, method=method, headers={"Content-Type": "application/json"} if body else {})
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect)
    try:
        with opener.open(r, timeout=20) as a:
            return a.status, a.read().decode(), a.headers
    except urllib.error.HTTPError as e:
        return e.code, e.read().decode(), e.headers


def until(want, limit=30):
    end = time.monotonic() + limit
    while not (got := want()):
        if time.monotonic() > end:
            raise AssertionError("not reached in time")
        time.sleep(0.05)
    return got


class Case(unittest.TestCase):

    def setUp(self):
        env = patch.dict(os.environ, {"TB_HOME": HOME.name, "TB_LOCAL_UI_PORT": "1"})
        env.start()
        self.addCleanup(env.stop)
        self.reset()
        self.addCleanup(self.reset)
        shutil.rmtree(own_apps.folder(), ignore_errors=True)
        for name in own_apps.published():
            own_apps._published().delete(name)

    @staticmethod
    def reset():
        """What a new process starts with."""
        own_apps._owner = None
        for package in own_apps._modules.values():
            own_apps._forget(package)
        for state in (own_apps._modules, own_apps._failed, own_apps._working):
            state.clear()

    def ui(self):
        app = FastTB("UI")
        app.inject_style = False                # like the isaa UI; the style file exists only after a build
        app.get("/")(lambda: "<p>UI</p>")
        app.get("/api/hello")(lambda: {"text": "UI"})
        own_apps.attach(app)
        app.serve(port=0, blocking=False)
        self.addCleanup(app.close)
        self.base = f"http://127.0.0.1:{app._server.effective_port}"
        return app

    def write(self, name, code, **files):
        folder = own_apps.folder() / name
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "app.py").write_text("from toolboxv2.tb_web import FastTB\napp = FastTB('T')\n" + code, encoding="utf-8")
        for file, text in files.items():
            (folder / file.replace("__", ".")).write_text(text, encoding="utf-8")

    def get(self, path, *a, **kw):
        return http(self.base + path, *a, **kw)


PAGE = "@app.get('/')\ndef index():\n    return '<p>%s</p>'\n"


class Mounting(Case):

    def test_everything_of_the_app_lives_below_its_address(self):
        self.ui()
        own_apps.create("notes", "Meine <Notizen>")
        result = own_apps.publish("notes")
        self.assertTrue(result["ok"], result)
        self.assertEqual(("/apps/notes/", self.base + "/apps/notes/"), (result["path"], result["url"]))

        self.assertIn("Meine &lt;Notizen&gt;", self.get("/apps/notes/")[1])
        self.assertEqual("Hello X", json.loads(self.get("/apps/notes/api/hello?name=X")[1])["text"])
        status, _, headers = self.get("/apps/notes/static/index.html")
        self.assertEqual((200, "no-cache"), (status, headers["Cache-Control"]))
        status, _, headers = self.get("/apps/notes")
        self.assertEqual((302, "/apps/notes/"), (status, headers["Location"]))
        self.assertEqual(("UI", "<p>UI</p>" in self.get("/")[1]), (json.loads(self.get("/api/hello")[1])["text"], True))
        self.assertEqual(404, self.get("/static/index.html")[0])
        self.assertEqual(404, self.get("/apps/notesx/")[0])

    def test_path_values_post_stream_and_websocket(self):
        app = self.ui()
        self.write("full", PAGE % "x" + """
from . import helper
@app.post('/api/add/{a}')
async def add(a: int, b: int):
    return {'sum': helper.add(a, b)}
@app.sse('/events')
async def events():
    yield {'n': 1}
@app.websocket('/ws/echo/{room}')
class Echo:
    async def on_message(self, payload, conn_id, session, request):
        return {'echo': payload, 'room': session['params']['room']}
""", helper__py="def add(a, b):\n    return a + b\n")
        result = own_apps.publish("full")
        self.assertTrue(result["ok"], result)
        self.assertEqual(5, json.loads(self.get("/apps/full/api/add/2", "POST", {"b": 3})[1])["sum"])
        self.assertIn('"n": 1', self.get("/apps/full/events")[1])

        async def talk():
            import aiohttp
            async with aiohttp.ClientSession() as s, s.ws_connect(self.base + "/apps/full/ws/echo/r1") as ws:
                await ws.send_json({"a": 1})
                return await ws.receive_json(timeout=10)
        self.assertEqual({"echo": {"a": 1}, "room": "r1"}, asyncio.run(talk()))
        self.assertIsNone(app.resolve_ws_route("/ws/echo/r1"))

    def test_only_this_machine_gets_in(self):
        from toolboxv2.tb_web import fasttb_handler, ws
        app = self.ui()
        self.write("mine", "app.auth = False\n" + PAGE % "geheim" + "@app.websocket('/ws/x')\nclass X:\n    pass\n")
        self.assertTrue(own_apps.publish("mine")["ok"])
        with patch.object(fasttb_handler, "is_localhost", return_value=False):
            for path in ("/apps/mine/", "/apps/mine"):
                status, text, _ = self.get(path)
                self.assertEqual((403, False), (status, "geheim" in text), path)
        session = type("S", (), {"is_authenticated": True})()
        gate = ws.WebSocketMessageHandler(None, app, None)
        self.assertEqual([True, False], [gate.resolve("/apps/mine/ws/x", session, local)[3] for local in (False, True)])

    def test_a_new_version_replaces_the_old_and_a_broken_one_does_not(self):
        app = self.ui()
        self.write("v", PAGE % "eins" + "app.get('/alt')(lambda: 'x')\n")
        self.assertTrue(own_apps.publish("v")["ok"])
        self.write("v", PAGE % "zwei!")
        self.assertTrue(own_apps.publish("v")["ok"])
        self.assertIn("zwei!", self.get("/apps/v/")[1])
        self.assertEqual(404, self.get("/apps/v/alt")[0])
        self.assertEqual(1, len([m for m in sys.modules if re.fullmatch(r"tb_own_app_v_\d+", m)]))

        self.write("v", "1 / 0\n")
        result = own_apps.publish("v")
        self.assertEqual((False, True), (result["ok"], "ZeroDivisionError" in result["errors"][0]), result)
        self.assertIn("zwei!", self.get("/apps/v/")[1])
        self.assertEqual(("running", True), tuple((i["state"], "ZeroDivision" in i["error"]) for i in own_apps.listing())[0])
        self.assertIn("own:v", {m["source"] for m in app.list_mounted()})

        # loads, but its page fails: only the check sees that
        self.write("v", "from toolboxv2.tb_web import FastTB\napp = FastTB('V')\napp.get('/')(lambda: 1 / 0)\n")
        self.assertFalse(own_apps.publish("v")["ok"])
        self.assertIn("zwei!", self.get("/apps/v/")[1])

    def test_requests_during_a_change_are_all_answered(self):
        app = self.ui()
        self.write("busy", PAGE % "da")
        self.assertTrue(own_apps.publish("busy")["ok"])
        stop, seen = [], []

        def ask():
            while not stop:
                seen.append((self.get("/apps/busy/")[0], self.get("/api/hello")[0]))
        import threading
        threads = [threading.Thread(target=ask) for _ in range(4)]
        [t.start() for t in threads]
        for _ in range(60):
            own_apps._mount("busy")
        stop.append(1)
        [t.join() for t in threads]
        self.assertGreater(len(seen), 10)
        self.assertEqual({(200, 200)}, set(seen))
        self.assertEqual(1, len([r for r in app._routes if r.path == "/apps/busy/"]))


class Remembering(Case):

    def test_published_apps_come_back_and_a_broken_one_is_skipped(self):
        for name in ("good", "bad", "gone", "private"):
            self.write(name, PAGE % name)
        for name in ("good", "bad", "gone"):
            result = own_apps.publish(name)
            self.assertEqual((True, None), (result["ok"], result["url"]), result)
        self.write("bad", "import no_such_package\n")
        (own_apps.folder() / "gone" / "app.py").unlink()
        self.reset()

        self.ui()
        states = until(lambda: (s := {i["name"]: i for i in json.loads(self.get("/api/apps")[1])["apps"]})
                       and all(i["state"] != "checking" for i in s.values()) and s)
        self.assertEqual({"good": "running", "bad": "failed", "gone": "failed", "private": "off"},
                         {n: i["state"] for n, i in states.items()})
        self.assertIn("no_such_package", states["bad"]["error"])
        self.assertEqual((200, 404, 404), tuple(self.get(f"/apps/{n}/")[0] for n in ("good", "bad", "private")))

    def test_the_list_of_the_ui_publishes_and_removes(self):
        self.ui()
        self.write("a", PAGE % "a")
        self.assertEqual(200, self.get("/api/apps/a/publish", "POST")[0])
        until(lambda: json.loads(self.get("/api/apps")[1])["apps"][0]["state"] == "running")
        self.assertEqual(200, self.get("/api/apps/a/unpublish", "POST")[0])
        self.assertEqual(404, self.get("/apps/a/")[0])
        self.assertEqual([], own_apps.published())
        self.assertTrue((own_apps.folder() / "a" / "app.py").exists())
        self.assertEqual(404, self.get("/api/apps/nope/publish", "POST")[0])
        self.assertEqual(409, self.get("/api/apps/a/mount", "POST")[0])

    def test_another_process_publishes_into_the_running_ui(self):
        self.ui()
        self.write("far", PAGE % "fern")
        code = ("import json; from toolboxv2.tb_core.localUI import own_apps as o; r = o.publish('far');"
                "print('\\n' + json.dumps([r['ok'], r['url'], r['errors']]), flush=True)")
        env = {**os.environ, "TB_LOCAL_UI_PORT": self.base.rpartition(":")[2]}
        out = subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)
        self.assertIn(json.dumps([True, self.base + "/apps/far/", []]), out.stdout, out.stderr[-800:])
        self.assertIn("fern", self.get("/apps/far/")[1])


class Checking(Case):

    def test_every_mistake_is_named_with_its_line(self):
        cases = {
            "syntax": ("def (:\n", "app.py:3"),
            "missing": ("import no_such_package\n", "no_such_package"),
            "noapp": ("app = 1\n", "FastTB("),
            "noroot": ("app.get('/x')(lambda: 1)\n", '@app.get("/")'),
            "page": ("@app.get('/')\ndef index():\n    return {}['weg']\n", "'weg' (app.py:5)"),
            "second": (PAGE % "x" + "@app.get('/api/x')\ndef x():\n    raise ValueError('KAPUTT')\n", "GET /api/x: ValueError: KAPUTT"),
            "exits": ("import os\nos._exit(3)\n", "3)"),
            "link": (PAGE % "<script>fetch(\"/api/x\")</script>" + "app.get('/api/x')(lambda: 1)\n", "app.py:5: /api/x"),
            "socket": (PAGE % "x" + "S = \"new WebSocket('ws://' + location.host + '/ws/x')\"\n"
                       "@app.websocket('/ws/x')\nclass X: pass\n", "/ws/x"),
            "leaves": ("app.get('/')(lambda: (302, {'Location': '/start'}, b''))\n", "/start"),
        }
        for name, (code, _) in cases.items():
            self.write(name, code)
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(4) as pool:
            found = dict(zip(cases, pool.map(own_apps.check, cases)))
        for name, (_, want) in cases.items():
            self.assertIn(want, "\n".join(found[name]["errors"]), name)

    def test_what_is_no_mistake(self):
        self.write("fine", PAGE % "<a href=\"/\">UI</a><a href=\"/other\">y</a><script src=\"//cdn/x.js\"></script>" + """
@app.get('/api/one/{id}')
def one(id): raise ValueError('needs an id')
@app.get('/api/search')
def search(q): raise ValueError('needs q')
@app.get('/closed')
def closed(): return 404, {'error': 'x'}
@app.sse('/events')
async def events():
    while True:
        yield 1
if __name__ == '__main__':
    app.serve()
""")
        found = own_apps.check("fine")
        self.assertEqual(([], ["/", "/closed", "/events"]), (found["errors"], found["pages"]))
        self.assertEqual(1, len(found["warnings"]), found)

    def test_an_app_that_blocks_is_given_up(self):
        self.write("hangs", "import time; time.sleep(60)\n")
        with patch.object(own_apps, "CHECK_S", 3):
            self.assertIn("3", own_apps.check("hangs")["errors"][0])

    def test_names_stay_in_their_folder(self):
        for name in ("../x", "a/b", "A", "1a", "", "a.b", "x" * 41, None, "a\n"):
            for do in (own_apps.create, own_apps.publish, own_apps.unpublish):
                with self.assertRaises(Problem, msg=repr(name)):
                    do(name)
        own_apps.create("once")
        with self.assertRaises(Problem):
            own_apps.create("once")


if __name__ == "__main__":
    unittest.main()
