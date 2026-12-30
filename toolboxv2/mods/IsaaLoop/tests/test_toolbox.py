"""IsaaLoop as a part of the ToolBox: `tb isaa-loop`, `tb -c IsaaLoop …`, the local UI (specs T94-T98)."""
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import LoopTest, submit, until, value          # noqa: E402
from toolboxv2.tb_core.localUI.tests._helpers import UI      # noqa: E402

FUNCTIONS = {"check", "start", "resume", "status", "pause", "stop", "apply", "ui"}


class Case(LoopTest):
    def tb(self, *args, code=0, **env):
        import subprocess
        r = subprocess.run([sys.executable, "-m", "toolboxv2", *map(str, args)], cwd=self.e.root, env=self.e.env(**env),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", timeout=90)
        out = r.stdout + r.stderr
        self.assertEqual(code, r.returncode, out[-3000:])
        return out


class Terminal(Case):
    def test_the_command(self):
        self.assertIn("Es gibt noch keinen Lauf", self.tb("isaa-loop", "status"))
        self.assertIn("isaa-loop", self.tb("help"))

    def test_functions(self):
        self.e.model([value(5), submit()])
        self.e.package(self.e.project())
        # a relative path is the one of the terminal
        self.tb("-c", "IsaaLoop", "start", "--kwargs", "package=paket", "model=openai/loop", "rounds=1")
        done = until(lambda: (s := self.e.status())["state"] == "fertig" and s, 60)
        out = self.tb("-c", "IsaaLoop", "status")
        self.assertIn(done["id"], out)
        self.assertIn("loop/", self.tb("-c", "IsaaLoop", "apply"))
        self.assertIn("nix", self.tb("-c", "IsaaLoop", "start", "--kwargs", "package=nix", "model=openai/loop", code=1))
        listed = self.tb("-c", "IsaaLoop")              # all of them, without a function
        self.assertEqual(set(), {f for f in FUNCTIONS if f not in listed})


class Local(Case):
    def test_local_ui(self):
        self.e.model([value(5), submit()])
        package = self.e.package(self.e.project())

        class Home:
            root, cmd = self.e.root, staticmethod(lambda *a: [sys.executable, "-m", "toolboxv2", *map(str, a)])
            env = staticmethod(lambda: self.e.env(FASTMODEL="openai/loop", COMPLEXMODEL="openai/loop"))
        ui = UI(Home)
        self.addCleanup(ui.stop)
        ui.ready()
        items = ui.get("catalog")["items"]
        self.assertEqual({f"IsaaLoop.{f}" for f in FUNCTIONS},
                         {i["name"] for i in items if i["kind"] == "function" and i["mod"] == "IsaaLoop"})
        self.assertEqual(["IsaaLoop"], [i["name"] for i in items if i["kind"] == "app" and "loop" in i["name"].lower()])
        entry = next(e for e in ui.get("cli")["entries"] if e["id"] == "isaa-loop start")     # the terminal menu reads the same
        self.assertEqual("isaa", entry["feature"]["name"])
        self.assertIn("rounds", [f["dest"] for f in entry["fields"]])

        # Next to isaa, that has addresses of the same names
        self.assertTrue(ui.post("run", kind="app", name="isaa")["url"])
        self.assertEqual("/isaaloop", ui.post("run", kind="app", name="IsaaLoop")["url"])
        status, _, page = ui.raw("GET", "/isaaloop")
        self.assertEqual((200, True), (status, b"/isaaloop/api" in page))
        began = ui.http("POST", "/isaaloop/api/runs", {"package": str(package), "model": "openai/loop"})
        self.assertEqual(200, began[0], began)
        # Mounted again, it still knows what it started
        ui.post("unmount", source="app:IsaaLoop")
        self.assertEqual(404, ui.raw("GET", "/isaaloop/api/runs")[0])
        ui.post("run", kind="app", name="IsaaLoop")
        got = ui.http("GET", "/isaaloop/api/runs")[1]
        self.assertIn(began[1]["id"], [*got["started"], *(s["id"] for s in got["starts"])])
        run = until(lambda: (r := ui.http("GET", "/isaaloop/api/runs")[1]["runs"]) and r[0]["state"] == "fertig" and r[0], 60)
        self.assertEqual(5, run["best"]["score"])

        self.assertEqual([run["id"]], [r["id"] for r in ui.run("function", "IsaaLoop.status")["output"]["value"]])

    def test_a_server_that_others_reach(self):
        """The mounted app starts programs: only for this computer, whoever serves it."""
        from toolboxv2.mods.IsaaLoop.web import app
        from toolboxv2.tb_web.request import ParsedRequest
        import asyncio
        import inspect
        self.assertGreater(len(app._routes), 10)
        for route in app._routes:
            for environ in ({"REMOTE_ADDR": "10.0.0.7", "HTTP_HOST": "localhost"},
                            {"REMOTE_ADDR": "127.0.0.1", "HTTP_HOST": "localhost", "HTTP_X_FORWARDED_FOR": "10.0.0.7"},
                            {"REMOTE_ADDR": "127.0.0.1", "HTTP_HOST": "boese.example"}):
                request = object.__new__(ParsedRequest)
                request.environ = environ
                with self.subTest(route.path):
                    self.assertIn("request", inspect.signature(route.handler).parameters)
                    self.assertEqual(403, asyncio.run(route.handler(request=request))[0])


if __name__ == "__main__":
    unittest.main()
