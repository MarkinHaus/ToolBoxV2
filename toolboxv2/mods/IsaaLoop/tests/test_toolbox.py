"""IsaaLoop as a part of the ToolBox: `tb -c IsaaLoop …`, the local UI (specs T94-T98)."""
import os
import shlex
import subprocess
import sys
import threading
import unittest
from pathlib import Path

if sys.platform != "win32":
    import pty

sys.path.insert(0, str(Path(__file__).parent))
from loop_env import LoopTest, submit, until, value          # noqa: E402
from test_generator import say                               # noqa: E402
from toolboxv2.mods.IsaaLoop.package import command          # noqa: E402
from toolboxv2.tb_core.localUI.tests._helpers import UI      # noqa: E402

FUNCTIONS = {"new", "check", "start", "resume", "status", "pause", "stop", "apply", "ui"}


def _read(fd):
    try:
        return os.read(fd, 4096)
    except OSError:                                              # Linux: the other end is gone
        return b""


class Case(LoopTest):
    def tb(self, *args, code=0, **env):
        r = subprocess.run([sys.executable, "-m", "toolboxv2", *map(str, args)], cwd=self.e.root, env=self.e.env(**env),
                           stdin=subprocess.DEVNULL, capture_output=True, text=True, encoding="utf-8", timeout=90)
        out = r.stdout + r.stderr
        self.assertEqual(code, r.returncode, out[-3000:])
        return out


class Terminal(Case):
    def test_a_mod_like_the_others(self):
        self.assertNotIn("isaa-loop", self.tb("help").lower())      # no command of its own
        self.assertIn("Terminal", self.tb("-c", "IsaaLoop", "new", "paket", code=1))

    @unittest.skipIf(sys.platform == "win32", "pty")
    def test_the_talk_in_a_terminal(self):
        """The command that the program itself names, pasted into a terminal; the folder has a space."""
        self.e.model([say("FRAGE-EINS")])
        line = shlex.split(command("new", self.e.root / "mein paket", "openai/loop"))
        ours, theirs = pty.openpty()
        p = subprocess.Popen([sys.executable, "-m", "toolboxv2", *line[1:]], cwd=self.e.root, env=self.e.env(),
                             stdin=theirs, stdout=theirs, stderr=theirs)
        os.close(theirs)
        self.addCleanup(p.kill)
        seen, text = "", iter(("ziel\n", "\x04"))       # Ctrl+D
        for mark in ("Was soll besser werden?", "FRAGE-EINS"):
            while mark not in seen or not seen.endswith("> "):
                seen += os.read(ours, 4096).decode(errors="replace")
            os.write(ours, next(text).encode())
        threading.Thread(target=lambda: [None for _ in iter(lambda: _read(ours), b"")], daemon=True).start()
        self.assertEqual(1, p.wait(60))
        self.assertTrue((self.e.root / "mein paket").is_dir())

    def test_functions(self):
        self.e.model([value(5), submit()])
        self.e.package(self.e.project())
        # a relative path is the one of the terminal
        self.tb("-c", "IsaaLoop", "start", "paket", "--kwargs", "model=openai/loop", "rounds=1")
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
