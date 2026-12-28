"""specs.md §3 und §13: wovon tb_web abhaengt, was ein Import ausloest, wie die App hineinkommt."""
import ast
import json
import subprocess
import sys

from ._helpers import TB_PKG_DIR, WebCase, environment

_STUB = ("import json, sys, types; p = types.ModuleType('toolboxv2'); p.__path__ = [sys.argv[1]]; "
         "sys.modules['toolboxv2'] = p; from toolboxv2 import tb_web\n")


class IsolationTest(WebCase):

    def alone(self, code):
        """tb_web ohne die uebrige ToolBox laden."""
        r = subprocess.run([sys.executable, "-I", "-c", _STUB + code, str(TB_PKG_DIR)], text=True,
                           capture_output=True, timeout=60, env=environment(self.home), cwd=str(self.tmp))
        self.assertEqual(r.returncode, 0, r.stderr)
        return json.loads(r.stdout.splitlines()[-1])

    def test_full_use_loads_only_tb_modules(self):
        """Server, WS-Verteiler, Laeufe und nginx laufen; geladen ist nur, was specs §3 erlaubt."""
        got = self.alone(
            "import json, urllib.request\n"
            "class App: \n"
            "    functions = {}\n"
            "    def get_mod(self, n): return None\n"
            "tb_web.wire(get_app=App, request_type=dict)\n"
            "app = tb_web.FastTB('x')\n"
            "@app.get('/a')\n"
            "def a(): return {'a': 1}\n"
            "@app.background('b')\n"
            "async def b(run): return 1\n"
            "s = app.serve(port=0, blocking=False)\n"
            "assert urllib.request.urlopen(f'http://127.0.0.1:{s.effective_port}/a').status == 200\n"
            "import asyncio; assert asyncio.run(app.runs.start('b').wait(10)) == 1\n"
            "tb_web.bg.desired(1); tb_web.nginx.NginxManager\n"
            "app.close()\n"
            "print(json.dumps(sorted({m.split('.')[1] for m in sys.modules if m.startswith('toolboxv2.')})))")
        self.assertEqual(got, ["tb_com", "tb_data", "tb_logger", "tb_manifest", "tb_web"])

    def test_no_forbidden_import_anywhere(self):
        """Auch nicht lazy, in einem Zweig, den kein Test betritt."""
        allowed, bad, files = {"tb_web", "tb_com", "tb_data", "tb_logger", "tb_manifest"}, [], 0
        for f in TB_PKG_DIR.joinpath("tb_web").glob("*.py"):
            files += 1
            for n in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
                names = []
                if isinstance(n, ast.Import):
                    names = [a.name for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.level >= 2:
                    names = ["toolboxv2." + (n.module or a.name) for a in n.names]
                elif isinstance(n, ast.ImportFrom) and n.level == 0:
                    names = [f"{n.module}.{a.name}" for a in n.names] if n.module == "toolboxv2" else [n.module]
                bad += [f"{f.name}:{n.lineno} {m}" for m in names
                        if m.split(".")[0] == "toolboxv2" and (m.split(".") + [""])[1] not in allowed]
        self.assertGreater(files, 10)
        self.assertEqual(bad, [])

    def test_import_opens_no_port_and_no_heavy_module(self):
        """B7: ein Import startet nichts. aiohttp, tb_com und tb_data kommen erst bei Gebrauch."""
        got = self.alone(
            "import socket, threading\n"
            "binds = []; old = socket.socket.bind\n"
            "socket.socket.bind = lambda s, a: (binds.append(a), old(s, a))\n"
            "light = [m for m in ('aiohttp', 'zmq', 'cryptography') if m in sys.modules]\n"
            "app = tb_web.FastTB('x')\n"
            "@app.websocket('/ws/a')\n"
            "class A: pass\n"
            "@app.service('s')\n"
            "async def s(run): pass\n"
            "print(json.dumps([light, binds, threading.active_count()]))")
        self.assertEqual(got, [[], [], 1])

    def test_not_wired_names_the_fix(self):
        got = self.alone(
            "app = tb_web.FastTB('x')\n"
            "try: app.serve(port=0, blocking=False)\n"
            "except tb_web.NotWired as e: print(json.dumps(str(e)))")
        self.assertIn("wire(", got)
        self.assertIn("app_instance", got)

    def test_given_app_wins_over_get_app(self):
        got = self.alone(
            "class App:\n"
            "    functions = {}\n"
            "    def get_mod(self, n): return None\n"
            "class Other(App): pass\n"
            "tb_web.wire(get_app=Other, request_type=dict)\n"
            "mine = App(); app = tb_web.FastTB('x', app_instance=mine)\n"
            "app.serve(port=0, blocking=False)\n"
            "print(json.dumps([hasattr(mine, 'ws_send'), type(app.app_instance).__name__])); app.close()")
        self.assertEqual(got, [True, "App"])

    def test_every_error_is_a_web_error(self):
        names = ["NotWired", "UnknownRun", "WorkerLost", "RunLost", "RunTimeout", "RunCancelled"]
        got = self.alone(f"print(json.dumps([n for n in {names!r} "
                         "if not issubclass(getattr(tb_web, n), tb_web.WebError)]))")
        self.assertEqual(got, [])

    def test_toolbox_wires_itself(self):
        """`import toolboxv2` genuegt: FastTB ohne app_instance bekommt die echte App."""
        r = subprocess.run(
            [sys.executable, "-c",
             "from toolboxv2.tb_web import FastTB\n"
             "from toolboxv2 import get_app\n"
             "a = FastTB('x'); a.serve(port=0, blocking=False)\n"
             "print('SAME', a.app_instance.id == get_app().id); a.close()"],
            capture_output=True, text=True, timeout=60, cwd=str(self.tmp),
            env={**environment(self.home), "PYTHONPATH": str(TB_PKG_DIR.parent)})
        self.assertIn("SAME True", r.stdout, r.stderr)
