"""What a stranger in the network reaches in the real apps (tb_web specs.md §5): real server, real requests."""
import re
import threading
import unittest
from http.server import HTTPServer
from pathlib import Path
from types import SimpleNamespace

from toolboxv2.tb_web.tests._helpers import http, lan_ip
from toolboxv2.tb_web.tests.test_access import AccessCase
from toolboxv2.utils.clis.cli_worker_manager import ManagerAPI, _port

ROOT = Path(__file__).resolve().parents[2]
SETUP = '''
from toolboxv2.mods.Kurse.app import app as kurse
from toolboxv2.mods.isaa.extras.live_obs_server import app as obs
from toolboxv2.tb_core.localUI.tray_api import mount_tray_api, register_command_handler
assert not app.mount_app(kurse, "/kurse", "k")
assert not app.mount_app(obs, "/obs", "o")
mount_tray_api(app)
register_command_handler("probe", lambda: "done")
'''


class OpenDoorsTest(AccessCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p.do(SETUP)
        cls.lan = lan_ip()

    def bearer(self, name):
        return {"Authorization": f"Bearer {self.token[name]}"}

    def test_agent_runs_are_not_for_strangers(self):
        self.assertEqual(self.ws_code("/ws/live_obs", host=self.lan), 1008)
        self.assertIsNone(self.ws_code("/ws/live_obs", host=self.lan, headers=self.bearer("nutzer")))
        self.assertIsNone(self.ws_code("/ws/live_obs"))

    def test_no_app_opens_a_ws_by_its_name(self):
        """The prefix `open` lets everybody in. Whoever wants that says auth=False."""
        found = [f"{f.relative_to(ROOT)}: {m[0]}" for top in ("mods", "flows", "tb_core", "utils")
                 for f in (ROOT / top).rglob("*.py") if "tests" not in f.parts
                 for m in re.finditer(r"websocket\(\s*[\"'][^\"']*/open[^\"'/]*[\"']",
                                      f.read_text(encoding="utf-8", errors="replace"))]
        self.assertEqual(found, [])

    def test_course_page_gets_its_script(self):
        page = http(self.port, "/l/x", host=self.lan)
        self.assertEqual(page.status, 200)
        for src in re.findall(r'src="(/[^"]+)"', page.text):
            got = http(self.port, src, host=self.lan)
            self.assertEqual((got.status, got.headers["Content-Type"].split(";")[0]), (200, "text/javascript"), src)
        self.assertEqual(http(self.port, "/static/coach.html", host=self.lan).status, 401)

    def test_tray_commands_only_from_this_machine(self):
        ask = lambda **kw: http(self.port, "/tray/command", data={"command": "probe"}, **kw)
        self.assertEqual(ask().json, {"ok": True, "result": "done"})
        for name, wanted in ((None, 401), ("nutzer", 403), ("admin", 403)):
            self.assertEqual(ask(host=self.lan, token=self.token[name]).status, wanted, name)

    def test_validate_session_without_token_is_a_clean_no(self):
        got = http(self.port, "/api/CloudM.Auth/validate_session", host=self.lan)
        self.assertIn("No token provided", got.text)
        self.assertNotIn("attribute", got.text)

    def test_minu_does_not_collect_sessions(self):
        self.p.do('''
            from toolboxv2.mods.Minu.minu_bridge import MinuBridge
            m = MinuBridge(app); m.MAX_SESSIONS = 3
            a = m._session("a")
            for n in range(5): m._session(str(n)); assert m._session("a") is a
        ''')
        self.assertEqual(self.p("list(m._sessions)"), ["3", "4", "a"])


class ManagerInputTest(unittest.TestCase):

    def test_scale_takes_only_known_kinds_and_numbers(self):
        api = type("API", (ManagerAPI,), {"manager": SimpleNamespace(cluster_secret="s")})
        server = HTTPServer(("127.0.0.1", 0), api)
        self.addCleanup(server.server_close)
        self.addCleanup(server.shutdown)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        for body in ({"type": "ws", "count": 1}, {"type": "web", "count": "x"}):
            got = http(server.server_port, "/admin/manager/api/scale", data=body, headers={"X-Cluster-Secret": "s"})
            self.assertEqual((got.status, got.json["status"]), (400, "error"), body)

    def test_port_of_a_node_is_a_number(self):
        self.assertEqual([_port(None), _port("8000")], [0, 8000])
        for bad in ("80; } server {", 70000, -1):
            with self.assertRaises(ValueError):
                _port(bad)


if __name__ == "__main__":
    unittest.main()
