"""Starten wie der Nutzer: `tb local-ui` (specs E2, E4, §7)."""
import http.server
import threading
import unittest

from ._helpers import UI, Home, free_port, wait_for


class StartTest(unittest.TestCase):

    def setUp(self):
        self.home = Home(samples=False)
        self.addCleanup(self.home.close)

    def ui(self, **kw):
        ui = UI(self.home, **kw)
        self.addCleanup(ui.stop)
        return ui

    def test_opens_browser_without_login(self):
        """E4: Profil local, kein Konto; trotzdem kommt sofort die UI, keine Anmeldung."""
        ui = self.ui(browser=True).ready()
        url = f"http://127.0.0.1:{ui.port}"
        wait_for(self.home.opened, 10, "Browser geoeffnet")
        self.assertEqual(url, self.home.opened()[0].rstrip("/"))
        self.assertIn(url, ui.text())
        status, head, body = ui.raw("GET", "/")
        self.assertEqual(200, status)
        self.assertIn("text/html", head.get("Content-Type", ""))
        self.assertIn(b"data-view", body)
        self.assertEqual(200, ui.raw("GET", "/api/local/catalog")[0])

    def test_first_start_shows_setup(self):
        (self.home.path / "tb-manifest.yaml").unlink()
        ui = self.ui().ready()
        status, head, _ = ui.raw("GET", "/")
        self.assertIn(status, (302, 303, 307))
        self.assertTrue(head["Location"].endswith("/setup"), head)
        self.assertEqual(200, ui.raw("GET", "/setup")[0])

    def test_second_start_only_opens_browser(self):
        ui = self.ui().ready()
        p = self.home.tb("local-ui", "--port", ui.port)
        self.assertEqual(0, p.returncode, p.stdout + p.stderr)
        self.assertIn(f"http://127.0.0.1:{ui.port}", p.stdout)
        wait_for(self.home.opened, 10, "Browser geoeffnet")
        self.assertIsNone(ui.proc.poll())

    def test_port_taken_by_something_else(self):
        """Fremdes Programm auf dem Wunschport bleibt unberuehrt; die UI nimmt den naechsten freien."""
        port = free_port()
        srv = http.server.ThreadingHTTPServer(("127.0.0.1", port), http.server.SimpleHTTPRequestHandler)
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        ui = self.ui(port=port)

        def printed():
            import re
            m = re.search(r"http://127\.0\.0\.1:(\d+)", ui.text())
            return m and int(m[1])
        ui.port = wait_for(printed, 60, "URL im Terminal")
        self.assertNotEqual(port, ui.port)
        ui.ready()

    def test_word_ui_in_other_commands_is_not_caught(self):
        """W1: `tb -c isaa ui` darf nicht die localUI starten."""
        p = self.home.tb("-c", "CloudM", "ui")
        self.assertNotIn("/api/local", p.stdout)
        self.assertEqual([], self.home.opened())


class SurfaceTest(unittest.TestCase):
    """E2: Alle lokalen Einstiege zeigen dieselbe UI."""

    def test_launch_ui_and_desktop_worker(self):
        for start in ("from toolboxv2 import get_app\nfrom toolboxv2.init_onboarding import launch_ui\n"
                      "launch_ui(get_app('t'), prefer='web', port={port})",
                      "import sys\nsys.argv = ['x', '--http-port', '{port}', '--no-ws']\n"
                      "from toolboxv2.tb_core.localUI.desktop import main\nmain()",
                      # `tb gui build` packs the file as a script, not as a module
                      "import runpy, sys\nsys.argv = ['x', '--http-port', '{port}']\n"
                      "import toolboxv2.tb_core.localUI as m\n"
                      "runpy.run_path(m.__path__[0] + '/desktop.py', run_name='__main__')"):
            with self.subTest(start.splitlines()[-1]):
                home = Home(samples=False)
                self.addCleanup(home.close)
                port = free_port()
                code = start.format(port=port)
                home.cmd = lambda *a, code=code: [__import__("sys").executable, "-c", code]
                ui = UI(home, port=port)
                self.addCleanup(ui.stop)
                ui.ready()
                self.assertEqual(200, ui.raw("GET", "/tray/state")[0], "Tray braucht seine Schnittstelle weiter")

    def test_installed_desktop_app_comes_first(self):
        from unittest import mock
        from toolboxv2.init_onboarding import launch_ui
        from toolboxv2.utils.clis import tauri_cli
        with mock.patch.object(tauri_cli, "get_installed_app_path", return_value="/app"), \
                mock.patch.object(tauri_cli, "run_app", autospec=True) as run:
            self.assertEqual(launch_ui(None, prefer="tauri", port=8467), "tauri")
        self.assertEqual(run.call_args.kwargs["http_port"], 8467)


if __name__ == "__main__":
    unittest.main()
