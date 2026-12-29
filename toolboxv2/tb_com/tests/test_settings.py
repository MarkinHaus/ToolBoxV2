"""specs.md §11: Manifest-Block `com:` (tb_manifest kennt ihn, strict eingeschlossen)."""
import unittest

from ._helpers import ComCase

LOAD = "__import__('toolboxv2.tb_manifest', fromlist=['x']).get_manifest().com"


class SettingsTest(ComCase):

    def test_defaults(self):
        a, = self.spawn(self.home(), "a")
        self.assertEqual(a(f"{LOAD}.model_dump()"), {
            "listen": "local", "port": 0, "relay": "", "dead_s": 10, "max_message": 1 << 20, "queue": 1000,
            "allow": {"run": [], "channel": [], "stream": []}, "nodes": {}})

    def test_values(self):
        a, = self.spawn(self.home(dead_s=3, queue=7, max_message=5000), "a")
        self.assertEqual(a(f"[{LOAD}.dead_s, {LOAD}.queue, {LOAD}.max_message]"), [3, 7, 5000])

    def test_wrong_values_are_loud(self):
        for i, bad in enumerate(({"listen": "welt"}, {"port": 70000}, {"dead_s": 0}, {"queue": -1},
                                 {"nodes": {"x": {"key": "kurz"}}}, {"tippfehler": 1})):
            with self.assertRaises(AssertionError, msg=bad) as cm:
                self.spawn(self.home(f"h{i}", **bad), "a")
            self.assertIn("ManifestValidationError", str(cm.exception), bad)

    def test_writing_nodes_keeps_the_rest_of_the_file(self):
        h = self.home(queue=77)
        self.manifest(h, {"queue": 77}, mods={"installed": {"X": "1"}})
        a, = self.spawn(h, "a")
        b, = self.spawn(self.home("hb"), "b")
        self.pair(a, b)
        import yaml
        raw = yaml.safe_load((h / "tb-manifest.yaml").read_text(encoding="utf-8"))
        self.assertEqual((raw["mods"], raw["com"]["queue"], len(raw["com"]["nodes"])),
                         ({"installed": {"X": "1"}}, 77, 1))

    def test_remote_manifest_cannot_let_anybody_in(self):
        """Ein entferntes Manifest darf Grenzen setzen, aber keine Nodes zulassen."""
        import http.server
        import threading
        body = (f"manifest_version: '1.0.0'\napp: {{name: T}}\n"
                f"com:\n  queue: 55\n  nodes:\n    fremd: {{key: {'B' * 43}, run: ['*']}}\n").encode()

        class H(http.server.BaseHTTPRequestHandler):
            def do_GET(self):
                self.send_response(200)
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *a):
                pass
        srv = http.server.HTTPServer(("127.0.0.1", 0), H)
        threading.Thread(target=srv.serve_forever, daemon=True).start()
        self.addCleanup(srv.server_close)
        self.addCleanup(srv.shutdown)
        h = self.home()
        self.manifest(h, None, remote={"url": f"http://127.0.0.1:{srv.server_port}", "access_code": "x"})
        a, = self.spawn(h, "a")
        self.assertEqual(a(f"{LOAD}.queue"), 55, "Gegenprobe: das entfernte Manifest gilt sonst")
        self.assertEqual(a("com.status()['nodes']"), [])


if __name__ == "__main__":
    unittest.main()
