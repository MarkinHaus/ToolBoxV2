"""specs.md §10: die erzeugte Datei auf einem frischen, echten nginx vor zwei echten Web-Workern."""
import collections
import concurrent.futures
import shutil
import subprocess
import unittest
from pathlib import Path

from ._helpers import WebCase, Ws, free_port, http, lan_ip

NGINX = shutil.which("nginx")


@unittest.skipUnless(NGINX, "nginx fehlt: specs §10 hier nicht pruefbar")
class NginxCase(WebCase):
    SETUP, OWN_APP = "", False

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.port = free_port()
        cls.home = cls.make_home("ng", nginx={"enabled": True, "listen_port": cls.port, "server_name": "localhost",
                                              "rate_limit_rate": "10r/s", "rate_limit_burst": 20})
        root = cls.tmp / "dist"
        (root / "web" / "assets").mkdir(parents=True)
        for name, text in {"index.html": "<p>Start</p>", "main-5d3f7ed2aa.js": "1", "app.js": "2",
                           "web/assets/login.html": "Anmeldung"}.items():
            (root / name).write_text(text)
        base = cls._two_free_ports()
        cls.a, cls.b = cls.spawn(2, home=cls.home)
        for p in (cls.a, cls.b):
            p.do(cls.SETUP)
        cls.a.serve(host="127.0.0.1", port=base)
        cls.b.serve(host="127.0.0.1", port=base + 1)
        site = cls.a("tb_web.nginx.NginxManager(tb_web.settings.load())"
                     f".generate_site_config(2, {base}, static_root={str(root)!r}, own_app={cls.OWN_APP})")
        cls.start_nginx(site)

    @staticmethod
    def _two_free_ports():
        import socket
        while True:
            p = free_port()
            with socket.socket() as s:
                try:
                    s.bind(("127.0.0.1", p + 1))
                    return p
                except (OSError, OverflowError):
                    continue

    @classmethod
    def start_nginx(cls, site):
        """Frisch: nur das Noetigste drumherum, wie nginx es mitbringt."""
        d = cls.tmp / "nginx"
        d.mkdir()
        (d / "site.conf").write_text(site)
        user = "user root;\n" if Path("/root").exists() and __import__("os").getuid() == 0 else ""
        temps = "".join(f"  {k}_temp_path {d}/{k};\n" for k in ("client_body", "proxy", "fastcgi", "uwsgi", "scgi"))
        (d / "nginx.conf").write_text(
            f"{user}daemon off;\npid {d}/pid;\nerror_log {d}/error.log;\nevents {{ worker_connections 512; }}\n"
            f"http {{\n  types {{ text/html html; application/javascript js; }}\n  access_log off;\n{temps}"
            f"  include {d}/site.conf;\n}}\n")
        cls.conf = ["-e", str(d / "error.log"), "-p", str(d), "-c", str(d / "nginx.conf")]
        t = subprocess.run([NGINX, "-t", *cls.conf], capture_output=True, text=True, timeout=20)
        if t.returncode:
            raise AssertionError(f"N1: nginx nimmt die Datei nicht:\n{t.stderr}")
        cls.warnings = [line for line in t.stderr.splitlines() if "[warn]" in line]
        p = subprocess.Popen([NGINX, *cls.conf], stderr=subprocess.DEVNULL)
        cls.addClassCleanup(lambda: (p.terminate(), p.wait(10)))
        cls.until(cls, lambda: cls.up(), 10, "nginx antwortet")

    @classmethod
    def up(cls):
        try:
            return http(cls.port, "/").status == 200
        except OSError:
            return False


class NginxTest(NginxCase):

    def test_n1_starts_without_warnings(self):
        self.assertEqual(self.warnings, [])

    def test_n2_too_many_is_429_as_json(self):
        with concurrent.futures.ThreadPoolExecutor(20) as ex:
            got = [*ex.map(lambda _: http(self.port, "/api/ping"), range(60))]
        count = collections.Counter(a.status for a in got)
        self.assertEqual(set(count), {200, 429}, count)
        self.assertGreater(count[200], 15)
        self.assertEqual(next(a for a in got if a.status == 429).json["error"], "TooManyRequests")

    def test_n3_websockets_spread_over_both_workers(self):
        """20 Verbindungen auf denselben Pfad: heute landen alle auf einem Worker."""
        all_ = [Ws(self.port, "/ws/frei", headers={"Origin": f"http://localhost:{self.port}"}) for _ in range(20)]
        for i, ws in enumerate(all_):
            ws.send(i)
            self.assertEqual(ws.recv()["echo"], i)
        got = collections.Counter(pid for pid, _ in self.notes("ws_auf", self.home))
        for ws in all_:
            ws.close()
        self.assertEqual(set(got), {self.a.pid, self.b.pid})
        self.assertGreaterEqual(min(got.values()), 7, got)

    def test_n4_security_headers_on_every_answer(self):
        for path in ("/", "/app.js", "/main-5d3f7ed2aa.js", "/health", "/gibtsnicht", "/wer", "/web/assets/login.html"):
            h = http(self.port, path).headers
            with self.subTest(path):
                self.assertEqual([h.get_all("X-Frame-Options"), h.get_all("X-Content-Type-Options"),
                                  h.get_all("Referrer-Policy")],
                                 [["SAMEORIGIN"], ["nosniff"], ["strict-origin-when-cross-origin"]])
                self.assertNotIn("/", h["Server"] or "")

    def test_n5_scripts_are_fresh_after_an_update(self):
        cache = {p: http(self.port, p).headers.get_all("Cache-Control")
                 for p in ("/", "/app.js", "/main-5d3f7ed2aa.js")}
        self.assertEqual(cache["/"], ["no-cache"])
        self.assertEqual(cache["/app.js"], ["no-cache"])
        self.assertIn("immutable", cache["/main-5d3f7ed2aa.js"][0])
        self.assertEqual(len(http(self.port, "/web/assets/login.html").headers.get_all("Cache-Control")), 1)

    def test_n6_client_cannot_choose_its_address(self):
        lan = lan_ip()
        for claim in ({}, {"X-Forwarded-For": "203.0.113.7"}, {"X-Real-IP": "203.0.113.7"}):
            with self.subTest(claim):
                self.assertEqual(http(self.port, "/wer", headers=claim, host=lan).json["ip"], lan)

    def test_n7_unknown_path_is_404_known_ones_arrive(self):
        self.assertEqual(http(self.port, "/gibtsnicht").status, 404)
        self.assertEqual(http(self.port, "/api/Probe/open_nix").status, 404)
        self.assertIn("Start", http(self.port, "/").text)
        self.assertEqual(http(self.port, "/mal/2/3").json, {"r": 6})

    def test_nobody_is_localhost_behind_nginx(self):
        self.assertEqual(http(self.port, "/normal").status, 401)
        self.assertEqual(http(self.port, "/metrics").status, 401)

    def test_connections_to_the_workers_stay_open(self):
        """150 Aufrufer, jeder Aufruf mit neuer Verbindung zu nginx: zum Worker kommen trotzdem kaum neue."""
        for p in (self.a, self.b):
            p.do("""
                gesehen = []
                @app.get("/vport", auth=False)
                def vport(request): gesehen.append(request.environ["REMOTE_PORT"]); return {}
            """)
        with concurrent.futures.ThreadPoolExecutor(150) as pool:
            got = [*pool.map(lambda _: http(self.port, "/vport").status, range(3000))]
        self.assertEqual({*got}, {200})
        self.assertEqual(sum(p("len(gesehen)") for p in (self.a, self.b)), 3000)
        self.assertLessEqual(sum(p("len({*gesehen})") for p in (self.a, self.b)), 160)

    def test_stream_and_upload_pass_through(self):
        import time
        import urllib.request
        start = time.monotonic()
        with urllib.request.urlopen(f"http://127.0.0.1:{self.port}/ticks?n=3&pause=0.5", timeout=10) as r:
            self.assertIn(b"tick", r.readline())
            self.assertLess(time.monotonic() - start, 0.45)
        n, body = "g", b"x" * 3_000_000
        data = (f'--{n}\r\nContent-Disposition: form-data; name="datei"; filename="a"\r\n\r\n').encode() + body \
            + f"\r\n--{n}--\r\n".encode()
        a = http(self.port, "/upload", data=data, headers={"Content-Type": f"multipart/form-data; boundary={n}"})
        self.assertEqual((a.status, a.json), (200, {"name": "a", "size": len(body)}))

    def test_one_worker_gone_nobody_notices(self):
        port = self.b.port
        self.b.kill()
        got = [http(self.port, "/wer").status for _ in range(20)]
        self.assertEqual(got, [200] * 20)
        type(self).b = self.spawn(home=self.home).serve(host="127.0.0.1", port=port)


@unittest.skipUnless(NGINX, "nginx fehlt: specs §10 hier nicht pruefbar")
class OwnAppTest(NginxCase):
    """Eigene App: ihre Adressen kommen vor Dateien der Hauptseite."""
    SETUP, OWN_APP = """
        @app.get("/", auth=False)
        def start(): return "<p>Eigene</p>"
        @app.get("/app.js", auth=False)
        def eigenes(): return "eigenes"
    """, True

    def test_app_answers_before_files_of_the_main_site(self):
        self.assertIn("Eigene", http(self.port, "/").text)
        self.assertIn("eigenes", http(self.port, "/app.js").text)
        self.assertEqual(http(self.port, "/api/Probe/open_hallo").status, 200)


class OldFileTest(unittest.TestCase):

    def test_file_of_another_app_is_named_loudly(self):
        import tempfile
        from unittest import mock
        from toolboxv2.tb_web import nginx
        from toolboxv2.tb_web.settings import load
        from toolboxv2.utils.clis.cli_worker_manager import WorkerManager
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.multiple(nginx, DEFAULT_BOX_AVAILABLE=f"{d}/a", DEFAULT_BOX_ENABLED=f"{d}/e"):
            site = Path(d, "a", "toolbox")
            main, own = WorkerManager(load()), WorkerManager(load(), "meine:app")
            for first, second in ((own, main), (main, own)):
                self.assertTrue(first.write_nginx_config(force=True))
                self.assertEqual("try_files" in site.read_text(), first is main)
                with self.assertNoLogs(nginx.logger, "WARNING"):
                    first.write_nginx_config()
                with self.assertLogs(nginx.logger, "ERROR") as log:
                    second.write_nginx_config()
                self.assertIn("nginx-config --force", log.output[0])

    def test_file_from_before_tb_web_is_named_loudly(self):
        import tempfile
        from unittest import mock
        from toolboxv2.tb_web import nginx
        from toolboxv2.tb_web.settings import load
        with tempfile.TemporaryDirectory() as d, \
                mock.patch.multiple(nginx, DEFAULT_BOX_AVAILABLE=f"{d}/a", DEFAULT_BOX_ENABLED=f"{d}/e"):
            m, site = nginx.NginxManager(load()), Path(d, "a", "toolbox")
            self.assertTrue(m.write_site_config(2, 8000))
            with self.assertNoLogs(nginx.logger, "WARNING"):
                self.assertTrue(m.write_site_config(2, 8000))
            site.write_text("upstream toolbox_ws { server 127.0.0.1:8100; }")
            with self.assertLogs(nginx.logger, "ERROR") as log:
                m.write_site_config(2, 8000)
            self.assertIn("nginx-config --force", log.output[0])
            m.write_site_config(2, 8000, force=True)
            self.assertNotIn("toolbox_ws", site.read_text())
