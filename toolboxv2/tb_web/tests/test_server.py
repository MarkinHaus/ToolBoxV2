"""specs.md §4: ein Port, Reihenfolge, Zeitlimit, Rollen am Port, Beenden."""
import json
import threading
import time
import urllib.error

from ._helpers import WebCase, Ws, free_port, http


class HttpTest(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p = cls.spawn().serve()
        cls.port = cls.p.port

    def test_http_ws_and_sse_share_one_port(self):
        self.assertEqual(http(self.port, "/frei").json, {"ok": True})
        self.assertIn("event: tick", http(self.port, "/ticks").text)
        ws = Ws(self.port, "/ws/frei")
        ws.send({"a": 1})
        self.assertEqual(ws.recv()["echo"], {"a": 1})
        ws.close()

    def test_order_route_builtin_static_404(self):
        """FastTB-Route vor eingebautem Pfad, der vor statischer Datei, sonst 404."""
        d = self.tmp / "statisch"
        (d / "api").mkdir(parents=True, exist_ok=True)
        for name in ("frei", "health", "datei.txt", "api/ping"):
            (d / name).write_text("statisch")
        self.p.do(f"""
            app.mount_static("", {str(d)!r})
            @app.get("/api/ip", auth=False)
            def eigene_ip(): return {{"eigene": True}}
        """)
        self.assertEqual(http(self.port, "/frei").json, {"ok": True})
        self.assertEqual(http(self.port, "/api/ip").json, {"eigene": True})
        self.assertEqual(http(self.port, "/health").json["status"], "healthy")
        self.assertEqual(http(self.port, "/api/ping").json["status"], "pong")
        self.assertEqual(http(self.port, "/datei.txt").text, "statisch")
        self.assertEqual(http(self.port, "/gibtsnicht").status, 404)

    def test_static_stays_inside_its_folder(self):
        d = self.tmp / "innen"
        d.mkdir(exist_ok=True)
        (d / "a.txt").write_text("innen")
        (self.tmp / "geheim.txt").write_text("aussen")
        (self.tmp / "innen-neben").mkdir(exist_ok=True)
        (self.tmp / "innen-neben" / "b.txt").write_text("aussen")
        self.p.do(f'app.mount_static("/s", {str(d)!r})')
        self.assertEqual(http(self.port, "/s/a.txt").text, "innen")
        for path in ("/s/../geheim.txt", "/s/%2e%2e/geheim.txt", "/s/..%2fgeheim.txt", "/s/../innen-neben/b.txt"):
            with self.subTest(path):
                a = http(self.port, path)
                self.assertEqual(a.status, 404)
                self.assertNotIn("aussen", a.text)

    def test_mod_functions(self):
        self.assertEqual(http(self.port, "/api/Probe/open_hallo?name=A").json["result"]["data"], {"hallo": "A"})
        a = http(self.port, "/api/Probe/open_hallo", data={"name": "B"})
        self.assertEqual(a.json["result"]["data"], {"hallo": "B"})
        self.assertEqual(http(self.port, "/api/Probe").status, 400)
        self.assertEqual(http(self.port, "/api/Probe/open_nix").status, 404)

    def test_upload_reaches_the_handler_whole(self):
        body, n = b"x" * 3_000_000, "grenze"
        data = (f'--{n}\r\nContent-Disposition: form-data; name="datei"; filename="a.bin"\r\n'
                "Content-Type: application/octet-stream\r\n\r\n").encode() + body + f"\r\n--{n}--\r\n".encode()
        a = http(self.port, "/upload", data=data, headers={"Content-Type": f"multipart/form-data; boundary={n}"})
        self.assertEqual(a.json, {"name": "a.bin", "size": len(body)})

    def test_error_in_handler_is_a_500_and_the_server_lives(self):
        a = http(self.port, "/kaputt")
        self.assertEqual(a.status, 500)
        self.assertIn("mit Absicht", a.text)
        self.assertNotIn("Traceback", a.text)
        self.assertEqual(http(self.port, "/frei").status, 200)

    def test_blocking_handlers_do_not_stop_websockets(self):
        """8 Handler blockieren mit time.sleep in async def; WS antwortet trotzdem sofort."""
        ws = Ws(self.port, "/ws/frei")
        slow = [threading.Thread(target=http, args=(self.port, "/blockiert/2")) for _ in range(8)]
        for t in slow:
            t.start()
        time.sleep(0.3)
        start = time.monotonic()
        for i in range(5):
            ws.send(i)
            self.assertEqual(ws.recv()["echo"], i)
        self.assertLess(time.monotonic() - start, 0.5)
        self.assertTrue(any(t.is_alive() for t in slow), "die Handler blockieren nicht mehr: nichts gemessen")
        ws.close()
        for t in slow:
            t.join()


class TimeoutTest(WebCase):

    def test_after_15_s_an_error_that_names_background(self):
        p = self.spawn().serve()
        start = time.monotonic()
        a = http(p.port, "/schlaf/60")
        self.assertEqual(a.status, 500)
        self.assertTrue(14 < time.monotonic() - start < 18)
        self.assertIn("background", a.text)
        self.assertEqual(http(p.port, "/frei").status, 200)


class WsgiTest(WebCase):

    def test_as_wsgi_app_without_ws(self):
        """Heutige Aufrufer mit eigenem WSGI-Server: Routen gehen, WS ist ein klarer Fehler."""
        p = self.spawn()
        p.do("""
            import io
            from toolboxv2.tb_web.fasttb_handler import FastTBHandler
            wsgi = FastTBHandler(app).as_wsgi_app()
            env = {"REQUEST_METHOD": "GET", "PATH_INFO": "/mal/3/4", "QUERY_STRING": "plus=1", "REMOTE_ADDR": "127.0.0.1",
                   "HTTP_HOST": "localhost", "wsgi.input": io.BytesIO()}
            seen = []
            body = b"".join(wsgi(env, lambda s, h: seen.append(s)))
        """)
        self.assertEqual([p("seen[0]"), json.loads(p("body.decode()"))], ["200 OK", {"r": 13}])
        e = self.fails("WebError", p, "FastTBHandler(app).as_wsgi_app(enable_ws=True)")
        self.assertIn("serve(", e.text)


class PortRoleTest(WebCase):

    def test_busy_port_next_port_or_error(self):
        a, b = self.spawn(2)
        a.serve()
        b.serve(port=a.port)
        self.assertNotEqual(b.port, a.port)
        self.assertEqual(http(b.port, "/frei").status, 200)
        c = self.spawn()
        self.fails("OSError", c, f"app.serve(host='0.0.0.0', port={a.port}, blocking=False, allow_specialist=False)")

    def test_standby_takes_over_the_same_port(self):
        a, b = self.spawn(2)
        a.serve(port=free_port())
        b.begin(f"app.serve(host='0.0.0.0', port={a.port}, blocking=False, standby=True, "
                "standby_retry_s=0.2, standby_jitter_s=0.1).effective_port")
        time.sleep(0.6)
        self.assertEqual(b.p.poll(), None)
        a.kill()
        self.assertEqual(b._answer(15), a.port)
        self.assertEqual(http(a.port, "/frei").status, 200)


class CloseTest(WebCase):

    def test_running_request_ends_new_one_is_refused_ws_gets_1001(self):
        p = self.spawn().serve()
        ws, got = Ws(p.port, "/ws/frei"), []
        t = threading.Thread(target=lambda: got.append(http(p.port, "/schlaf/1.5")))
        t.start()
        time.sleep(0.3)
        p.begin("app.close()")
        time.sleep(0.4)
        with self.assertRaises((urllib.error.URLError, ConnectionError)):
            http(p.port, "/frei", timeout=3)
        t.join(10)
        self.assertEqual(got[0].json, {"s": 1.5})
        self.assertEqual(ws.code(), 1001)
        p._answer(10)

    def test_a_stuck_request_does_not_hold_the_end_longer_than_5_s(self):
        p = self.spawn().serve()
        threading.Thread(target=lambda: self._ignore(p.port, "/schlaf/14"), daemon=True).start()
        time.sleep(0.3)
        start = time.monotonic()
        p("app.close()")
        self.assertTrue(4 < time.monotonic() - start < 8, time.monotonic() - start)

    @staticmethod
    def _ignore(port, path):
        try:
            http(port, path)
        except OSError:
            pass
