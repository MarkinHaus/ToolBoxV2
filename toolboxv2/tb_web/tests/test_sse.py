"""specs.md §4 (SSE): Stueck fuer Stueck, /sse/<Mod>/<Funktion>, Ende mit dem Browser, ohne Zeitlimit."""
import socket
import time

from ._helpers import WebCase, http


class SseTest(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p = cls.spawn().serve()
        cls.port = cls.p.port

    def open(self, path):
        s = socket.create_connection(("127.0.0.1", self.port), 10)
        self.addCleanup(s.close)
        s.sendall(f"GET {path} HTTP/1.1\r\nHost: localhost\r\n\r\n".encode())
        return s

    def quiet(self):
        """Warten, bis kein Strom mehr endet."""
        n = -1
        while n != (n := len(self.notes("ticks_ende"))):
            time.sleep(0.7)

    @staticmethod
    def read_until(s, mark: bytes, timeout=10):
        s.settimeout(timeout)
        buf = b""
        while mark not in buf:
            d = s.recv(65536)
            if not d:
                break
            buf += d
        return buf

    def test_events_arrive_one_by_one(self):
        """Das erste Ereignis ist da, lange bevor der Strom endet."""
        start = time.monotonic()
        s = self.open("/ticks?n=4&pause=0.5")
        first = self.read_until(s, b'"i": 0')
        self.assertIn(b"text/event-stream", first)
        self.assertIn(b"event: tick", first)
        self.assertIn(b"id: 0", first)
        self.assertLess(time.monotonic() - start, 0.45)
        self.assertIn(b"stream_end", self.read_until(s, b"stream_end"))
        self.assertGreater(time.monotonic() - start, 1.4)

    def test_generator_ends_when_the_browser_closes(self):
        """Auch ein Strom, der gerade nichts zu senden hat."""
        for pause in (0.05, 30):
            with self.subTest(pause=pause):
                self.quiet()                        # Stroeme eines anderen Tests enden vielleicht noch
                before = len(self.notes("ticks_ende"))
                s = self.open(f"/ticks?n=100000&pause={pause}")
                self.read_until(s, b'"i": 0')
                self.assertEqual(len(self.notes("ticks_ende")), before)
                s.close()
                self.until(lambda: len(self.notes("ticks_ende")) > before, 5, "Generator beendet")

    def test_100_open_streams_do_not_stop_requests(self):
        streams = [self.open("/ticks?n=100000&pause=5") for _ in range(100)]
        for s in streams:
            self.read_until(s, b'"i": 0')
        start = time.monotonic()
        self.assertEqual(http(self.port, "/frei").status, 200)
        self.assertLess(time.monotonic() - start, 0.5)

    def test_mod_function_as_stream(self):
        """B6: /sse/<Mod>/<Funktion>; ein einzelner Wert wird ein Ereignis."""
        a = http(self.port, "/sse/Probe/open_strom?n=3")
        self.assertIn("text/event-stream", a.headers["Content-Type"])
        self.assertEqual([a.text.count(f'"i": {i}') for i in range(4)], [1, 1, 1, 0])
        a = http(self.port, "/sse/Probe/open_hallo?name=Z")
        self.assertIn("text/event-stream", a.headers["Content-Type"])
        self.assertIn('"hallo":"Z"', a.text.replace(" ", ""))
        self.assertIn("stream_end", a.text)

    def test_no_time_limit(self):
        """Laenger als die 15 s, die fuer normale Antworten gelten."""
        s = self.open("/ticks?n=1&pause=16")
        self.assertIn(b"stream_end", self.read_until(s, b"stream_end", 25))

    def test_module_stream_may_start_late(self):
        """Nicht nur @app.sse: auch /sse/<Mod>/<Funktion> hat kein Zeitlimit bis zum ersten Ereignis."""
        self.p.do("""
            from toolboxv2.tb_web import fasttb_handler as fh
            fh.REQUEST_TIMEOUT = 1; app._server.worker.config.http_worker.timeout = 1
            async def spaet(): await asyncio.sleep(2); return Result.ok("da")
            tb.tb(mod_name="Probe", name="open_spaet", api=True)(spaet)
        """)
        self.assertEqual(http(self.port, "/api/Probe/open_spaet").status, 500)
        a = http(self.port, "/sse/Probe/open_spaet")
        self.assertEqual((a.status, "stream_end" in a.text), (200, True))
