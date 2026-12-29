"""Verhalten aus specs.md, das die Pruefung in Phase 9 ungeprueft fand (P9_bericht.md §3)."""
import socket
import time

from ._helpers import WebCase, Ws, http, lan_ip


class DetailCase(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p = cls.spawn()


class ServerTest(DetailCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p.do("""
            import toolboxv2.tb_web.server as server
            server.KEEPALIVE_S = 1
            @app.sse("/ruhig", auth=False)
            async def ruhig():
                yield {"data": 1}
                await asyncio.sleep(3)
                yield {"data": 2}
            @app.post("/form", auth=False)
            def form(n: int, ja: bool, text: str): return {"n": n, "ja": ja, "text": text}
            class Wirft:
                async def on_message(self, payload, conn_id, session, request): raise ValueError("mit Absicht")
            app.websocket("/ws/wirft", auth=False)(Wirft)
        """)
        cls.p.serve()
        cls.port = cls.p.port

    def test_quiet_stream_is_kept_alive(self):
        with socket.create_connection(("127.0.0.1", self.port), 10) as s:
            s.sendall(b"GET /ruhig HTTP/1.1\r\nHost: localhost\r\nConnection: close\r\n\r\n")
            data = b""
            while part := s.recv(65536):
                data += part
        self.assertIn(b": keepalive", data)

    def test_logout_while_the_connection_opens(self):
        """Abgemeldet, nachdem das Cookie geprueft war und bevor die Verbindung in der Liste stand."""
        token = self.p("login('knapp')")
        head = {"Cookie": http(self.port, "/wer", token=token).headers["Set-Cookie"].split(";")[0]}
        self.p.do("""
            from toolboxv2.tb_web.ws import hub
            conns = hub().conns
            manager, add = app._server.worker._session_manager, conns.add
            def spaet(conn):
                conns.add = add
                manager.revoke(manager.get_session(conn.session_id))
                return add(conn)
            conns.add = spaet
        """)
        ws = Ws(self.port, "/ws/zu", headers=head)
        self.addCleanup(ws.close)
        self.assertEqual(ws.code(), 1008)

    def test_ws_error_text_stays_inside(self):
        for host, sees in (("127.0.0.1", True), (lan_ip(), False)):
            ws = Ws(self.port, "/ws/wirft", host=host)
            self.addCleanup(ws.close)
            ws.send(1)
            self.assertEqual("Absicht" in ws.recv()["message"], sees, host)

    def test_broadcast_all_can_leave_some_out(self):
        one, two = Ws(self.port, "/ws/frei"), Ws(self.port, "/ws/frei")
        for ws in (one, two):
            self.addCleanup(ws.close)
        one.send('"wer"')
        cid = one.recv()["id"]
        self.p(f"asyncio.run(tb.ws_broadcast_all({{'x': 1}}, [{cid!r}]))")
        self.assertEqual(two.recv(), {"x": 1})
        self.assertTrue(one.quiet())

    def test_form_values_get_their_type(self):
        got = http(self.port, "/form", data=b"n=7&ja=true&text=5",
                   headers={"Content-Type": "application/x-www-form-urlencoded"})
        self.assertEqual(got.json, {"n": 7, "ja": True, "text": "5"})


class HotReloadTest(WebCase):

    def test_off_in_production(self):
        """Das Manifest entscheidet; TB_ENV geht vor."""
        home = self.make_home("prod", app={"name": "T", "environment": "production"})
        for home, env, wanted in ((home, None, False), (home, {"TB_ENV": "development"}, True),
                                  (self.home, None, True), (self.home, {"TB_ENV": "production"}, False)):
            with self.subTest(home=home.name, env=env):
                self.assertEqual(self.spawn(home=home, env=env)("app.hot_reload"), wanted)


class RunsTest(DetailCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p.do("""
            tb_web.runs.SERVICE_WAIT_MAX_S = 0.5
            @app.service("aus")
            async def aus(run):
                note("aus"); await asyncio.sleep(60)
            def put(id_, **rec):
                tb_web.runs._ns().set_json(id_, rec)
        """)
        cls.p.serve(background=True)

    def rec(self, id_, key):
        return self.p(f"tb_web.runs._ns().get_json('r::{id_}')[{key!r}]")

    def test_resume_takes_an_open_pause_back(self):
        id_ = self.p("app.runs.start('rechnen', n=2, s=1).id")
        self.until(lambda: self.p(f"app.runs.get({id_!r}).status") == "läuft")
        self.p(f"app.runs.get({id_!r}).pause()")
        self.p(f"app.runs.get({id_!r}).resume()")
        self.until(lambda: self.p(f"app.runs.get({id_!r}).status") == "fertig", 10, "laeuft durch")

    def test_service_that_ran_long_waits_short_again(self):
        self.p.do("""
            starts = []
            @app.service("faellt")
            async def faellt(run):
                starts.append(1)
                if len(starts) == 4: await asyncio.sleep(1)
                raise ValueError("mit Absicht")
        """)
        self.until(lambda: self.p("len(starts)") == 4 and self.rec("service:faellt", "falls") == 3)
        self.until(lambda: self.p("len(starts)") >= 5)
        self.assertLess(self.rec("service:faellt", "falls"), 3)

    def test_cancelled_service_stays_off(self):
        self.until(lambda: self.notes("aus"))
        self.p("app.runs.get('service:aus').cancel()")
        self.until(lambda: self.rec("service:aus", "st") == "abgebrochen")
        self.p("tb_web.runs.cleanup(0)")
        time.sleep(1.5)
        self.assertEqual((self.rec("service:aus", "st"), len(self.notes("aus"))), ("abgebrochen", 1))

    def test_dead_workers_are_forgotten(self):
        self.p("put('w::tot', pid=1, busy=0, free_since=0, beat=time.time() - 4000)")
        self.p("put('w::neulich', pid=2, busy=0, free_since=0, beat=time.time() - 60)")
        self.p("tb_web.runs.cleanup(7)")
        self.assertEqual(self.p("[tb_web.runs._ns().exists(f'w::{n}') for n in ('tot', 'neulich')]"), [False, True])


class LoadTest(DetailCase):

    def test_pause_after_an_error_is_no_waiting_and_the_longest_free_goes_first(self):
        self.p.do("""
            def put(id_, **rec):
                tb_web.runs._ns().set_json(id_, rec)
            now = time.time()
            put("a::spaeter"); put("r::spaeter", st="wartet", since=now - 100, not_before=now + 100)
            for pid, frei in ((1, 10), (2, 30), (3, 20)):
                put(f"w::{pid}", pid=pid, busy=0, free_since=now - frei, beat=now)
        """)
        got = self.p("tb_web.bg.load()")
        self.assertEqual((got["waiting_s"], got["free"]), (0, [2, 3, 1]))
