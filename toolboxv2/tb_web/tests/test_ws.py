"""specs.md §4 (WS) und §16: Reihenfolge, genau einmal, Kanaele, mehrere Web-Worker."""
import asyncio
import json
import time

from ._helpers import Refused, WebCase, Ws, http, in_loop


class WsTest(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.a, cls.b = cls.spawn(2)
        cls.a.serve()
        cls.b.serve()
        cls.port = cls.a.port

    def ws(self, path="/ws/frei", port=None, **kw):
        ws = Ws(port or self.port, path, **kw)
        self.addCleanup(ws.close)
        return ws

    def ident(self, ws):
        ws.send('"wer"')
        return ws.recv()["id"]

    def test_messages_in_order_and_once(self):
        """Die erste Nachricht braucht am laengsten; Antworten kommen trotzdem der Reihe nach."""
        ws = self.ws()
        cid = self.ident(ws)
        ws.send({"pause": 0.4})
        for i in range(20):
            ws.send(i)
        self.assertEqual([ws.recv()["echo"] for _ in range(21)], [{"pause": 0.4}, *range(20)])
        self.assertEqual(sum(v == cid for _, v in self.notes("ws_nachricht")), 22)

    def test_connect_and_disconnect_only_the_own_handler_once(self):
        ws, other = self.ws(), self.ws("/ws/raum/x")
        cid, cid2 = self.ident(ws), self.ident(other)
        ws.close()
        self.until(lambda: cid in [v for _, v in self.notes("ws_zu")])
        time.sleep(0.2)
        self.assertEqual([[v for _, v in self.notes(n)].count(c) for n in ("ws_auf", "ws_zu") for c in (cid, cid2)],
                         [1, 1, 1, 0])

    def test_placeholder_in_the_path(self):
        ws = self.ws("/ws/raum/blau")
        ws.send(1)
        self.assertEqual(ws.recv()["params"], {"name": "blau"})

    def test_query_does_not_disturb_the_path(self):
        ws = self.ws("/ws/frei?a=1&session_token=x")
        ws.send(1)
        self.assertEqual(ws.recv()["echo"], 1)

    def test_unknown_path_is_refused(self):
        with self.assertRaises(Refused) as cm:
            Ws(self.port, "/ws/nix/da")
        self.assertEqual(cm.exception.args[0], 404)

    def test_error_in_handler_is_told_and_the_connection_lives(self):
        self.a.do("""
            class Wirft:
                async def on_message(self, payload, conn_id, session, request): raise ValueError("mit Absicht")
            app.websocket("/ws/wirft", auth=False)(Wirft)
        """)
        ws = self.ws("/ws/wirft")
        for _ in range(2):
            ws.send(1)
            self.assertEqual(ws.recv(), {"type": "error", "message": "mit Absicht"})

    def test_send_to_one_from_everywhere(self):
        """app.ws_send: eigener Prozess und fremder Prozess."""
        ws, neighbour = self.ws(), self.ws()
        cid = self.ident(ws)
        for p in (self.a, self.b):
            self.assertTrue(p(f"asyncio.run(tb.ws_send({cid!r}, {{'von': {p.pid}}}))"))
            self.assertEqual(ws.recv(), {"von": p.pid})
        self.assertTrue(ws.quiet() and neighbour.quiet())

    def test_broadcast_reaches_every_member_once_on_both_workers(self):
        inside = [self.ws(port=p) for p in (self.a.port, self.a.port, self.b.port, self.b.port)]
        outside = self.ws(port=self.b.port)
        for ws in inside:
            ws.send({"raum": "r1"})
            self.assertEqual(ws.recv(), {"drin": "r1"})
        self.a("asyncio.run(tb.ws_broadcast('r1', {'an': 'alle'}))")
        self.assertEqual([ws.recv() for ws in inside], [{"an": "alle"}] * 4)
        self.assertTrue(all(ws.quiet(0.2) for ws in [*inside, outside]))

    def test_broadcast_can_leave_out_the_sender(self):
        one, two = self.ws(), self.ws(port=self.b.port)
        cid = self.ident(one)
        for ws in (one, two):
            ws.send({"raum": "r2"})
            ws.recv()
        self.b(f"asyncio.run(tb.ws_broadcast('r2', {{'x': 1}}, {cid!r}))")
        self.assertEqual(two.recv(), {"x": 1})
        self.assertTrue(one.quiet())

    def test_leave_and_broadcast_all(self):
        """Verlassen und Rundruf an alle, beides vom anderen Prozess aus."""
        ws = self.ws()
        cid = self.ident(ws)
        ws.send({"raum": "r3"})
        ws.recv()
        self.b(f"asyncio.run(tb.ws_leave_channel({cid!r}, 'r3'))")
        self.b("asyncio.run(tb.ws_broadcast('r3', {'x': 1}))")
        self.assertTrue(ws.quiet())
        ws = self.ws()
        self.b("asyncio.run(tb.ws_broadcast_all({'an': 'alle'}))")
        self.assertEqual(ws.recv(), {"an": "alle"})

    def test_mod_handler_and_handler_in_the_message(self):
        """/ws/<Mod>/<Name> und die allgemeine Verbindung /ws mit `handler` in der Nachricht."""
        ws = self.ws("/ws/Probe/open_echo")
        ws.send({"a": 1})
        self.assertEqual(ws.recv(), {"mod": {"a": 1}})
        ws = self.ws("/ws")
        ws.send({"handler": "Probe/open_echo", "a": 2})
        self.assertEqual(ws.recv()["mod"]["a"], 2)

    def test_binary_and_big_messages(self):
        ws = self.ws()
        ws.send("x" * 3_000_000)
        self.assertEqual(len(ws.recv()["echo"]["raw"]), 3_000_000)


class LoadTest(WebCase):

    def test_1000_connections_while_8_handlers_block(self):
        """§16: Echo an alle 1 000 in hoechstens 1 s, dabei 8 blockierende HTTP-Aufrufe."""
        p = self.spawn().serve()

        async def go():
            import aiohttp
            async with aiohttp.ClientSession(connector=aiohttp.TCPConnector(limit=0)) as s:
                base = f"http://127.0.0.1:{p.port}"
                all_ = []
                for _ in range(10):
                    all_ += await asyncio.gather(*(s.ws_connect(base + "/ws/frei") for _ in range(100)))

                async def slow():
                    async with s.get(base + "/blockiert/4") as r:
                        return r.status
                blocked = [asyncio.ensure_future(slow()) for _ in range(8)]
                await asyncio.sleep(0.3)
                start = time.monotonic()

                async def echo(i, ws):
                    await ws.send_str(str(i))
                    return json.loads((await ws.receive(20)).data)["echo"]
                got = await asyncio.gather(*(echo(i, ws) for i, ws in enumerate(all_)))
                took, still = time.monotonic() - start, not all(t.done() for t in blocked)
                await asyncio.gather(*blocked)
                await asyncio.gather(*(ws.close() for ws in all_))
                return got, took, still
        got, took, still = in_loop(go(), 90)
        self.assertEqual(got, [*range(1000)])
        self.assertTrue(still, "die Handler blockieren nicht mehr: nichts gemessen")
        self.assertLessEqual(took, 1.0)
        self.assertEqual(http(p.port, "/health").status, 200)
