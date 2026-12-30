"""specs.md §4, §5: Kanaele, Ebenen, Zustellung."""
import time
import unittest

from ._helpers import ComCase, node


class ChannelTest(ComCase):

    def setUp(self):
        super().setUp()
        self.a, self.b = self.spawn(self.home(max_message=100_000, queue=50), "a", "b")

    def test_data_arrives_as_sent(self):
        self.b("com.openchannel('x', rec)")
        for v in ({"text": "hallo Übung", "n": [1, 2.5, None, True]}, "text", 0, None, []):
            self.a(f"com.send('x', {v!r})")
            self.until(lambda: self.b("len(got)"))
            self.assertEqual(self.b("got.pop()")[:3], ["x", v, self.a.address])
        self.a(r"com.send('x', b'\x00\xff')")
        self.until(lambda: self.b("len(got)"))
        self.assertEqual(self.b("got.pop()")[1], "00ff")

    def test_only_json_or_bytes(self):
        """Nie pickle: ein beliebiges Objekt ist ein Fehler beim Absender."""
        self.fails("TypeError", self.a, "com.send('x', object())")

    def test_nobody_listens_is_zero_not_an_error(self):
        self.assertEqual(self.a("com.send('leer', 1)"), 0)

    def test_close_channel(self):
        self.b("com.openchannel('x', rec)")
        self.assertEqual(self.a("com.send('x', 1)"), 1)
        self.b("com.closechannel('x')")
        self.assertEqual(self.a("com.send('x', 2)"), 0)
        time.sleep(0.1)
        self.assertEqual([g[1] for g in self.b("got")], [1])

    def test_same_channel_twice_is_an_error(self):
        self.b("com.openchannel('x', rec)")
        self.fails("ValueError", self.b, "com.openchannel('x', rec)")

    def test_too_large_names_the_way_out(self):
        self.b("com.openchannel('x', rec)")
        self.assertEqual(self.a("com.send('x', b'x' * 100_000)"), 1)
        e = self.fails("MessageTooLarge", self.a, "com.send('x', b'x' * 100_001)")
        self.assertIn("send_stream", e.text)

    def test_hidden_channel_is_in_no_list_but_works(self):
        self.b("com.openchannel('offen', rec)")
        self.b("com.openchannel('geheim', rec, hidden=True)")
        for p in (self.a, self.b):
            self.assertEqual(p("com.list_channels()"), ["offen"])
        self.assertEqual(self.a("com.send('geheim', 1)"), 1)

    def test_send_to_one_receiver(self):
        for p in (self.a, self.b):
            p("com.openchannel('x', rec)")
        self.a(f"com.send('x', 'nur b', to={self.b.address!r})")
        self.until(lambda: self.b("len(got)") == 1)
        time.sleep(0.1)
        self.assertEqual(self.a("got"), [])

    def test_send_to_missing_receiver_fails(self):
        """`to=`: nicht zugestellt ist immer ein Fehler."""
        for to in (self.b.address, self.b.address + "x", "tb://" + "A" * 43, "niemand"):
            e = None
            try:
                self.a(f"com.send('x', 1, to={to!r})")
            except Exception as err:
                e = err
            self.assertIsNotNone(e, to)
            self.assertEqual(e.type, "NotReachable", (to, e))
            self.assertTrue(e.is_com_error)

    def test_level_prozess_stays_inside(self):
        for p in (self.a, self.b):
            p("com.openchannel('x', rec)")
        self.assertEqual(self.a("com.send('x', 'innen', reach='prozess')"), 1)
        self.assertEqual(self.a("com.send('x', 'alle')"), 2)
        self.until(lambda: self.b("len(got)") and self.a("len(got)") > 1)
        self.assertEqual([g[1] for g in self.b("got")], ["alle"])
        self.assertEqual([g[1] for g in self.a("got")], ["innen", "alle"])

    def test_listener_level_prozess(self):
        """reach beim Zuhoeren: von anderen Prozessen wird nichts angenommen."""
        self.b("com.openchannel('x', rec, reach='prozess')")
        self.assertEqual(self.a("com.send('x', 'von a')"), 0)
        self.assertEqual(self.b("com.send('x', 'selbst')"), 1)
        self.until(lambda: self.b("len(got)"))
        self.assertEqual([g[1] for g in self.b("got")], ["selbst"])

    def test_unknown_level(self):
        for code in ("com.send('x', 1, reach='welt')", "com.openchannel('x', rec, reach=1)",
                     "com.get_address(level='network')"):
            self.assertIn("netzwerk", self.fails("ValueError", self.a, code).text)

    def test_slow_receiver_gets_missed_and_nobody_waits(self):
        """queue=50: der Absender blockiert nicht, die naechste Nachricht traegt missed=True."""
        self.b("""com.openchannel('x', lambda m: (rec(m), time.sleep(0.5) if m.data == 0 else None))""")
        t = time.monotonic()
        self.a("[com.send('x', i) for i in range(200)] and None")
        self.assertLess(time.monotonic() - t, 0.45, "Absender wurde aufgehalten")
        time.sleep(0.6)
        self.a("com.send('x', 'danach')")
        self.until(lambda: self.b("got[-1][1]") == "danach")
        seen = self.b("got")
        self.assertLess(len(seen), 150)
        self.assertEqual([g[1] for g in seen if g[3]], ["danach"])

    def test_failing_callback_is_logged_and_bus_goes_on(self):
        self.b("com.openchannel('x', lambda m: (rec(m), 1 / m.data))")
        self.a("com.send('x', 0)")
        self.a("com.send('x', 1)")
        self.until(lambda: self.b("len(got)") == 2)
        self.assertIn("ZeroDivisionError", self.b.stderr())

    def test_callback_may_use_com(self):
        """Ein Callback darf selbst senden und auf Aufgaben warten."""
        self.a("com.register('double', lambda x: 2 * x)")
        self.b.do("com.openchannel('x', lambda m: got.append(com.run('double', m.data).result(5)))")
        self.a("com.send('x', 21)")
        self.until(lambda: self.b("got") == [42])

    def test_async_callback_runs_on_its_loop(self):
        """Eine async-Funktion laeuft auf der Schleife, in der sie angemeldet wurde (tb_web)."""
        self.b.do("""
            async def main():
                loop, hit = asyncio.get_running_loop(), asyncio.Event()
                async def cb(m):
                    got.append([m.data, asyncio.get_running_loop() is loop]); hit.set()
                com.openchannel("x", cb)
                ready.set()
                await asyncio.wait_for(hit.wait(), 10)
            ready = threading.Event()
            th = threading.Thread(target=lambda: asyncio.run(main())); th.start(); ready.wait(5)
        """)
        self.a("com.send('x', 7)")
        self.b.do("th.join(10)")
        self.assertEqual(self.b("got"), [[7, True]])

    def test_addresses(self):
        nid = node(self.a)
        self.assertRegex(nid, r"^[A-Za-z0-9_-]{43}$")
        self.assertEqual(nid, node(self.b), "ein TB_HOME = ein Node")
        self.assertNotEqual(self.a.address, self.b.address)
        self.assertEqual(self.a("com.get_address()"), self.a.address)
        self.assertEqual(self.a("com.get_address(level='lokal')"), self.a.address)
        self.assertEqual(self.a("com.get_address(level='global')"), f"tb://{nid}")

    def test_list_connections(self):
        cs = self.a("com.list_connections()")
        self.assertEqual({(c["address"], c["way"]) for c in cs},
                         {(self.a.address, "lokal"), (self.b.address, "lokal")})
        self.b.kill()
        self.until(lambda: len(self.a("com.list_connections()")) == 1, 3, "b verschwindet")

    def test_open_twice_is_the_same(self):
        self.assertTrue(self.a("tb_com.open('anders') is com"))

    def test_after_close(self):
        self.b("com.openchannel('x', rec)")
        self.b("com.close()")
        self.until(lambda: self.a("com.send('x', 1)") == 0, 3)
        e = self.fails("ComClosed", self.b, "com.send('x', 1)")
        self.assertIn("tb_com.open", e.text)
        self.assertTrue(self.b("tb_com.open('b') is not com"))


if __name__ == "__main__":
    unittest.main()
