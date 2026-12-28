"""specs.md §2: ein Vermittler je TB_HOME, Wechsel nach Absturz (F1, F2, F3, F6)."""
import os
import socket
import time
import unittest

from ._helpers import HELLO, ComCase, knock


class HubTest(ComCase):

    def test_exactly_one_hub(self):
        ps = self.spawn(self.home(), "a", "b", "c")
        self.assertEqual([p("com.is_hub") for p in ps], [True, False, False])
        self.assertEqual({p("com.status()['pid']") for p in ps}, {ps[0].p.pid})

    def test_everybody_hears_everybody_also_the_hub(self):
        """F1: was ein beliebiger Prozess sendet, kommt auch im Vermittler-Prozess an."""
        ps = self.spawn(self.home(), "a", "b", "c")
        for p in ps:
            p("com.openchannel('news', rec)")
        for i, p in enumerate(ps):
            self.assertEqual(p(f"com.send('news', {i})"), 3)
        for p in ps:
            self.until(lambda p=p: p("len(got)") == 3, what=p.app)
            self.assertEqual(sorted(g[1] for g in p("got")), [0, 1, 2])

    def test_request_reaches_the_named_process_and_hub_can_ask(self):
        """F3: `to=` erreicht genau diesen Prozess; auch der Vermittler darf fragen."""
        a, b, c = self.spawn(self.home(), "a", "b", "c")
        for p in (a, b, c):
            p(f"com.register('who', lambda: {p.app!r})")
        self.assertEqual(c(f"com.run('who', to={b.address!r}).result(5)"), "b")
        self.assertEqual(a(f"com.run('who', to={c.address!r}).result(5)"), "c")

    def test_two_homes_do_not_meet(self):
        """F6: zwei Instanzen auf einem Rechner landen nicht auf demselben Bus."""
        a, = self.spawn(self.home("h1"), "a")
        b, = self.spawn(self.home("h2"), "b")
        for p in (a, b):
            p("com.openchannel('x', rec)")
        self.assertEqual(a("com.send('x', 1)"), 1)
        self.assertEqual((a("com.is_hub"), b("com.is_hub")), (True, True))
        time.sleep(0.2)
        self.assertEqual(b("got"), [])

    def test_only_loopback_is_open_by_default(self):
        """§11 listen=local: von der eigenen LAN-Adresse aus nicht erreichbar, mit `lan` schon."""
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            ip = s.getsockname()[0]
        self.assertFalse(ip.startswith("127."), "Rechner ohne Netz: Test sagt nichts aus")
        for listen, open_ in (("local", False), ("lan", True)):
            a, = self.spawn(self.home(listen, listen=listen), "a")
            port = a("com.status()['port']")
            with socket.socket() as s:
                s.settimeout(2)
                self.assertEqual(s.connect_ex((ip, port)) == 0, open_, listen)

    def test_fixed_port_is_used(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            port = s.getsockname()[1]
        a, = self.spawn(self.home(port=port), "a")
        self.assertEqual(a("com.status()['port']"), port)


class FailoverTest(ComCase):

    def _both_ways(self, p, q):
        """Kanal in beide Richtungen und eine Aufgabe, mit neuen Nachrichten."""
        def works():
            p.do("got.clear()")
            q.do("got.clear()")
            p("com.send('n', 'p')")
            q("com.send('n', 'q')")
            time.sleep(0.03)
            return all({g[1] for g in r("got")} >= {"p", "q"} for r in (p, q))
        self.until(works, 5, "beide Richtungen")
        self.assertEqual(p("com.run('f', to=%r).result(5)" % q.address), q.app)
        self.assertEqual(q("com.run('f', to=%r).result(5)" % p.address), p.app)

    def test_hub_killed_twice(self):
        """F2, §15: Vermittler hart beendet -> hoechstens 2 s, dann beide Richtungen und Aufgaben."""
        ps = self.spawn(self.home(), "a", "b", "c", "d")
        for p in ps:
            p("com.openchannel('n', rec)")
            p(f"com.register('f', lambda: {p.app!r})")
        for _ in range(2):
            hub = next(p for p in ps if p("com.is_hub"))
            ps.remove(hub)
            hub.kill()
            t = time.monotonic()
            self.until(lambda: ps[0]("com.send('n', 0)") == len(ps), 5, "alle wieder da")
            self.assertLess(time.monotonic() - t, 2.0)
            self.assertEqual(sum(p("com.is_hub") for p in ps), 1)
            self._both_ways(ps[0], ps[1])

    def test_messages_during_the_change_arrive_once_and_in_order(self):
        """Wer waehrend des Wechsels sendet, sieht keinen Fehler; nichts kommt doppelt an."""
        a, b, c = self.spawn(self.home(), "a", "b", "c")
        c("com.openchannel('n', rec)")
        b.begin("[com.send('n', i) for i in range(3000)]")
        self.until(lambda: c("len(got)") > 100, what="Senden laeuft")
        a.kill()
        counts = b._answer(20)
        self.assertEqual(len(counts), 3000)
        self.until(lambda: c("got[-1][1]") == 2999, what="letzte Nachricht")
        seen = c("got")
        nums = [g[1] for g in seen]
        self.assertEqual(nums, sorted(set(nums)), "Reihenfolge oder doppelt")
        gaps = [n for prev, n in zip(nums, nums[1:]) if n != prev + 1]
        self.assertEqual([g[1] for g in seen if g[3]], gaps, "jede Luecke traegt missed=True")

    def test_repeated_message_arrives_once(self):
        """Nach einem Wechsel fragt der Sender nach und schickt dieselbe Nachricht noch einmal."""
        a, = self.spawn(self.home(), "a")
        a("com.openchannel('n', rec)")
        key = tuple((a.home / ".info" / "tb_com.key").read_bytes().split())
        one = {"k": "pub", "c": "n", "r": 1, "q": 1, "j": True, "i": "1"}
        knock(a("com.status()['port']"), key, key[0],
              [HELLO, (one, b'"eins"'), ({**one, "i": "2"}, b'"eins"'), ({**one, "q": 2, "i": "3"}, b'"zwei"')], 500)
        self.assertEqual([g[1] for g in a("got")], ["eins", "zwei"])

    def test_release_hub(self):
        a, b = self.spawn(self.home(), "a", "b")
        a("com.release_hub()")
        self.until(lambda: b("com.is_hub") and not a("com.is_hub"), 5, "Uebergabe")
        a("com.register('f', lambda: 1)")
        self.assertEqual(b("com.run('f').result(5)"), 1)

    def test_clean_end_and_new_start(self):
        """Nach sauberem Ende faengt der naechste ohne Wartezeit an."""
        h = self.home()
        a, = self.spawn(h, "a")
        port = a("com.status()['port']")
        t = time.monotonic()
        a.end()
        self.assertLess(time.monotonic() - t, 2, "auch der Vermittler schliesst zuegig")
        self.assertEqual(a.p.returncode, 0)
        b, = self.spawn(h, "b")
        self.assertEqual(b("com.status()['port']"), port, "gleicher Port: andere Nodes kennen ihn")
        t = time.monotonic()
        self.fails("NoWorker", b, "com.run('nix')")
        self.assertLess(time.monotonic() - t, 1.0)

    @unittest.skipUnless(hasattr(os, "fork"), "nur mit fork")
    def test_child_after_fork_must_open_again(self):
        a, = self.spawn(self.home(), "a")
        a.do("""
            r, w = os.pipe()
            if os.fork() == 0:
                try:
                    com.send("x", 1); res = "ging"
                except tb_com.ComClosed as e:
                    res = "ComClosed"
                os.write(w, res.encode()); os._exit(0)
            os.close(w)
            res = os.read(r, 100).decode()
        """)
        self.assertEqual(a("res"), "ComClosed")
        self.assertEqual(a("com.send('x', 1)"), 0, "der Elternprozess arbeitet weiter")


class LoadTest(ComCase):

    def test_10000_messages_three_processes(self):
        """§15: alle kommen an, in Reihenfolge je Absender, auch im Vermittler."""
        ps = self.spawn(self.home(queue=20000), "a", "b", "c")
        for p in ps:
            p("com.openchannel('n', rec)")
        for p in ps:
            p.begin("[com.send('n', i) for i in range(3334)] and None")
        for p in ps:
            p._answer(60)
        for p in ps:
            self.until(lambda p=p: p("len(got)") == 3 * 3334, 20, p.app)
            seen = p("got")
            self.assertFalse(any(g[3] for g in seen))
            for q in ps:
                self.assertEqual([g[1] for g in seen if g[2] == q.address], list(range(3334)))

    def test_round_trip_time(self):
        """§15 verlangt 1/5 ms, allein gemessen (Phase 7). Hier laufen andere Tests daneben: doppelt."""
        a, b = self.spawn(self.home(), "a", "b")
        a.do("""
            hit = threading.Event()
            com.openchannel("pong", lambda m: hit.set())
        """)
        b.do("com.openchannel('ping', lambda m: com.send('pong', m.data))")
        a.do("""
            t = []
            for i in range(1000):
                hit.clear(); z = time.perf_counter()
                com.send("ping", i); assert hit.wait(5)
                t.append((time.perf_counter() - z) * 1000)
            t.sort()
        """)
        p50, p99 = a("t[500]"), a("t[990]")
        # zwei Nachrichten mit je einer Bestaetigung an den Absender
        self.assertLessEqual(p50, 2.0)
        self.assertLessEqual(p99, 10.0)


if __name__ == "__main__":
    unittest.main()
