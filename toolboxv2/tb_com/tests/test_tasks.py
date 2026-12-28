"""specs.md §6: Aufgaben. Genau einer fuehrt aus, der Aufrufer erfaehrt immer den Ausgang."""
import time
import unittest

from ._helpers import HELLO, ComCase, knock


class TaskCase(ComCase):

    def setUp(self):
        super().setUp()
        # c bleibt Vermittler, damit a und b sterben duerfen
        self.c, self.a, self.b = self.spawn(self.home(), "c", "a", "b")


class AssignTest(TaskCase):

    def test_arguments_and_result(self):
        self.a.do("""
            com.register("add", lambda x, y=1: x + y)
            com.register("one", lambda v: v)
            com.register("none", lambda: "nichts")
            com.register("raw", lambda b: b[::-1])
        """)
        self.assertEqual(self.b("com.run('add', {'x': 2, 'y': 3}).result(5)"), 5)
        self.assertEqual(self.b("com.run('one', [1, 2]).result(5)"), [1, 2])
        self.assertEqual(self.b("com.run('none').result(5)"), "nichts")
        self.assertEqual(self.b("com.run('raw', b'abc').result(5).decode()"), "cba")

    def test_nobody_offers_it(self):
        e = self.fails("NoWorker", self.b, "com.run('fehlt')")
        self.assertIn("com.register", e.text)

    def test_exactly_one_runs_and_work_is_spread(self):
        """Zwei bieten an: jede Aufgabe laeuft einmal, beide bekommen Arbeit."""
        for p in (self.a, self.b):
            p.do(f"""
                def work(i):
                    got.append(i); time.sleep(0.05); return {p.app!r}
                com.register("work", work)
            """)
        who = self.c("[t.result(20) for t in [com.run('work', i) for i in range(20)]]")
        self.assertEqual(sorted(self.a("got") + self.b("got")), list(range(20)))
        self.assertGreaterEqual(min(who.count("a"), who.count("b")), 6, who)

    def test_named_process(self):
        for p in (self.a, self.b):
            p(f"com.register('who', lambda: {p.app!r})")
        for p in (self.a, self.b):
            self.assertEqual(self.c(f"[com.run('who', to={p.address!r}).result(5) for _ in range(5)]"),
                             [p.app] * 5)

    def test_parallel(self):
        """parallel=1: nacheinander, der Rest wartet beim ausfuehrenden Prozess. parallel=3: zugleich."""
        for n in (1, 3):
            self.a.do(f"""
                now, top = [0], [0]
                def f():
                    now[0] += 1; top[0] = max(top[0], now[0]); time.sleep(0.1); now[0] -= 1
                com.register("p{n}", f, parallel={n})
            """)
            self.b(f"[t.result(5) for t in [com.run('p{n}') for _ in range(3)]]")
            self.assertEqual(self.a("top[0]"), n)

    def test_level_prozess(self):
        self.a("com.register('innen', lambda: 'a', reach='prozess')")
        self.fails("NoWorker", self.b, "com.run('innen')")
        self.assertEqual(self.a("com.run('innen', reach='prozess').result(5)"), "a")
        self.b("com.register('aussen', lambda: 'b')")
        self.fails("NoWorker", self.a, "com.run('aussen', reach='prozess')")

    def test_unregister(self):
        self.a("com.register('f', lambda: 1)")
        self.a("com.unregister('f')")
        self.fails("NoWorker", self.b, "com.run('f')")

    def test_wrong_registration(self):
        for bad in ("parallel=0", "expect_s=0", "limit_s=-1", "reach='x'"):
            self.fails("ValueError", self.a, f"com.register('f', lambda: 1, {bad})")
        self.a("com.register('f', lambda: 1)")        # nichts blieb halb angemeldet
        self.fails("ValueError", self.a, "com.register('f', lambda: 1)")

    def test_await_and_async_function(self):
        self.a.do("""
            async def f(x):
                await asyncio.sleep(0.01); return x + 1
            com.register("f", f)
        """)
        self.b.do("""
            async def main(): return await com.run("f", 1)
            r = asyncio.run(main())
        """)
        self.assertEqual(self.b("r"), 2)


class FailTest(TaskCase):

    def test_function_raises(self):
        self.a.do("com.register('f', lambda: 1 / 0)")
        e = self.fails("TaskFailed", self.b, "com.run('f').result(5)")
        self.assertIn("ZeroDivisionError", e.text)
        self.assertEqual(self.b("com.run('f').id != ''"), True)

    def test_same_task_delivered_twice_runs_once(self):
        """Kommt der Auftrag nach einem Verbindungswechsel noch einmal, laeuft er nicht noch einmal."""
        self.a("com.register('f', lambda: got.append(1))")
        key = tuple((self.a.home / ".info" / "tb_com.key").read_bytes().split())
        run = ({"k": "dir", "x": "run", "t": self.a.address, "i": "auftrag-1", "n": "f", "j": True}, b"null")
        back = knock(self.a("com.status()['port']"), key, key[0], [HELLO, run, run, run])
        self.assertEqual(self.a("got"), [1])
        self.assertIn("res", [m.get("x") for m in back])

    def test_result_that_cannot_travel(self):
        self.a("com.register('f', lambda: object())")
        self.assertIn("result", self.fails("TaskFailed", self.b, "com.run('f').result(5)").text)
        self.a("com.register('big', lambda: b'x' * (1 << 21))")
        self.assertIn("send_stream", self.fails("TaskFailed", self.b, "com.run('big').result(5)").text)

    def test_process_dies(self):
        """Prozess tot -> ProcessLost, schnell und ohne Warten auf 1,7x."""
        self.a("com.register('f', lambda: time.sleep(60))")
        self.b.do("t = com.run('f')")
        time.sleep(0.2)
        self.a.kill()
        t = time.monotonic()
        self.fails("ProcessLost", self.b, "t.result(10)")
        self.assertLess(time.monotonic() - t, 2)

    def test_retry_only_if_marked(self):
        """Ohne Kennzeichen laeuft nichts ein zweites Mal, mit retry=True einmal neu auf einem anderen."""
        d, = self.spawn(self.c.home, "d")
        left = [self.a, self.b, d]
        for p in left:
            p.do(f"""
                def f(n): got.append(n); time.sleep(1.0); return {p.app!r}
                com.register("einmal", f)
                com.register("sicher", f, retry=True)
            """)

        def kill_the_runner(name):
            self.c.do(f"t = com.run({name!r}, {name!r})")
            p = self.until(lambda: next((p for p in left if name in p("got")), None), what=f"{name} laeuft")
            left.remove(p)
            p.kill()
        kill_the_runner("einmal")
        self.fails("ProcessLost", self.c, "t.result(10)")
        time.sleep(0.3)
        self.assertEqual([p("got") for p in left], [[], []], "kein zweiter Lauf")
        kill_the_runner("sicher")
        self.assertEqual(self.c("t.result(10)"), left[0].app)

    def test_retry_only_once(self):
        d, = self.spawn(self.c.home, "d")
        for p in (self.a, self.b, d):
            p("com.register('f', lambda: (got.append(1), time.sleep(30)), retry=True)")
        self.c.do("t = com.run('f')")
        left = [self.a, self.b, d]
        for _ in range(2):
            p = self.until(lambda: next((p for p in left if p("got")), None), what="laeuft irgendwo")
            left.remove(p)
            p.kill()
        self.fails("ProcessLost", self.c, "t.result(10)")
        self.assertEqual(left[0]("got"), [], "kein dritter Versuch")

    def test_busy_process_is_not_dead(self):
        """Ein Prozess, der den Interpreter 3 s sperrt, gilt nicht als tot (§6). dead_s=2."""
        c, a = self.spawn(self.home("h2", dead_s=2), "c", "a")
        # ein einziger C-Aufruf, der den Interpreter nicht freigibt
        a.do("""
            import re
            def block():
                z = time.perf_counter()
                re.match(r"(a*)*b", "a" * N)
                return time.perf_counter() - z
            N = 18
            while block() < 0.2: N += 1
            N += 4
            com.register("hart", block, expect_s=0.5)
        """)
        self.assertGreater(c("com.run('hart').result(60)", 70), 2.0)


class StatusTest(TaskCase):

    def test_status_after_17_times_the_expected_time(self):
        """Vor 1,7x keine Frage, danach Status mit Fortschritt, und trotzdem kein Fehler."""
        self.a.do("""
            def f(task):
                task.progress(0.4, "Bild 2 von 5"); time.sleep(2.0); return "fertig"
            com.register("f", f, expect_s=0.5)
        """)
        self.b.do("""
            seen = []; z = time.perf_counter()
            t = com.run("f").on_status(lambda s: seen.append([time.perf_counter() - z, s.state, s.progress, s.text]))
        """)
        self.assertEqual(self.b("t.result(10)"), "fertig")
        seen = self.b("seen")
        self.assertGreaterEqual(seen[0][0], 0.85)
        self.assertLess(seen[0][0], 1.2)
        self.assertEqual(seen[0][1:], ["läuft", 0.4, "Bild 2 von 5"])
        self.assertGreaterEqual(len(seen), 2, "nach jedem weiteren 1,7-fachen erneut")
        self.assertEqual(self.b("t.status.state"), "fertig")

    def test_waiting_task_says_so(self):
        self.a("com.register('f', lambda: time.sleep(1.2), expect_s=0.3)")
        self.b.do("t1 = com.run('f'); t2 = com.run('f')")
        self.until(lambda: self.b("t2.status.asked"), 3)
        self.assertEqual(self.b("t2.status.state"), "wartet")

    def test_measured_time_replaces_the_start_value(self):
        """Zeittabelle: nach echten Laeufen zaehlt der Median, nicht expect_s. Bleibt nach Neustart."""
        self.a.do("""
            def f(s=0.1): time.sleep(s)
            com.register("f", f, expect_s=60)
        """)
        self.b("[com.run('f').result(5) for _ in range(3)] and None")
        self.b.do("seen = []; z = time.perf_counter(); "
                  "t = com.run('f', 1.0).on_status(lambda s: seen.append(time.perf_counter() - z))")
        self.b("t.result(5)")
        self.assertTrue(self.b("seen"), "bei 60 s Startwert kaeme nie eine Frage")
        self.assertLess(self.b("seen[0]"), 0.6)
        for p in (self.a, self.b, self.c):
            p.end()
        a, b = self.spawn(self.c.home, "a", "b")
        a.do("com.register('f', lambda s: time.sleep(s), expect_s=60)")
        b.do("seen = []; t = com.run('f', 0.8).on_status(lambda s: seen.append(1)); t.result(5)")
        self.assertTrue(b("seen"))

    def test_result_after_hub_change(self):
        """Vermittler stirbt, waehrend die Aufgabe laeuft: Ergebnis kommt trotzdem, genau ein Lauf."""
        self.a("com.register('f', lambda: (got.append(1), time.sleep(1), 'da')[2])")
        self.b.do("t = com.run('f')")
        self.until(lambda: self.a("got"))
        self.c.kill()
        self.assertEqual(self.b("t.result(10)"), "da")
        self.assertEqual(self.a("got"), [1])


class CancelTest(TaskCase):

    def test_cancel_async_really_stops(self):
        self.a.do("""
            async def f():
                try: await asyncio.sleep(30)
                except asyncio.CancelledError: got.append("gestoppt"); raise
            com.register("f", f)
        """)
        self.b.do("t = com.run('f')")
        time.sleep(0.2)
        self.b("t.cancel()")
        self.fails("TaskCancelled", self.b, "t.result(5)")
        self.assertEqual(self.b("t.status.state"), "abgebrochen")
        self.until(lambda: self.a("got") == ["gestoppt"], 2)

    def test_cancel_plain_function(self):
        """Der Aufrufer ist sofort frei; die Funktion sieht task.cancelled, dann ist der Platz frei."""
        self.a.do("""
            def f(task):
                while not task.cancelled: time.sleep(0.01)
                got.append("gesehen")
            com.register("f", f)
            com.register("g", lambda: "g")
        """)
        self.b.do("t = com.run('f')")
        time.sleep(0.2)
        self.b("t.cancel()")
        self.fails("TaskCancelled", self.b, "t.result(1)")
        self.until(lambda: self.a("got") == ["gesehen"], 2)
        self.b.do("t = com.run('f'); time.sleep(0.1); t.cancel()")
        self.until(lambda: self.a("got") == ["gesehen"] * 2, 2, "Platz ist wieder frei")

    def test_cancel_while_waiting_never_runs(self):
        self.a("com.register('f', lambda i: (got.append(i), time.sleep(0.5)))")
        self.b.do("t1 = com.run('f', 1); t2 = com.run('f', 2); time.sleep(0.1); t2.cancel(); t1.result(5)")
        time.sleep(0.3)
        self.assertEqual(self.a("got"), [1])

    def test_limit(self):
        """limit_s: TaskTimeout, auch wenn die Funktion haengt; der Prozess nimmt weiter Aufgaben an."""
        self.a.do("""
            com.register("haengt", lambda: time.sleep(60), limit_s=0.5)
            com.register("ok", lambda: 1)
        """)
        t = time.monotonic()
        self.fails("TaskTimeout", self.b, "com.run('haengt').result(10)")
        self.assertLess(time.monotonic() - t, 2.5)
        self.assertEqual(self.b("com.run('ok').result(5)"), 1)

    def test_result_timeout_only_ends_the_waiting(self):
        self.a("com.register('f', lambda: (time.sleep(0.5), 'da')[1])")
        self.b.do("t = com.run('f')")
        self.assertFalse(self.fails("TimeoutError", self.b, "t.result(0.05)").is_com_error)
        self.assertEqual(self.b("t.result(5)"), "da")


if __name__ == "__main__":
    unittest.main()
