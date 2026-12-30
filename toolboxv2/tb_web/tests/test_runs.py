"""specs.md §7: jede Zeile der beiden Tabellen, mit echten Prozessen und echten Abstuerzen."""
import time
import unittest
from unittest.mock import patch

from .. import runs
from ._helpers import WebCase


class RunsCase(WebCase):
    """`web` startet Laeufe, `bg` fuehrt sie aus."""

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.web, cls.bg = cls.spawn(2)
        cls.bg.serve(background=True)

    def start(self, call, p=None) -> str:
        return (p or self.web)(f"app.runs.start({call}).id")

    def look(self, id_, what="status", p=None):
        return (p or self.web)(f"app.runs.get({id_!r}).{what}")

    def reaches(self, id_, status, timeout=15):
        self.until(lambda: self.look(id_) == status, timeout, f"{status} (ist {self.look(id_)})")


class ApiTest(RunsCase):

    def test_from_start_to_result(self):
        id_ = self.start("'rechnen', n=3, log='a'")
        self.assertEqual(self.web(f"asyncio.run(app.runs.get({id_!r}).wait(10))"), 3)
        for p in (self.web, self.bg):
            self.assertEqual([self.look(id_, w, p) for w in ("status", "progress", "text", "state", "result", "error")],
                             ["fertig", 1.0, "Schritt 3", 3, 3, ""])
        self.assertEqual({pid for pid, _ in self.notes("a")}, {self.bg.pid})

    def test_start_is_fast(self):
        """§16: zurueck in hoechstens 50 ms."""
        self.start("'viele', n=1")
        took = self.web("(lambda t: [(lambda s: (app.runs.start('viele', n=1, s=0), t.perf_counter() - s)[1])"
                        "(t.perf_counter()) for _ in range(20)])(time)")
        self.assertLess(sorted(took)[10], 0.05, took)
        self.assertLess(max(took), 0.2, took)

    def test_start_can_be_awaited(self):
        self.web.do("""
            async def go(): return (await app.runs.start('viele', n=1)).id
            got = asyncio.run(go())
        """)
        self.reaches(self.web("got"), "fertig")

    def test_unknown_name_and_unknown_id(self):
        e = self.fails("UnknownRun", self.web, "app.runs.start('gibtsnicht')")
        self.assertIn("rechnen", e.text)
        self.assertTrue(e.is_web_error)
        self.fails("KeyError", self.web, "app.runs.get('gibtsnicht')")

    def test_error_of_the_function(self):
        id_ = self.start("'wirft'")
        self.reaches(id_, "fehler")
        self.assertEqual(self.look(id_, "error"), "ValueError: mit Absicht")
        e = self.fails("WebError", self.web, f"asyncio.run(app.runs.get({id_!r}).wait(5))")
        self.assertIn("mit Absicht", e.text)
        self.assertIn("Traceback", self.bg.stderr())

    def test_result_that_is_not_json(self):
        id_ = self.start("'nicht_json'")
        self.reaches(id_, "fehler")
        self.assertIn("TypeError", self.look(id_, "error"))

    def test_sync_function(self):
        self.assertEqual(self.web("asyncio.run(app.runs.start('sync', n=3).wait(10))"), 3)

    def test_limit_s(self):
        id_ = self.start("'knapp'")
        self.reaches(id_, "fehler", 5)
        self.assertIn("RunTimeout", self.look(id_, "error"))
        self.fails("RunTimeout", self.web, f"asyncio.run(app.runs.get({id_!r}).wait(5))")

    def test_wait_gives_up_after_its_timeout_the_run_does_not(self):
        id_ = self.start("'viele', n=4")
        self.fails("TimeoutError", self.web, f"asyncio.run(app.runs.get({id_!r}).wait(0.2))")
        self.reaches(id_, "fertig")

    def test_list_by_name_in_order(self):
        ids = [self.start("'sync', n=1") for _ in range(3)]
        got = self.bg("[r.id for r in app.runs.list(name='sync')]")
        self.assertEqual([i for i in got if i in ids], ids)
        self.assertEqual(self.bg("app.runs.list(name='nie')"), [])

    def test_events_first_the_current_state_then_every_change(self):
        """200 Meldungen, so schnell es geht: beim Zuschauer im anderen Prozess fehlt keine, keine kommt doppelt."""
        self.web.do("""
            async def watch():
                run = app.runs.start('meldet', n=200)
                return [(e["status"], e["text"]) async for e in run.events()]
            got = asyncio.run(watch())
        """)
        got = self.web("got")
        self.assertEqual(got[-1][0], "fertig")
        texts = [t for s, t in got if s == "läuft" and t]
        self.assertEqual(texts, [str(i) for i in range(int(texts[0]), 200)])
        self.assertLess(int(texts[0]), 100)

    def test_events_of_a_finished_run(self):
        id_ = self.start("'viele', n=1")
        self.reaches(id_, "fertig")
        self.web.do(f"""
            async def watch(): return [e["status"] async for e in app.runs.get({id_!r}).events()]
            got = asyncio.run(watch())
        """)
        self.assertEqual(self.web("got"), ["fertig"])

    def test_waiting_worker_starts_at_once(self):
        """Der Worker schaut alle 0,5 s nach; ein Weckruf ueber tb_com macht es sofort."""
        took = []
        for _ in range(9):
            id_ = self.start("'viele', n=0")
            self.reaches(id_, "fertig")
            took.append(self.look(id_, "_rec()['since']") - self.look(id_, "_rec()['created']"))
            time.sleep(0.05)
        self.assertLess(sorted(took)[4], 0.12, took)

    def test_events_are_live(self):
        """Eine Meldung ist in unter 0,5 s beim Zuschauer."""
        self.web.do("""
            async def watch():
                delays = []
                async for e in app.runs.start('uhr').events():
                    if e["text"]: delays.append(time.time() - float(e["text"]))
                return delays
        """)
        self.bg.do("""
            async def uhr(run):
                for _ in range(5):
                    await asyncio.sleep(0.2); run.progress(0.5, str(time.time()))
            tb_web.runs.register("uhr", uhr)
        """)
        self.web.do("tb_web.runs.register('uhr', None); got = asyncio.run(watch())")
        self.assertLess(max(self.web("got")), 0.5)

    def test_parallel_limits_one_worker(self):
        """`rechnen` hat parallel=1: der zweite Lauf wartet, `viele` laeuft daneben."""
        one, two = self.start("'rechnen', n=20, s=0.05"), self.start("'rechnen', n=1")
        self.reaches(one, "läuft")
        self.assertEqual(self.web("asyncio.run(app.runs.start('viele', n=1, s=0).wait(5))"), 1)
        self.assertEqual([self.look(one), self.look(two)], ["läuft", "wartet"])
        self.reaches(two, "fertig")
        self.assertEqual(self.look(one), "fertig")


    def test_first_come_first_served(self):
        ids = [self.start(f"'rechnen', n=1, s=0.01, reihe={i}") for i in range(8)]
        for id_ in ids:
            self.reaches(id_, "fertig")
        self.assertEqual([v for _, v in self.notes("reihe")], [str(i) for i in range(8)])


class ControlTest(RunsCase):

    def test_cancel_running_waiting_and_finished(self):
        run, waits = self.start("'rechnen', n=1000"), self.start("'rechnen', n=1")
        self.reaches(run, "läuft")
        self.web(f"app.runs.get({waits!r}).cancel()")
        self.assertEqual(self.look(waits), "abgebrochen")
        self.web(f"app.runs.get({run!r}).cancel()")
        self.reaches(run, "abgebrochen", 3)
        self.fails("RunCancelled", self.web, f"asyncio.run(app.runs.get({run!r}).wait(5))")
        done = self.start("'viele', n=1")
        self.reaches(done, "fertig")
        self.web(f"app.runs.get({done!r}).cancel()")
        self.assertEqual(self.look(done), "fertig")

    def test_cancel_reaches_a_function_that_only_waits(self):
        id_ = self.start("'stumm', s=60")
        self.reaches(id_, "läuft")
        self.web(f"app.runs.get({id_!r}).cancel()")
        self.reaches(id_, "abgebrochen", 3)

    def test_cancel_a_sync_function(self):
        id_ = self.start("'sync', n=500")
        self.reaches(id_, "läuft")
        self.web(f"app.runs.get({id_!r}).cancel()")
        self.reaches(id_, "abgebrochen", 3)

    def test_pause_frees_the_slot_and_resume_goes_on(self):
        id_ = self.start("'rechnen', n=40, log='pause'")
        self.until(lambda: self.look(id_, "state"))
        self.web(f"app.runs.get({id_!r}).pause()")
        self.reaches(id_, "pausiert", 3)
        state = self.look(id_, "state")
        self.assertTrue(0 < state < 40)
        self.assertEqual(self.web("asyncio.run(app.runs.start('rechnen', n=1).wait(5))"), 1)     # Platz ist frei
        time.sleep(0.3)
        self.assertEqual([self.look(id_), self.look(id_, "state")], ["pausiert", state])
        self.web(f"app.runs.get({id_!r}).resume()")
        self.reaches(id_, "fertig")
        self.assertEqual([v for _, v in self.notes("pause")], [str(i) for i in range(40)])

    def test_adopt_goes_on_from_the_given_state(self):
        id_ = self.web("app.runs.adopt('rechnen', 7, n=10, log='adopt').id")
        self.reaches(id_, "fertig")
        self.assertEqual(self.notes("adopt"), [(self.bg.pid, "7"), (self.bg.pid, "8"), (self.bg.pid, "9")])


class LostWorkerTest(RunsCase):
    """`one` arbeitet, `two` kommt dazu, `one` verschwindet."""

    @classmethod
    def setUpClass(cls):
        WebCase.setUpClass.__func__(cls)
        cls.web = cls.spawn()

    def setUp(self):
        self.one = self.spawn().serve(background=True)

    def two(self):
        return self.spawn().serve(background=True)

    def test_8_runs_with_state_survive_a_kill(self):
        """§16: alle 8 fertig, uebernommen in hoechstens 10 s, jeder Schritt hoechstens einmal doppelt."""
        ids = [self.start(f"'viele', n=10, s=0.2, log='k{i}'") for i in range(8)]
        self.until(lambda: all(self.look(i, "state") for i in ids))
        two = self.two()
        self.one.kill()
        killed = time.monotonic()
        self.until(lambda: any(pid == two.pid for i in range(8) for pid, _ in self.notes(f"k{i}")), 10, "Uebernahme")
        self.assertLess(time.monotonic() - killed, 10)
        for id_ in ids:
            self.reaches(id_, "fertig")
        for i in range(8):
            steps = [int(v) for _, v in self.notes(f"k{i}")]
            self.assertEqual(sorted(set(steps)), [*range(10)])
            self.assertLessEqual(len(steps), 11)

    def test_without_state_it_is_an_error_and_never_starts_again(self):
        id_ = self.start("'stumm', s=60")
        self.reaches(id_, "läuft")
        self.two()
        self.one.kill()
        self.reaches(id_, "fehler", 12)
        self.assertIn("WorkerLost", self.look(id_, "error"))
        self.fails("WorkerLost", self.web, f"asyncio.run(app.runs.get({id_!r}).wait(5))")
        self.assertEqual(len(self.notes("stumm")), 1)

    def test_short_silence_does_not_count_as_lost(self):
        """Eingefroren fuer 3 s: derselbe Worker macht weiter."""
        id_ = self.start("'rechnen', n=30, s=0.05, log='still'")
        self.until(lambda: self.look(id_, "state"))
        self.two()
        self.freeze(self.one, 3)
        self.reaches(id_, "fertig")
        self.assertEqual({pid for pid, _ in self.notes("still")}, {self.one.pid})

    def test_old_worker_that_comes_back_is_turned_away(self):
        """Eingefroren, bis ein anderer uebernommen hat: save() -> RunLost, oder der Runner bricht ihn vorher ab."""
        id_ = self.start("'eigensinn', s=0.05")
        self.until(lambda: self.look(id_, "state"))
        two = self.two()
        import signal
        self.one.p.send_signal(signal.SIGSTOP)
        self.until(lambda: any(pid == two.pid for pid, _ in self.notes("eigensinn")), 25, "Uebernahme")
        self.one.p.send_signal(signal.SIGCONT)
        ended = self.until(lambda: self.notes("eigensinn_ende"), 10, "Ende beim alten")
        self.assertEqual([pid for pid, _ in ended], [self.one.pid])
        self.assertIn(ended[0][1], ("RunLost", "CancelledError"))
        written = len([1 for pid, _ in self.notes("eigensinn") if pid == self.one.pid])
        time.sleep(0.5)
        self.assertEqual(len([1 for pid, _ in self.notes("eigensinn") if pid == self.one.pid]), written)
        self.assertEqual(self.look(id_), "läuft")
        self.web(f"app.runs.get({id_!r}).cancel()")
        self.reaches(id_, "abgebrochen", 3)

    def freeze(self, p, s):
        import signal
        p.p.send_signal(signal.SIGSTOP)
        time.sleep(s)
        p.p.send_signal(signal.SIGCONT)

    def tearDown(self):
        for id_ in self.web("[r.id for r in app.runs.list() if r.status in ('wartet', 'läuft')]"):
            self.web(f"app.runs.get({id_!r}).cancel()")
        for p in self._procs[1:]:
            if p.p.poll() is None:
                p.kill()


class TriesTest(RunsCase):

    def test_after_3_lost_workers_it_is_over(self):
        """Ein Lauf, der jeden Worker mitreisst, laeuft nicht ewig."""
        self.bg.do("app.close()")
        self.web.do("""
            def toedlich(run): pass
            tb_web.runs.register("toedlich", toedlich)
        """)
        id_ = self.start("'toedlich'")
        code = """
            async def toedlich(run):
                await run.save(1); note("toedlich"); os._exit(9)
            tb_web.runs.register("toedlich", toedlich)
        """
        for n in (1, 2, 3):
            p = self.spawn()
            p.do(code)
            p.do("srv = app.serve(port=0, blocking=False, background=True)")
            self.until(lambda: len(self.notes("toedlich")) == n, 20, f"Versuch {n}")
            p.p.wait(10)
        p = self.spawn()
        p.do(code)
        p.serve(background=True)
        self.reaches(id_, "fehler", 20)
        self.assertIn("WorkerLost", self.look(id_, "error"))
        self.assertEqual(len(self.notes("toedlich")), 3)


class KeepTest(WebCase):

    def test_finished_runs_go_after_keep_days_open_ones_stay(self):
        """keep_days=0: beim naechsten Aufraeumen (Start eines bg-Workers) weg."""
        home = self.make_home("keep", workers={"background": {"keep_days": 0}})
        a = self.spawn(home=home).serve(background=True)
        done = a("app.runs.start('viele', n=1).id")
        self.until(lambda: a(f"app.runs.get({done!r}).status") == "fertig")
        paused = a("app.runs.start('rechnen', n=1000).id")
        self.until(lambda: a(f"app.runs.get({paused!r}).state"))
        a(f"app.runs.get({paused!r}).pause()")
        self.until(lambda: a(f"app.runs.get({paused!r}).status") == "pausiert")
        self.spawn(home=home).serve(background=True)
        self.until(lambda: done not in a("[r.id for r in app.runs.list()]"), 5, "aufgeraeumt")
        self.fails("KeyError", a, f"app.runs.get({done!r})")
        self.assertEqual(a(f"app.runs.get({paused!r}).status"), "pausiert")

    def test_default_keeps_them(self):
        a = self.spawn().serve(background=True)
        done = a("app.runs.start('viele', n=1).id")
        self.until(lambda: a(f"app.runs.get({done!r}).status") == "fertig")
        b = self.spawn().serve(background=True)
        time.sleep(1.5)
        self.assertEqual(b(f"app.runs.get({done!r}).result"), 1)


class InterruptedStart(unittest.TestCase):

    def test_ctrl_c_while_starting_leaves_no_runner_behind(self):
        """Nachgestellt an jeder Stelle, an der start() unterbrochen werden kann. Der Laeufer lief sonst weiter
        und las aus der schon geschlossenen Datenbank."""
        real = runs.Runner.start
        for before in (True, False):
            made = []

            def start(runner):
                made.append(runner)
                if not before:
                    real(runner)
                raise KeyboardInterrupt

            with self.subTest(before=before), patch.object(runs, "_ns"), patch.object(runs, "_listen"), \
                    patch.object(runs, "cleanup"), patch.object(runs.Runner, "_scan"), patch.object(runs.Runner, "start", start):
                with self.assertRaises(KeyboardInterrupt):
                    runs.acquire_runner()
                runs.release_runner()
                self.assertTrue(made[0]._stop.is_set())
                self.assertFalse(made[0]._thread and made[0]._thread.is_alive())
                self.assertEqual((0, None), (runs._users, runs._shared))
