"""specs.md §8 und §6 (service): echte Befehle `python -m toolboxv2.tb_web web|bg`, Anzahl, Dienste."""
import signal
import textwrap
import time

from ._helpers import APP, WebCase, free_port, http


class CommandTest(WebCase):

    def test_web_and_bg_as_two_commands(self):
        """So laeuft es auf dem Server: der Web-Worker nimmt an, der bg-Worker rechnet."""
        port, home = free_port(), self.make_home("befehle")
        self.command("web", APP, "--port", port, home=home, wait_for="Serving on")
        run_id = http(port, "/start").json["id"]
        look = self.spawn(home=home)
        time.sleep(1.5)
        self.assertEqual(look(f"app.runs.get({run_id!r}).status"), "wartet")       # web rechnet nicht selbst
        bg = self.command("bg", APP, home=home, wait_for="background worker ready")
        self.until(lambda: look(f"app.runs.get({run_id!r}).status") == "fertig")
        bg.send_signal(signal.SIGTERM)
        self.assertEqual(bg.wait(10), 0)

    def test_web_command_fails_loud_on_a_busy_port(self):
        """nginx kennt feste Ports: ausweichen waere still falsch."""
        p = self.spawn().serve()
        c = self.command("web", APP, "--port", p.port)
        self.assertNotEqual(c.wait(20), 0)
        self.assertIn("in use", c.log.read_text())

    def test_sigterm_hands_the_run_over_at_once(self):
        """Geplantes Ende: ein Lauf mit Stand geht sofort weiter und zaehlt nicht als Fehlversuch."""
        look = self.spawn()
        one = self.command("bg", APP, wait_for="ready")
        id_ = look("app.runs.start('rechnen', n=400, s=0.02, log='term').id")
        self.until(lambda: look(f"app.runs.get({id_!r}).state"))
        self.command("bg", APP, wait_for="ready")
        one.send_signal(signal.SIGTERM)
        self.assertEqual(one.wait(12), 0)
        ended = time.monotonic()
        self.until(lambda: len({pid for pid, _ in self.notes("term")}) == 2, 3, "sofort uebernommen")
        self.assertLess(time.monotonic() - ended, 3)
        look(f"app.runs.get({id_!r}).cancel()")


class DesiredTest(WebCase):

    def test_rule(self):
        p = self.spawn()
        for args, wanted in (("1, waiting_s=0", 1), ("1, waiting_s=1.9", 1), ("1, waiting_s=2", 2),
                             ("4, waiting_s=99", 4), ("3, idle_s=59", 3), ("3, idle_s=60", 2), ("1, idle_s=999", 1),
                             ("0", 1), ("9", 4), ("2, waiting_s=5, idle_s=99", 3),
                             ("0, min=0", 0), ("4, waiting_s=5, max=9", 5)):
            with self.subTest(args):
                self.assertEqual(p(f"tb_web.bg.desired({args})"), wanted)

    def test_limits_from_the_manifest(self):
        p = self.spawn(home=self.make_home("grenzen", workers={"background": {"min": 2, "max": 3}}))
        self.assertEqual([p("tb_web.bg.desired(0)"), p("tb_web.bg.desired(3, waiting_s=9)")], [2, 3])

    def test_load_measures_the_real_state(self):
        """Ohne Worker wartet der Lauf; ein Worker mit Lauf ist nicht frei; nur ein freier darf enden."""
        home = self.make_home("last")
        look = self.spawn(home=home)
        id_ = look("app.runs.start('rechnen', n=200).id")
        time.sleep(1.2)
        got = look("tb_web.bg.load()")
        self.assertEqual((got["workers"], got["free"]), (0, []))
        self.assertTrue(1 < got["waiting_s"] < 5, got)
        busy = self.spawn(home=home).serve(background=True)
        self.until(lambda: look(f"app.runs.get({id_!r}).status") == "läuft")
        self.until(lambda: (g := look("tb_web.bg.load()"))["workers"] == 1 and g["free"] == [])
        free = self.spawn(home=home).serve(background=True)
        self.until(lambda: look("tb_web.bg.load()")["free"] == [free.pid])
        self.assertEqual(look("tb_web.bg.load()")["waiting_s"], 0)
        time.sleep(1)
        self.assertGreater(look("tb_web.bg.load()")["idle_s"], 0.9)
        busy.kill()
        free.kill()
        self.until(lambda: look("tb_web.bg.load()")["workers"] == 0, 10, "Tote Worker zaehlen nicht")


class ServiceTest(WebCase):

    def setUp(self):
        self.home = self.make_home(self._testMethodName)

    def module(self, body):
        (self.home / "dienst.py").write_text("from toolboxv2.tb_web.tests._app import *\n"
                                             "from toolboxv2.tb_web.tests._app import app\n" + textwrap.dedent(body))

    def test_exactly_one_and_the_other_takes_over(self):
        self.module("""
            @app.service("herz")
            async def herz(run):
                while True:
                    note("herz", time.time()); await asyncio.sleep(0.1)
        """)
        ps = [self.command("bg", "dienst:app", home=self.home, cwd=self.home, wait_for="ready") for _ in range(2)]
        self.until(lambda: len(self.notes("herz")) > 5)
        time.sleep(1.5)
        pids = {pid for pid, _ in self.notes("herz")}
        self.assertEqual(len(pids), 1)
        first = next(p for p in ps if p.pid in pids)
        first.kill()
        self.until(lambda: len({pid for pid, _ in self.notes("herz")}) == 2, 12, "Uebernahme")
        beats = sorted((float(t), pid) for pid, t in self.notes("herz"))
        self.assertEqual(sum(a[1] != b[1] for a, b in zip(beats, beats[1:])), 1, "beide liefen gleichzeitig")

    def test_restart_after_1_2_4_seconds(self):
        self.module("""
            @app.service("faellt")
            async def faellt(run):
                note("faellt", time.time()); raise ValueError("mit Absicht")
        """)
        self.command("bg", "dienst:app", home=self.home, cwd=self.home, wait_for="ready")
        self.until(lambda: len(self.notes("faellt")) >= 4, 20)
        t = [float(v) for _, v in self.notes("faellt")]
        for i, wanted in enumerate((1, 2, 4)):
            with self.subTest(wanted):
                self.assertTrue(wanted <= t[i + 1] - t[i] < wanted + 0.9, t[i + 1] - t[i])
