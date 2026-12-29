"""Funde der Code-Pruefung (P7_bericht.md): was im Betrieb haengen blieb, still verschwand oder endlos lief."""
import time

from ._helpers import WebCase, Ws, free_port, http


class RobustCase(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p = cls.spawn()


class RunsTest(RobustCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p.do("""
            import threading
            starts = {"kind": 0, "dienst": 0}
            @app.background("kind")
            async def kind(run):
                starts["kind"] += 1
                run.save(1)
                t = asyncio.ensure_future(asyncio.sleep(60)); await asyncio.sleep(0); t.cancel()
                await t
            @app.service("dienst")
            async def dienst(run):
                starts["dienst"] += 1
            @app.background("einzeln")
            async def einzeln(run):
                note("einzeln", "an"); await asyncio.sleep(0.5); note("einzeln", "aus")
            @app.background("viele_meldungen")
            async def viele_meldungen(run, n):
                for i in range(n): run.progress(i / n, str(i))
        """)
        cls.p.serve(background=True)

    def test_run_that_cancels_itself_fails_once(self):
        id_ = self.p("app.runs.start('kind').id")
        self.until(lambda: self.p(f"app.runs.get({id_!r}).status") == "fehler", what="fehler")
        self.assertIn("cancelled from inside", self.p(f"app.runs.get({id_!r}).error"))
        self.assertEqual(self.p("starts['kind']"), 1)

    def test_service_that_returns_is_started_again(self):
        self.until(lambda: self.p("starts['dienst']") >= 2, what="zweiter Start")

    def test_parallel_counts_for_all_apps_of_a_process(self):
        self.p.do("""
            zweite = FastTB("Zwei", app_instance=tb)
            zweite.serve(host="127.0.0.1", port=0, blocking=False, background=True)
        """)
        ids = self.p("[app.runs.start('einzeln').id for _ in range(3)]")
        self.until(lambda: all(self.p(f"app.runs.get({i!r}).status") == "fertig" for i in ids), what="alle fertig")
        self.assertEqual([v for _, v in self.notes("einzeln")], ["an", "aus"] * 3)
        self.p.do("zweite.close()")
        self.assertEqual(self.p("app.runs.start('rechnen', n=1, log='x').status in ('wartet', 'läuft')"), True)

    def test_arguments_that_are_not_json_leave_nothing(self):
        self.fails("TypeError", self.p, "app.runs.start('einzeln', x={1, 2})")
        # the service of this class may be between its two writes: only what stays counts
        self.until(lambda: self.p("""[k for k in tb_web.runs._ns().list("a::")
            if not tb_web.runs._ns().exists("r::" + k[3:])]""") == [], 5, "nothing is left")

    def test_old_events_go(self):
        self.p.do("from toolboxv2.tb_web import runs as r; r.KEEP_EVENTS = 20")
        id_ = self.p("app.runs.start('viele_meldungen', n=60).id")
        self.until(lambda: self.p(f"app.runs.get({id_!r}).status") == "fertig", what="fertig")
        self.assertLessEqual(self.p(f"len(r._ns().list('e::{id_}::'))"), 21)


class EndTest(RobustCase):

    def test_stop_while_a_run_just_ended(self):
        """Der Eintrag ist schon weg oder seine Loop zu: beides darf stop() nicht abbrechen."""
        self.p.do("""
            from toolboxv2.tb_web import runs as r
            zu = asyncio.new_event_loop(); zu.close()
            runner = r.Runner().start()
            runner._interrupt("gibtsnicht")
            runner._active["alt"] = ("x", zu, asyncio.Future(loop=zu))
            runner._interrupt("alt"); del runner._active["alt"]
            runner.stop()
        """)
        self.assertFalse(self.p("runner._thread.is_alive()"))
        self.assertFalse(self.p("r._ns().exists(f'w::{runner.address}')"))

    def test_background_worker_ends_although_a_thread_blocks(self):
        (self.tmp / "stau.py").write_text(
            "import asyncio, time\nfrom toolboxv2.tb_web.tests._app import app\n"
            "@app.background('stau')\nasync def stau(run):\n    run.save(1)\n"
            "    print('drin', flush=True)\n    await asyncio.to_thread(time.sleep, 60)\n")
        w = self.command("bg", "stau:app", wait_for="ready")
        self.p.do("import toolboxv2.tb_web.runs as r; r.register('stau', lambda run: None)")
        self.p("app.runs.start('stau').id")
        self.until(lambda: "drin" in w.log.read_text(), what="Lauf hat begonnen")
        w.terminate()
        self.assertEqual(w.wait(20), 0, w.log.read_text()[-2000:])

    def test_silent_ws_clients_do_not_hold_up_the_end(self):
        p = self.spawn(home=self.make_home("ende"))
        p.do("""
            @app.websocket("/ws/traege", auth=False)
            class Traege:
                async def on_message(self, payload, session, conn_id, request): await asyncio.sleep(60)
        """)
        p.serve()
        p.do("""
            import socket
            stumm = []
            for _ in range(4):
                s = socket.create_connection(("127.0.0.1", srv.effective_port))
                s.sendall(b"GET /ws/traege HTTP/1.1\\r\\nHost: localhost\\r\\nUpgrade: websocket\\r\\nConnection: Upgrade\\r\\n"
                          b"Sec-WebSocket-Version: 13\\r\\nSec-WebSocket-Key: dGhlIHNhbXBsZSBub25jZQ==\\r\\n\\r\\n")
                assert b" 101 " in s.recv(4096)
                s.sendall(b"\\x81\\x81\\0\\0\\0\\x001")          # eine Nachricht, danach liest er nie
                stumm.append(s)
            time.sleep(0.5)
        """)
        t = time.monotonic()
        p.do("app.close()")
        self.assertLess(time.monotonic() - t, 6)
        self.assertEqual(p("srv.loop.is_closed()"), True)


class WebTest(RobustCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p.do("""
            import threading
            faeden = []
            @app.websocket("/ws/schlange", auth=False)
            class Schlange:
                async def on_connect(self, session, conn_id): faeden.append(threading.get_ident())
                async def on_message(self, payload, session, conn_id, request): faeden.append(threading.get_ident())
            @app.websocket("/ws/lahm", auth=False)
            class Lahm:
                async def on_message(self, payload, session, conn_id, request): await asyncio.sleep(0.25)
            @app.get("/dreier", auth=False)
            def dreier(): return 200, {"X-Eigen": "1"}, {"a": 1}
            def lang(): time.sleep(16); return Result.ok("spaet")
            tb.tb(mod_name="Probe", name="open_lang", api=True)(lang)
            @app.get("/nackt", auth=False)
            def nackt(): return "<p>hallo</p>"
        """)
        cls.p.serve()

    def test_a_ws_handler_always_runs_on_the_same_loop(self):
        """Queue, Lock und Task aus einer Nachricht muessen in der naechsten noch gehen."""
        for _ in range(3):
            ws = Ws(self.p.port, "/ws/schlange")
            other = Ws(self.p.port, "/ws/lahm")
            for i in range(5):              # andere Handler belegen inzwischen wechselnde Loops
                other.send(i)
                time.sleep(0.1)
                ws.send(i)
            ws.close()
            other.close()
        self.until(lambda: self.p("len(faeden)") == 18, what="alle Aufrufe")
        self.assertEqual(self.p("len(set(faeden))"), 1)

    def test_a_module_handler_too_whichever_path_reaches_it(self):
        """/ws mit `handler` in der Nachricht und /ws/<Mod>/<name>: dieselbe Funktion, dieselbe Loop."""
        self.p.do("""
            loops = []
            async def _loop(payload=None, conn_id=None, **_):
                loops.append(id(asyncio.get_running_loop()))
            @tb.tb(mod_name="Probe", websocket_handler="open_loop")
            def _register_loop(app=None): return {"on_message": _loop}
        """)
        for path in ("/ws/Probe/open_loop", "/ws") * 2:
            ws = Ws(self.p.port, path)
            ws.send({"handler": "Probe/open_loop"})
            time.sleep(0.2)
            ws.close()
        self.until(lambda: self.p("len(loops)") == 4, what="alle Aufrufe")
        self.assertEqual(self.p("len(set(loops))"), 1)

    def test_answer_with_a_dict_as_body_arrives(self):
        a = http(self.p.port, "/dreier")
        self.assertEqual((a.json, a.headers["X-Eigen"]), ({"a": 1}, "1"))

    def test_module_function_may_take_as_long_as_the_manifest_says(self):
        self.assertEqual(http(self.p.port, "/api/Probe/open_lang", timeout=40).status, 200)

    def test_style_setting_belongs_to_its_app(self):
        before = len(http(self.p.port, "/nackt").body)
        self.p.do("""
            ohne = FastTB("Ohne", app_instance=tb); ohne.inject_style = False
            s2 = ohne.serve(host="127.0.0.1", port=0, blocking=False, background=False)
        """)
        self.assertEqual(len(http(self.p.port, "/nackt").body), before)
        self.p.do("ohne.close()")

    def test_many_cpu_jobs_at_once_all_finish(self):
        self.p.do("""
            import operator
            async def alle(): return len(await asyncio.gather(*[app.run_cpu(operator.add, i, 1) for i in range(400)]))
            fertig = asyncio.run(asyncio.wait_for(alle(), 60))
        """, timeout=70)
        self.assertEqual(self.p("fertig"), 400)

    def test_hot_reload_message_reaches_the_page(self):
        self.p.do("app.hot_reload = True")
        self.assertIn("location.host+'/ws'", self.p("app.hot_reload_script()"))

    def test_published_ws_port_is_the_http_port(self):
        port = free_port()
        self.p.do(f"from toolboxv2.tb_web import endpoint as e; import json; d = json.loads(e.publish_endpoint(port={port}).read_text())")
        self.assertEqual(self.p("(d['port'], d['ws_port'])"), [port, port])

    def test_login_page_gets_the_whole_address(self):
        a = http(self.p.port, "/zu?id=5&b=2", headers={"Accept": "text/html"})
        self.assertTrue(a.headers["Location"].endswith("?next=/zu%3Fid%3D5%26b%3D2"), a.headers["Location"])

    def test_expired_session_goes(self):
        got = self.p("""(lambda m, s: (m.update_session(s), m._pending(s.session_id), s.session_id in m._pending_updates)[1:])(
            app._server.worker._session_manager,
            __import__("toolboxv2.tb_web.session", fromlist=["x"]).SessionData.authenticated_session("u", "u", max_age=-5))""")
        self.assertEqual(got, [None, False])


class NoHubTest(RobustCase):

    def test_web_server_starts_without_tb_com_and_connects_later(self):
        self.p.do("""
            from toolboxv2.tb_web import _wire, ws as w
            w.RETRY_S = 0.3
            echt, _wire.com = _wire.com, lambda *a: (_ for _ in ()).throw(OSError("tb_com geht nicht auf"))
        """)
        self.p.serve()
        self.assertEqual(http(self.p.port, "/frei").status, 200)
        self.p.do("_wire.com = echt")
        self.until(lambda: self.p("w.hub()._opened"), what="Kanal offen")


class SettingsTest(RobustCase):

    def test_no_hint_about_keys_nobody_wrote(self):
        self.p.do("tb_web.settings.load()")
        self.assertNotIn("is ignored", self.p.stderr())


class FreshHomeTest(RobustCase):

    def test_many_processes_start_together_on_a_new_folder(self):
        """`database is locked`: Web- und bg-Worker starten auf einem frischen Server gleichzeitig."""
        procs = self.spawn(4)
        begin = time.time() + 1
        for p in procs:
            p.begin(f"""
                from toolboxv2.tb_data.store import Store
                for n in range(40):
                    time.sleep(max(0, {begin} + n * 0.1 - time.time()))
                    Store(HOME / f"frisch{{n}}", "t").close()
            """, x=True)
        for p in procs:
            p._answer(60)


class HubDiesTest(WebCase):

    def test_first_broadcast_after_a_worker_died_arrives_once(self):
        """Der tote Worker war der Vermittler von tb_com: Die anderen melden sich erst beim naechsten."""
        for n in range(3):
            home = self.make_home(f"tot{n}")
            a = self.spawn(home=home).serve()
            b, c = self.spawn(2, home=home)
            b.serve()
            ws = Ws(b.port, "/ws/raum/x")
            ws.send({"raum": "R"})
            ws.recv()
            c.do("from toolboxv2.tb_web import ws; ws.hub().install(tb)")
            c("asyncio.run(tb.ws_broadcast('R', {'i': -1}))")
            self.assertEqual(ws.recv(), {"i": -1})
            a.kill()
            self.assertTrue(c("asyncio.run(tb.ws_broadcast('R', {'i': 0}))"))
            self.assertTrue(c("asyncio.run(tb.ws_broadcast('R', {'i': 1}))"))
            self.assertEqual([ws.recv(), ws.recv()], [{"i": 0}, {"i": 1}])
            self.assertTrue(ws.quiet())
            ws.close()
