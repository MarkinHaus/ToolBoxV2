"""specs.md §6: was FastTB heute kann, bleibt; dazu background, service, runs."""
import os
import unittest
from pathlib import Path

from ._helpers import WebCase, http


class FastTbTest(WebCase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.p = cls.spawn().serve(background=True)
        cls.port = cls.p.port

    def test_parameters_from_path_query_json_and_form(self):
        self.assertEqual(http(self.port, "/mal/3/4?plus=5").json, {"r": 17})
        self.assertEqual(http(self.port, "/mal/3/4").json, {"r": 12})
        self.assertEqual(http(self.port, "/post", data={"name": "Ä"}).json, {"name": "Ä"})
        form = {"Content-Type": "application/x-www-form-urlencoded"}
        self.assertEqual(http(self.port, "/post", data=b"name=a%20b", headers=form).json, {"name": "a b"})
        a = http(self.port, "/post", data={})
        self.assertIn("name", a.text)
        self.assertEqual(a.status, 500)

    def test_every_return_type(self):
        self.p.do("""
            from toolboxv2.tb_web import FastTB as _F
            big = HOME / "gross.bin"; big.write_bytes(b"z" * 200_000)
            def gen():
                yield b"a"; yield b"b"
            async def agen():
                yield b"c"; yield b"d"
            values = {"none": None, "dict": {"a": 1}, "liste": [1, 2], "text": "hallo", "html": "<p>x</p>",
                      "bytes": b"\\x00\\x01", "zwei": (201, {"b": 2}), "drei": (202, {"X-Eigen": "ja"}, b"roh"),
                      "umleitung": Result.redirect("/frei"), "datei": Result.file_path(str(big), "g.bin") if hasattr(Result, "file_path") else None}
            for name, v in values.items():
                app.get("/typ/" + name, auth=False)(lambda v=v: v)
            app.get("/typ/gen", auth=False)(lambda: gen())
            app.get("/typ/agen", auth=False)(lambda: agen())
        """)
        get = lambda n: http(self.port, f"/typ/{n}")            # noqa: E731
        self.assertEqual(get("none").json, {"status": "ok"})
        self.assertEqual(get("dict").json, {"a": 1})
        self.assertEqual(get("liste").json, [1, 2])
        self.assertEqual(get("text").json, {"result": "hallo"})
        self.assertIn("<p>x</p>", get("html").text)
        self.assertIn("text/html", get("html").headers["Content-Type"])
        self.assertEqual(get("bytes").body, b"\0\1")
        self.assertEqual((get("zwei").status, get("zwei").json), (201, {"b": 2}))
        self.assertEqual((get("drei").status, get("drei").headers["X-Eigen"], get("drei").body), (202, "ja", b"roh"))
        self.assertEqual((get("umleitung").status, get("umleitung").headers["Location"]), (302, "/frei"))
        self.assertEqual((get("gen").body, get("agen").body), (b"ab", b"cd"))

    def test_other_methods_and_route(self):
        self.p.do("""
            for m in ("put", "delete", "patch"):
                getattr(app, m)("/m", auth=False)(lambda m=m: {"m": m})
            app.route("/beide", methods=["GET", "POST"], auth=False)(lambda: {"ok": 1})
        """)
        for m in ("PUT", "DELETE", "PATCH"):
            self.assertEqual(http(self.port, "/m", method=m).json, {"m": m.lower()})
        self.assertEqual([http(self.port, "/beide", method=m).status for m in ("GET", "POST", "PUT")], [200, 200, 404])

    def test_mount_and_unmount_another_app(self):
        self.p.do("""
            other = FastTB("Zwei", app_instance=tb)
            other.get("/", auth=False)(lambda: {"zwei": "start"})
            other.get("/zwei/x", auth=False)(lambda: {"zwei": "x"})
        """)
        self.assertEqual(self.p('app.mount_app(other, "zwei", "quelle")'), [])
        self.assertEqual(http(self.port, "/zwei").json, {"zwei": "start"})
        self.assertEqual(http(self.port, "/zwei/x").json, {"zwei": "x"})
        self.p.do("""
            def fremd(): return {}
            fremd.__module__ = "anderes.modul"
            third = FastTB("Drei", app_instance=tb); third.get("/zwei/x", auth=False)(fremd)
        """)
        self.assertEqual(self.p('app.mount_app(third, "drei", "andere")'), ["GET /zwei/x"])
        self.assertEqual(http(self.port, "/zwei/x").json, {"zwei": "x"})
        self.p('app.unmount_app("quelle")')
        self.assertEqual(http(self.port, "/zwei/x").status, 404)

    def test_docs_and_welcome_page(self):
        self.assertIn("/mal/{a}/{b}", http(self.port, "/docs").text)
        a = http(self.port, "/")
        self.assertEqual(a.status, 200)
        self.assertIn("from toolboxv2.tb_web import FastTB", a.text.replace("&#x27;", "'"))

    def test_run_cpu(self):
        self.p.do("""
            import math
            @app.get("/cpu", auth=False)
            async def cpu(): return {"r": await app.run_cpu(math.factorial, 5)}
        """)
        self.assertEqual(http(self.port, "/cpu").json, {"r": 120})

    @unittest.skipIf(os.name == "nt", "os.kill(pid, 0) prueft unter Windows nicht, sondern beendet")
    def test_cpu_processes_recover_and_end_with_the_worker(self):
        """Ein abgestuerzter Rechenprozess wird ersetzt; ein getoeteter Worker laesst keinen zurueck."""
        p = self.spawn()
        p.do("""
            import signal
            async def cpu(fn, *a): return await app.run_cpu(fn, *a)
            pid = asyncio.run(cpu(os.getpid)); os.kill(pid, signal.SIGKILL); time.sleep(0.3)
            pid = asyncio.run(cpu(os.getpid))
        """)
        pid = p("pid")
        os.kill(pid, 0)
        p.kill()

        def gone():
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return True
            return Path(f"/proc/{pid}/stat").exists() and Path(f"/proc/{pid}/stat").read_text().split()[2] == "Z"
        self.until(gone, 5, "Rechenprozess beendet")

    def test_background_locally_in_the_same_process(self):
        """serve() mit Vorgabe: kein zweiter Prozess noetig."""
        self.assertEqual(self.p("asyncio.run(app.runs.start('viele', n=3, s=0.01, log='lokal').wait(10))"), 3)
        self.assertEqual({pid for pid, _ in self.notes("lokal")}, {self.p.pid})

    def test_start_from_a_route(self):
        run_id = http(self.port, "/start").json["id"]
        self.until(lambda: self.p(f"app.runs.get({run_id!r}).status") == "fertig")

    def test_run_knows_its_user(self):
        token = self.p("login('laeufer')")
        a = http(self.port, "/start", token=token).json["id"]
        b = http(self.port, "/start").json["id"]
        self.assertEqual(self.p(f"[app.runs.get(i).user for i in {[a, b]!r}]"), ["id-laeufer", ""])
        self.assertEqual(self.p("[r.id for r in app.runs.list(user='id-laeufer')]"), [a])

    def test_register_without_fasttb(self):
        """Fuer Mods wie isaa: dasselbe ohne FastTB-App."""
        self.p.do("""
            async def ohne(run, x): return x + 1
            tb_web.runs.register("ohne", ohne)
        """)
        self.assertEqual(self.p("asyncio.run(tb_web.runs.start('ohne', x=1).wait(10))"), 2)

    def test_ws_push_from_a_background_run(self):
        from ._helpers import Ws
        ws = Ws(self.port, "/ws/frei")
        ws.send('"wer"')
        cid = ws.recv()["id"]
        self.p.do(f"""
            async def schickt(run): await tb.ws_send({cid!r}, {{"aus": "lauf"}})
            tb_web.runs.register("schickt", schickt); tb_web.runs.start("schickt")
        """)
        self.assertEqual(ws.recv(), {"aus": "lauf"})
        ws.close()
