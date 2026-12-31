"""Die Web-UI des Bench in der localUI (Specs v2 G77), und wann sich ein Lauf fortsetzen laesst (G75)."""
import asyncio
import inspect
import json
import os
import re
import sys
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import Umgebung, arbeiter  # noqa: E402

from toolboxv2.mods.isaa.base.bench import paths  # noqa: E402
from toolboxv2.mods.isaa.base.bench.runs import RunManager  # noqa: E402


class LocalUITest(unittest.TestCase):

    def test_starten_aus_der_local_ui(self):
        from toolboxv2.tb_core.localUI.tests._helpers import UI
        u = Umgebung().use(self)
        eigene = u.home / ".data" / "isaa_bench" / "tasks"
        u.tasks = eigene
        u.task()
        u.llm.models["gut"] = arbeiter("echo 56 > antwort.txt")

        class Home:
            root, cmd = u.root, staticmethod(lambda *a: [sys.executable, "-m", "toolboxv2", *map(str, a)])
            env = staticmethod(lambda: {**os.environ, **u.env()})
        ui = UI(Home)
        self.addCleanup(ui.stop)
        ui.ready()
        self.assertEqual(["isaa bench"], [i["title"] for i in ui.get("catalog")["items"] if i["kind"] == "app" and "bench" in i["name"].lower()])
        # neben isaa und isaa loop, die gleichnamige Adressen haben
        for name in ("isaa", "IsaaLoop"):
            self.assertTrue(ui.post("run", kind="app", name=name)["url"])
        self.assertEqual("/isaabench", ui.post("run", kind="app", name="bench")["url"])
        status, _, seite = ui.raw("GET", "/isaabench")
        self.assertEqual((200, True), (status, b"Neuer Lauf" in seite or b"New run" in seite))
        ordner = Path(ui.http("GET", "/isaabench/api/config")[1]["tasks"]["eigene"]["path"])
        self.assertEqual(eigene, ordner)
        antwort = ui.http("POST", "/isaabench/api/runs", {"models": [{"id": "gut", "model": "openai/gut"}], "adapters": ["stream"],
                                                          "tasks": "eigene", "sandbox": "local"})
        self.assertEqual(200, antwort[0], antwort)
        ui.post("unmount", source="app:bench")
        self.assertEqual(404, ui.raw("GET", "/isaabench/api/runs")[0])
        ui.post("run", kind="app", name="bench")
        ende = time.time() + 90
        while (lauf := ui.http("GET", f"/isaabench/api/runs/{antwort[1]['id']}")[1])["status"] in ("wartet", "läuft") and time.time() < ende:
            time.sleep(0.3)
        self.assertEqual(("fertig", 80.0), (lauf["status"], lauf["jobs"][0]["score"]), lauf)

    def test_nur_dieser_rechner(self):
        """Die App startet Programme: auch nicht, wenn ein Server sie einhaengt, den andere erreichen."""
        from toolboxv2.mods.isaa.base.bench.webapp.app import build_app
        from toolboxv2.tb_web.request import ParsedRequest
        app = build_app(RunManager(Path(tempfile.mkdtemp())))
        self.assertGreater(len(app._routes), 10)
        for route in app._routes:
            self.assertTrue(route.path == "/" or route.path.startswith("/isaabench"), route.path)
            for environ in ({"REMOTE_ADDR": "10.0.0.7", "HTTP_HOST": "localhost"},
                            {"REMOTE_ADDR": "127.0.0.1", "HTTP_HOST": "localhost", "HTTP_X_FORWARDED_FOR": "10.0.0.7"},
                            {"REMOTE_ADDR": "127.0.0.1", "HTTP_HOST": "boese.example"}):
                request = object.__new__(ParsedRequest)
                request.environ = environ
                with self.subTest(f"{route.method} {route.path}"):
                    self.assertIn("request", inspect.signature(route.handler).parameters)
                    self.assertEqual(403, asyncio.run(route.handler(request=request))[0])


class FortsetzenTest(unittest.TestCase):
    """Ein Lauf geht nur mit denselben Aufgaben weiter."""

    def setUp(self):
        self.u = Umgebung().use(self)
        self.u.task("eins")
        self.u.task("zwei")
        self.m = RunManager(self.u.root / "runs")
        with mock.patch("toolboxv2.mods.isaa.base.bench.runs.check_target"):
            self.rid = self.m.create({"m": "openai/gut"}, ["stream"], self.u.tasks, kind="local")
        self.m.cancel(self.rid)

    def fortsetzen(self):
        with mock.patch("toolboxv2.mods.isaa.base.bench.runs.check_target"):
            n = self.m.retry(self.rid)
        self.m.cancel(self.rid)
        return n

    def lauf(self, **neu):
        f = self.m.run_dir(self.rid) / "run.json"
        d = {**json.loads(f.read_text(encoding="utf-8")), **neu}
        f.write_text(json.dumps({k: v for k, v in d.items() if v is not None}), encoding="utf-8")

    def test_dieselben_aufgaben(self):
        self.assertEqual(2, self.fortsetzen())
        checks = self.u.tasks / "eins" / "checks.py"
        checks.write_text(checks.read_text(encoding="utf-8") + "\n# repariert\n", encoding="utf-8")
        self.u.task("drei")
        self.assertEqual(2, self.fortsetzen(), "Checks und neue Aufgaben stören nicht")

    def test_geaendert_oder_weg(self):
        import shutil
        auftrag = self.u.tasks / "eins" / "task.yaml"
        auftrag.write_text(auftrag.read_text(encoding="utf-8").replace("7*8", "8*7"), encoding="utf-8")
        with self.assertRaisesRegex(ValueError, r"geändert: eins\."):
            self.fortsetzen()
        shutil.rmtree(self.u.tasks / "zwei")
        with self.assertRaisesRegex(ValueError, r"geändert: eins, zwei\."):
            self.fortsetzen()
        self.assertEqual("abgebrochen", self.m.status(self.rid)["status"], "nichts angefasst")

    def test_was_zur_aufgabe_gehoert(self):
        import shutil

        from toolboxv2.mods.isaa.base.bench.loader import fingerprint, load_tasks
        ziel = self.u.root / "kopie" / "web-preise-offen"
        shutil.copytree(paths.PKG_TASKS / "web-preise-offen", ziel, ignore=shutil.ignore_patterns("__pycache__"))
        kennung = lambda: fingerprint(load_tasks(ziel.parent)[0])  # noqa: E731
        vorher = kennung()
        (ziel / "wrong" / "verschwiegen.json").unlink()
        self.assertEqual(vorher, kennung())
        for datei in ("files/backup/backup.env", "pages/almspeicher.at/s3-tarife.html"):
            with (ziel / datei).open("a") as f:
                f.write("\n")
            self.assertNotEqual(vorher, vorher := kennung(), datei)

    def test_laeufe_von_frueher(self):
        self.lauf(prints=None)
        self.assertEqual(2, self.fortsetzen(), "eigene Aufgaben gehen weiter")
        self.lauf(task_dir=str(paths.PKG_TASKS.resolve()), only=["tresor-gesperrt", "stream-umlaute"])
        with self.assertRaisesRegex(ValueError, "tresor-gesperrt, stream-umlaute"):
            self.fortsetzen()


class LoeschenTest(unittest.TestCase):
    """Alte Laeufe loeschen (G78, G79)."""

    def setUp(self):
        from datetime import datetime, timedelta
        self.u = Umgebung().use(self)
        self.u.task("eins")
        self.m = RunManager()
        self.ids = []
        for tage in (40, 10, 0):
            with mock.patch("toolboxv2.mods.isaa.base.bench.runs.check_target"):
                rid = self.m.create({"m": "openai/gut"}, ["stream"], self.u.tasks, kind="local")
            f = self.m.run_dir(rid) / "run.json"
            d = json.loads(f.read_text(encoding="utf-8"))
            d["created"] = (datetime.now() - timedelta(days=tage, minutes=1)).isoformat(timespec="seconds")
            f.write_text(json.dumps(d), encoding="utf-8")
            self.m.cancel(rid)
            self.ids.append(rid)

    def cli(self, *argv, antwort=None):
        import contextlib
        import io

        from toolboxv2.mods.isaa.base.bench.main import main
        out = io.StringIO()
        with contextlib.redirect_stdout(out), mock.patch("builtins.input", side_effect=[antwort] if antwort is not None else EOFError):
            code = asyncio.run(main(["delete", *argv]))
        return code, out.getvalue()

    def da(self):
        return {r["id"] for r in self.m.list()}

    def test_erst_fragen(self):
        alt, mittel, neu = self.ids
        for antwort in ("", "nein", None):
            code, text = self.cli("--older-than", "30", antwort=antwort)
            self.assertEqual((1, set(self.ids)), (code, self.da()), text)
        self.assertIn("--yes", text)
        self.assertEqual(0, self.cli("--older-than", "30", antwort="ja")[0])
        self.assertEqual({mittel, neu}, self.da())
        self.assertEqual({mittel, neu}, {p.name for p in self.m.root.iterdir()}, "nichts bleibt liegen")

    def test_ohne_angabe_nur_zeigen(self):
        code, text = self.cli()
        self.assertEqual((0, set(self.ids)), (code, self.da()))
        self.assertTrue(all(i in text for i in self.ids))

    def test_falsche_angaben_loeschen_nichts(self):
        for argv in ((self.ids[0], "20200101-000000-abcd"), (self.ids[0], ".."), (self.ids[0], "--all"), ("--older-than", "-1")):
            with self.subTest(argv):
                self.assertEqual((1, set(self.ids)), (self.cli(*argv, "--yes")[0], self.da()))

    def test_laufende_bleiben(self):
        wartet = self.ids[0]
        (self.m.run_dir(wartet) / "cancelled").unlink()
        with self.assertRaisesRegex(ValueError, "läuft noch"):
            self.m.delete(wartet)
        self.assertEqual(1, self.cli(self.ids[1], wartet, "--yes")[0])
        self.assertEqual(set(self.ids), self.da())
        code, text = self.cli("--all", "--yes")
        self.assertEqual((0, {wartet}), (code, self.da()))
        self.assertIn(f"bleibt: {wartet}", text)

    def test_festgehaltene_datei_laesst_den_lauf_ganz(self):
        with mock.patch("os.rename", side_effect=PermissionError("in Benutzung")), self.assertRaises(OSError):
            self.m.delete(self.ids[0])
        self.assertEqual("abgebrochen", self.m.status(self.ids[0])["status"])


if __name__ == "__main__":
    unittest.main()
