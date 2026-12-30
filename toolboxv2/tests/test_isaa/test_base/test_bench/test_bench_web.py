"""Web-UI: starten, live zusehen, laden - von aussen ueber HTTP (Specs S19, S23, S25; v2 G6, G21-G26)."""
import io
import json
import os
import shutil
import signal
import socket
import subprocess
import sys
import time
import unittest
import urllib.error
import urllib.request
import zipfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from toolboxv2.mods.isaa.base.bench import paths  # noqa: E402

from bench_betrieb import ALTER_BERICHT, BENCH, Umgebung, arbeiter, bericht  # noqa: E402


def aufgaben_prozesse(rid: str) -> list[int]:
    import psutil
    return [p.pid for p in psutil.process_iter(["cmdline"]) if "_job" in (c := p.info["cmdline"] or []) and rid in " ".join(c)]


class WebTest(unittest.TestCase):

    def setUp(self):
        self.u = Umgebung().use(self)
        self.modelle()
        eigene = self.u.home / ".data" / "isaa_bench" / "tasks"
        eigene.mkdir(parents=True)
        self.u.tasks = eigene
        self.u.task()
        self.start()

    def modelle(self):
        self.u.llm.models.update(gut=arbeiter("echo 56 > antwort.txt; touch extra.txt"),
                                 schlecht=arbeiter("touch extra.txt"))

    def start(self):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        self.logf = open(self.u.root / "ui.log", "ab")
        self.addCleanup(self.logf.close)
        self.proc = subprocess.Popen([sys.executable, "-m", BENCH, "ui", "--port", str(self.port)], cwd=self.u.root,
                                     env={**os.environ, **self.u.env()}, stdout=self.logf, stderr=self.logf)
        self.addCleanup(self.stop, self.proc)
        ende = time.time() + 40
        while time.time() < ende:
            try:
                return self.http("/isaabench/api/config")
            except (urllib.error.URLError, ConnectionError):
                if self.proc.poll() is not None:
                    break
                time.sleep(0.2)
        self.fail("UI startet nicht: " + (self.u.root / "ui.log").read_text(errors="replace")[-2000:])

    @staticmethod
    def stop(proc):
        if proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(15)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(5)

    def http(self, path, data=None, raw=False, **headers):
        req = urllib.request.Request(f"http://127.0.0.1:{self.port}{path}",
                                     data=None if data is None else json.dumps(data).encode(),
                                     headers={"Content-Type": "application/json", **headers})
        with urllib.request.urlopen(req, timeout=20) as r:
            body = r.read()
        return body if raw else json.loads(body)

    def lauf(self, *modelle, **kw):
        return self.http("/isaabench/api/runs", {"models": [{"id": m, "model": f"openai/{m}"} for m in modelle],
                                       "adapters": ["stream"], "tasks": "eigene", "sandbox": "local", **kw})["id"]

    def warte(self, rid, soll=("fertig",), t=120):
        ende = time.time() + t
        while time.time() < ende:
            d = self.http(f"/isaabench/api/runs/{rid}")
            if d["status"] in soll:
                return d
            time.sleep(0.2)
        self.fail(f"Lauf {rid}: {d}")

    def fertiger_lauf(self, bericht_datei_oder_report) -> str:
        """Ein Lauf auf der Platte, wie ihn runs.py hinterlaesst. Rueckgabe: '<lauf>/<auftrag>'."""
        self.n = getattr(self, "n", 0) + 1
        rid = f"20260101-00000{self.n}-abcd"
        d = self.u.home / ".data" / "isaa_bench" / "runs" / rid
        (d / "jobs" / "00_x").mkdir(parents=True)
        if isinstance(bericht_datei_oder_report, Path):
            shutil.copy(bericht_datei_oder_report, d / "jobs" / "00_x" / "report.json")
        else:
            bericht_datei_oder_report.save(d / "jobs" / "00_x" / "report.json")
        (d / "jobs" / "00_x" / "start.json").write_text('{"pid": 1, "create_time": 0}')
        (d / "run.json").write_text(json.dumps({"id": rid, "created": "2026-01-01T00:00:00", "jobs": [
            {"job_id": "00_x", "model_id": f"m{self.n}", "model": "openai/x", "adapter": "row"}]}))
        return f"{rid}/00_x"

    def test_lauf_live_und_laden(self):
        """Wie ein Pruefer: Lauf starten, Fortschritt sehen, Ergebnis lesen, Berichte laden."""
        self.assertIn("Bench", self.http("/", raw=True).decode())
        rid = self.lauf("gut", "schlecht")
        d = self.warte(rid)
        jobs = {j["model_id"]: j for j in d["jobs"]}
        self.assertEqual("local", d["sandbox"])
        self.assertEqual((1, 1), (jobs["gut"]["done"], jobs["gut"]["total"]))
        self.assertEqual([(100.0, 1), (20.0, 0)], [(jobs[m]["score"], jobs[m]["passed"]) for m in ("gut", "schlecht")])
        with self.subTest("Herunterladen"):
            self.assertIn(b"schlecht", self.http(f"/isaabench/api/runs/{rid}/dashboard.html", raw=True))
            z = zipfile.ZipFile(io.BytesIO(self.http(f"/isaabench/api/runs/{rid}/reports.zip", raw=True)))
            self.assertIn("dashboard.html", z.namelist())
            rep = json.loads(z.read(next(n for n in z.namelist() if n.startswith("gut"))))
            self.assertIn("+56", rep["results"][0]["diff"])
        with self.subTest("Neustart der UI behaelt den Lauf"):
            self.stop(self.proc)
            self.start()
            self.assertEqual("fertig", self.http(f"/isaabench/api/runs/{rid}")["status"])

    def test_config_nennt_aufgaben_adapter_und_sandbox(self):
        c = self.http("/isaabench/api/config")
        self.assertEqual(["stream", "page"], [a["name"] for a in c["adapters"]][:2])
        self.assertEqual(len(list((paths.PKG_TASKS).glob("*/task.yaml"))), len(c["tasks"]["paket"]["tasks"]))
        self.assertEqual(["rechnen"], [t["id"] for t in c["tasks"]["eigene"]["tasks"]])
        self.assertEqual({"ok", "why"}, set(c["docker"]))
        self.assertNotIn("judge", c)

    def test_beide_prompts_ergeben_zwei_auftraege(self):
        self.u.task("knapp", prompt_poor="rechne mal")
        d = self.warte(self.lauf("schlecht", only=["knapp"], prompt="both"))
        self.assertEqual([("schlecht", "good"), ("schlecht_poor", "poor")], [(j["model_id"], j["prompt"]) for j in d["jobs"]])

    def test_nacheinander_steht_im_lauf_und_gilt_auch_beim_nachholen(self):
        self.u.task("zweite")
        self.u.llm.models["gut"] = lambda p, b: 401
        rid = self.lauf("gut", parallel=False)
        self.warte(rid)
        spec = next((self.u.home / ".data" / "isaa_bench" / "runs" / rid).rglob("spec.json"))
        self.assertEqual(1, json.loads(spec.read_text())["slots"])
        spec.unlink()
        self.http(f"/isaabench/api/runs/{rid}/retry", {})
        self.warte(rid)
        self.assertEqual(1, json.loads(spec.read_text())["slots"])

    def test_einzelne_aufgaben_waehlen(self):
        self.u.task("zweite")
        rid = self.lauf("schlecht", only=["zweite"])
        self.assertEqual(1, self.warte(rid)["jobs"][0]["total"])

    def test_alter_lauf_oeffnen_und_vergleichen(self):
        alt, neu, lokal = (self.fertiger_lauf(x) for x in (ALTER_BERICHT, bericht("a"), bericht("b", "local")))
        with self.subTest("Alte Laeufe bleiben sichtbar"):
            j = self.http(f"/isaabench/api/runs/{alt.split('/')[0]}")["jobs"][0]
            self.assertEqual((75.0, True, 0), (j["score"], j["legacy"], j["missing"]))
            self.assertIn(b"logik-1", self.http(f"/isaabench/api/runs/{alt.split('/')[0]}/dashboard.html", raw=True))
        with self.subTest("nicht mit neuen vergleichen"), self.assertRaises(urllib.error.HTTPError) as cm:
            self.http(f"/isaabench/api/compare.html?jobs={alt},{neu}")
        self.assertEqual(400, cm.exception.code)
        html = self.http(f"/isaabench/api/compare.html?jobs={neu},{lokal}", raw=True).decode()
        daten = json.JSONDecoder().raw_decode(html.split("const D = ", 1)[1])[0]
        self.assertEqual(["docker", "local"], [r["metadata"]["sandbox"] for r in daten["reports"]])
        for falsch, code in ((neu, 400), (f"{neu},{neu}", 400), (f"{neu},../../x/y", 404),
                             (f"{neu},{neu.split('/')[0]}/gibtsnicht", 404)):
            with self.subTest(falsch), self.assertRaises(urllib.error.HTTPError) as cm:
                self.http("/isaabench/api/compare.html?jobs=" + falsch)
            self.assertEqual(code, cm.exception.code)

    def test_sprache_folgt_dem_manifest(self):
        self.assertIn("Neuer Lauf", self.http("/", raw=True).decode())
        r = subprocess.run([sys.executable, "-c", "from toolboxv2 import tb_manifest as t; "
                            "t.save_manifest(t.schema.TBManifest(), t.manifest_file()); t.set_values({'app.language': 'en'})"],
                           env={**os.environ, **self.u.env()}, capture_output=True, text=True)
        self.assertEqual(0, r.returncode, r.stderr)
        self.assertIn("New run", self.http("/", raw=True).decode())

    @unittest.skipIf(os.name == "nt", "ein einzelnes Strg+C laesst sich unter Windows nicht gezielt senden")
    def test_ein_strg_c_beendet_die_ui(self):
        """Nutzer: 'ich kann nicht Strg+C druecken.' Das erste wurde verschluckt."""
        self.proc.send_signal(signal.SIGINT)
        self.assertEqual(0, self.proc.wait(8))
        self.assertNotIn("Traceback", (self.u.root / "ui.log").read_text(errors="replace"))

    def test_abbrechen(self):
        self.u.llm.models["gut"] = lambda p, b: time.sleep(30) or "x"
        rid = self.lauf("gut")
        self.warte(rid, ("läuft",))
        self.http(f"/isaabench/api/runs/{rid}/cancel", {})
        self.warte(rid, ("abgebrochen",), 15)

    def warte_auf_modell(self, n=1):
        ende = time.time() + 60
        while len(self.u.llm.asked("gut")) < n and time.time() < ende:
            time.sleep(0.1)

    def test_nach_abbruch_nachholen_und_fertiges_behalten(self):
        """G34, G35: Abbruch in der zweiten Aufgabe, die erste laeuft nicht noch einmal."""
        self.u.task("zweite", prompt="ZWEITE Aufgabe: 7*8 in antwort.txt")
        haengt, erste = [True], []

        def modell(prompt, body):
            if not body.get("tools"):
                return "ok"
            if "ZWEITE" not in json.dumps(body["messages"]):
                erste.append(1)
            elif haengt[0]:
                haengt.append(1)
                return time.sleep(30) or "x"
            plan = [("load_tools", {"tools": ["shell"]}), ("shell", {"command": "echo 56 > antwort.txt"}),
                    ("final_answer", {"answer": "fertig", "success": True})]
            return ("CALL", *plan[min(sum(len(m.get("tool_calls") or []) for m in body["messages"]), 2)])
        self.u.llm.models["gut"] = modell

        def bis_zweite_haengt(n):
            ende = time.time() + 60
            while len(haengt) < n and time.time() < ende:
                time.sleep(0.1)
            self.assertGreaterEqual(len(haengt), n)
        rid = self.lauf("gut")
        bis_zweite_haengt(2)
        ende = time.time() + 60
        while not self.http(f"/isaabench/api/runs/{rid}")["jobs"][0]["done"] and time.time() < ende:      # sie laufen nebeneinander
            time.sleep(0.1)
        with self.subTest("nicht waehrend er laeuft"), self.assertRaises(urllib.error.HTTPError) as cm:
            self.http(f"/isaabench/api/runs/{rid}/retry", {})
        self.assertEqual(400, cm.exception.code)
        self.http(f"/isaabench/api/runs/{rid}/cancel", {})
        self.assertEqual(1, self.warte(rid, ("abgebrochen",), 15)["missing"])
        einmal, haengt[0] = len(erste), False
        self.http(f"/isaabench/api/runs/{rid}/retry", {})
        d = self.warte(rid)
        self.assertEqual((0, 2, 2, 80.0), (d["missing"], d["jobs"][0]["passed"], d["jobs"][0]["total"], d["jobs"][0]["score"]))
        self.assertEqual(einmal, len(erste))

    def test_abgebrochenes_nachholen_behaelt_den_bericht(self):
        """G35"""
        self.u.task("zweite")
        self.u.llm.models["gut"] = lambda p, b: 401
        rid = self.lauf("gut")
        self.assertEqual(2, self.warte(rid)["missing"])
        self.u.llm.models["gut"] = lambda p, b: time.sleep(30) or "x"
        n = len(self.u.llm.asked("gut"))
        self.http(f"/isaabench/api/runs/{rid}/retry", {})
        self.warte_auf_modell(n + 1)
        self.http(f"/isaabench/api/runs/{rid}/cancel", {})
        d = self.warte(rid, ("fertig",), 15)
        self.assertEqual((2, 0.0), (d["missing"], d["jobs"][0]["score"]))
        self.assertIn(b"401", self.http(f"/isaabench/api/runs/{rid}/dashboard.html", raw=True))

    @unittest.skipIf(os.name == "nt", "SIGKILL gibt es unter Windows nicht")
    def test_toter_prozess_heisst_nicht_laeuft(self):
        self.u.llm.models["gut"] = lambda p, b: time.sleep(30) or "x"
        rid = self.lauf("gut")
        ende = time.time() + 30
        while not self.u.llm.asked("gut") and time.time() < ende:
            time.sleep(0.1)
        os.kill(self.http(f"/isaabench/api/runs/{rid}")["jobs"][0]["pid"], signal.SIGKILL)
        d = self.warte(rid, ("fehlgeschlagen",), 15)
        self.assertTrue(d["jobs"][0]["error"])
        ende = time.time() + 10                 # der naechste Takt der UI raeumt auf
        while aufgaben_prozesse(rid) and time.time() < ende:
            time.sleep(0.2)
        self.assertEqual([], aufgaben_prozesse(rid), "sie fragen sonst weiter das Modell")
        self.modelle()
        self.http(f"/isaabench/api/runs/{rid}/retry", {})
        self.assertEqual(100.0, self.warte(rid)["jobs"][0]["score"])

    @unittest.skipIf(os.name == "nt", "SIGKILL gibt es unter Windows nicht")
    def test_naechster_lauf_raeumt_auf_wenn_ui_und_auftrag_zugleich_starben(self):
        """Gefunden in OODA 4: Arbeitskopien blieben liegen."""
        from toolboxv2.mods.isaa.base.bench.sandbox import left_over
        self.u.llm.models["gut"] = lambda p, b: time.sleep(30) or "x"
        rid = self.lauf("gut")
        ende = time.time() + 30
        while not self.u.llm.asked("gut") and time.time() < ende:
            time.sleep(0.1)
        pid = self.http(f"/isaabench/api/runs/{rid}")["jobs"][0]["pid"]
        self.proc.kill()
        self.proc.wait(5)
        os.kill(pid, signal.SIGKILL)
        self.assertTrue(left_over(f"{rid}-00"))
        self.start()
        self.modelle()
        self.warte(self.lauf("gut"))
        self.assertEqual([], aufgaben_prozesse(rid))
        self.assertEqual([], left_over(f"{rid}-00"))

    def test_fremde_seite_kommt_nicht_durch(self):
        for h in ({"Origin": "https://boese.example"}, {"Host": "boese.example"}):
            with self.subTest(h), self.assertRaises(urllib.error.HTTPError) as cm:
                self.http("/isaabench/api/runs", {"models": [], "adapters": []}, **h)
            self.assertIn(cm.exception.code, (401, 403))
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.http("/isaabench/api/runs", raw=True, Host="boese.example")
        self.assertIn(cm.exception.code, (401, 403))

    def test_falsche_eingaben(self):
        gut = {"models": [{"id": "x", "model": "openai/gut"}], "adapters": ["stream"], "tasks": "eigene",
               "sandbox": "local"}
        for falsch in ({"models": []}, {"adapters": ["quatsch"]}, {"adapters": ["row"]}, {"tasks": "../../etc"},
                       {"sandbox": "offen"}, {"only": ["gibtsnicht"]}, {"timeout": -1},
                       {"repeat": 21}, {"repeat": -1}, {"repeat": "viele"}, {"repeat": 1.5}, {"repeat": True}):
            body = {**gut, **falsch}
            with self.subTest(body), self.assertRaises(urllib.error.HTTPError) as cm:
                self.http("/isaabench/api/runs", body)
            self.assertEqual(400, cm.exception.code)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.http("/isaabench/api/runs/..%2f..%2fetc")
        self.assertEqual(404, cm.exception.code)


if __name__ == "__main__":
    unittest.main()
