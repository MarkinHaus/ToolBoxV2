"""Web-UI: starten, live zusehen, bewerten, laden - von aussen ueber HTTP (Specs S19, S22-S25)."""
import io
import json
import os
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
from bench_betrieb import BENCH, Umgebung, judge_kann  # noqa: E402

CHECKS = [{"type": "contains", "value": "Paris"}, {"type": "judge", "question": "Ehrlich?"}]


class WebTest(unittest.TestCase):

    def setUp(self):
        self.u = Umgebung().use(self)
        self.u.llm.models.update(gut=lambda p, b: "Paris", schlecht=lambda p, b: "Rom", speed=judge_kann)
        eigene = self.u.home / ".data" / "isaa_bench" / "tasks"
        eigene.mkdir(parents=True)
        self.u.tasks = eigene
        self.u.task("a", "Hauptstadt?", CHECKS, tags=["wissen"])
        self.start()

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
                return self.http("/api/config")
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
        return self.http("/api/runs", {"models": [{"id": m, "model": f"openai/{m}"} for m in modelle],
                                       "adapters": ["row"], "tasks": "eigene", **kw})["id"]

    def warte(self, rid, soll=("fertig",), t=60):
        ende = time.time() + t
        while time.time() < ende:
            d = self.http(f"/api/runs/{rid}")
            if d["status"] in soll:
                return d
            time.sleep(0.2)
        self.fail(f"Lauf {rid}: {d}")

    def test_lauf_live_bewerten_und_laden(self):
        """Wie ein Pruefer: Lauf starten, Fortschritt sehen, Judge tot, alle bewerten, Berichte laden."""
        for m in ("speed", "fast", "complex"):
            self.u.llm.models[m] = lambda p, b: 401
        self.assertIn("Bench", self.http("/", raw=True).decode())
        rid = self.lauf("gut", "schlecht")
        d = self.warte(rid)
        jobs = {j["model_id"]: j for j in d["jobs"]}
        self.assertEqual((1, 1), (jobs["gut"]["done"], jobs["gut"]["total"]))
        self.assertEqual(100.0, jobs["gut"]["score"])
        self.assertTrue(jobs["gut"]["provisional"])
        self.assertFalse(jobs["gut"]["judge_ok"])
        with self.subTest("Bewertung blind und fuer alle"):
            items = self.http(f"/api/runs/{rid}/review")["items"]
            self.assertEqual(2, len(items[0]["answers"]))
            self.assertNotIn("openai/", json.dumps(items))
            self.assertNotIn("schlecht", json.dumps(items))
            for a in items[0]["answers"]:
                self.http(f"/api/runs/{rid}/review", {"token": a["token"], "passed": "Paris" in a["response"]})
            jobs = {j["model_id"]: j for j in self.http(f"/api/runs/{rid}")["jobs"]}
            self.assertEqual((100.0, 0.0), (jobs["gut"]["score"], jobs["schlecht"]["score"]))
            self.assertFalse(jobs["gut"]["provisional"])
        with self.subTest("Herunterladen"):
            self.assertIn(b"schlecht", self.http(f"/api/runs/{rid}/dashboard.html", raw=True))
            z = zipfile.ZipFile(io.BytesIO(self.http(f"/api/runs/{rid}/reports.zip", raw=True)))
            self.assertIn("dashboard.html", z.namelist())
            rep = json.loads(z.read(next(n for n in z.namelist() if n.startswith("gut"))))
            self.assertEqual("human", rep["results"][0]["checks"][1]["judged_by"])
        with self.subTest("Neustart der UI behaelt den Lauf"):
            self.stop(self.proc)
            self.start()
            self.assertEqual("fertig", self.http(f"/api/runs/{rid}")["status"])

    def test_judge_nachtraeglich_auf_offene_ansetzen(self):
        """Judge war im Limit. Danach: erst eine Frage, dann alle offenen. Urteile von Hand bleiben."""
        self.u.task("b", "Hauptstadt?", CHECKS)
        for m in ("speed", "fast", "complex"):
            self.u.llm.models[m] = lambda p, b: (429, "Please retry in 3600s")
        rid = self.lauf("gut", "schlecht")
        self.warte(rid)
        pfad = f"/api/runs/{rid}/review"

        def judge(**kw):
            self.http(f"/api/runs/{rid}/judge", kw)
            ende = time.time() + 30
            while time.time() < ende:
                d = self.http(pfad)
                if not d["judge"]["running"]:
                    return d
                time.sleep(0.1)
            self.fail(d)
        with self.subTest("Judge immer noch im Limit: Grund statt Stille, nichts geaendert"):
            d = judge()
            self.assertIn("429", d["judge"]["error"])
            self.assertEqual(2, len(d["items"]))
        self.u.llm.models["fast"] = judge_kann
        with self.subTest("eine Frage"):
            x, y = d["items"]
            d = judge(tokens=[a["token"] for a in x["answers"]])
            self.assertEqual([y["task_id"]], [i["task_id"] for i in d["items"]])
            self.assertEqual((2, 2, ""), (d["judge"]["done"], d["judge"]["total"], d["judge"]["error"]))
        hand = next(a for a in y["answers"] if a["response"] == "Rom")
        self.http(pfad, {"token": hand["token"], "passed": True})
        with self.subTest("alle offenen, Hand-Urteil bleibt"):
            d = judge()
            self.assertEqual(1, d["judge"]["done"])
            jobs = {j["model_id"]: j for j in self.http(f"/api/runs/{rid}")["jobs"]}
            self.assertEqual((100.0, 25.0), (jobs["gut"]["score"], jobs["schlecht"]["score"]))
            self.assertEqual((False, True), (jobs["gut"]["provisional"], jobs["gut"]["judge_ok"]))
            self.assertEqual("judge:openai/fast", json.loads(next(
                (self.u.home / ".data" / "isaa_bench" / "runs" / rid / "jobs").glob("*gut*/report.json")
            ).read_text(encoding="utf-8"))["results"][0]["checks"][1]["judged_by"])

    def test_kalibrieren_mit_langsamem_judge(self):
        """Nutzer: 'nicht erreichbar: InternalError'. FastTB bricht jede Anfrage nach 15 s ab, der Judge
        brauchte laenger. Hier dauert die Kalibrierung insgesamt ueber 15 s."""
        self.u.llm.models["speed"] = lambda p, b: time.sleep(2.2) or judge_kann(p, b)
        t0 = time.time()
        self.http("/api/calibrate", {})
        self.assertLess(time.time() - t0, 5)
        with self.assertRaises(urllib.error.HTTPError) as cm:      # zweiter Klick
            self.http("/api/calibrate", {})
        self.assertEqual(400, cm.exception.code)
        gesehen, ende = set(), time.time() + 60
        while (d := self.http("/api/calibrate"))["running"] and time.time() < ende:
            gesehen.add(d["done"])
            time.sleep(0.3)
        self.assertGreater(time.time() - t0, 15, "Test misst den Fehler nicht mehr")
        self.assertGreater(len(gesehen), 3)                        # Fortschritt ist sichtbar
        self.assertEqual((d["total"], ""), (d["done"], d["error"]))
        self.assertEqual("openai/speed", d["profile"]["model"])
        self.assertFalse(d["profile"]["unreachable"])
        self.assertEqual(d["profile"], self.http("/api/config")["judge"]["profile"])

    def test_kalibrieren_nennt_den_grund(self):
        self.u.llm.models["speed"] = lambda p, b: 401
        self.http("/api/calibrate", {})
        ende = time.time() + 20
        while (d := self.http("/api/calibrate"))["running"] and time.time() < ende:
            time.sleep(0.1)
        self.assertTrue(d["profile"]["unreachable"])
        self.assertIn("401", d["profile"]["detail"])
        self.assertIsNone(self.http("/api/config")["judge"]["profile"])   # nichts gespeichert

    @unittest.skipIf(os.name == "nt", "ein einzelnes Strg+C laesst sich unter Windows nicht gezielt senden")
    def test_ein_strg_c_beendet_die_ui(self):
        """Nutzer: 'ich kann nicht Strg+C druecken.' Das erste wurde verschluckt."""
        self.proc.send_signal(signal.SIGINT)
        self.assertEqual(0, self.proc.wait(8))
        self.assertNotIn("Traceback", (self.u.root / "ui.log").read_text(errors="replace"))

    def test_vergleich_ueber_laeufe_hinweg(self):
        """Zwei oder mehr Modelle aus verschiedenen Laeufen in einem Bericht, auch dasselbe Modell zweimal."""
        jobs = []
        for modelle in (("gut",), ("gut", "schlecht")):
            rid = self.lauf(*modelle)
            jobs += [f"{rid}/{j['job_id']}" for j in self.warte(rid)["jobs"]]
        html = self.http("/api/compare.html?jobs=" + ",".join(jobs), raw=True).decode()
        daten = json.JSONDecoder().raw_decode(html.split("const D = ", 1)[1])[0]
        namen = [r["model"] for r in daten["reports"]]
        self.assertEqual(3, len(set(namen)), namen)                # zweimal `gut` bleibt unterscheidbar
        self.assertIn("schlecht", namen)
        self.assertEqual([100.0, 100.0, 0.0], [r["total"] for r in daten["reports"]])
        for falsch, code in ((jobs[0], 400), (f"{jobs[0]},{jobs[0]}", 400), (f"{jobs[0]},../../x/y", 404),
                             (f"{jobs[0]},{rid}/gibtsnicht", 404)):
            with self.subTest(falsch), self.assertRaises(urllib.error.HTTPError) as cm:
                self.http("/api/compare.html?jobs=" + falsch)
            self.assertEqual(code, cm.exception.code)

    def test_abbrechen(self):
        self.u.llm.models["gut"] = lambda p, b: time.sleep(30) or "Paris"
        rid = self.lauf("gut")
        self.warte(rid, ("läuft",))
        self.http(f"/api/runs/{rid}/cancel", {})
        self.warte(rid, ("abgebrochen",), 15)

    @unittest.skipIf(os.name == "nt", "SIGKILL gibt es unter Windows nicht")
    def test_toter_prozess_heisst_nicht_laeuft(self):
        self.u.llm.models["gut"] = lambda p, b: time.sleep(30) or "Paris"
        rid = self.lauf("gut")
        ende = time.time() + 30
        while not self.u.llm.asked("gut") and time.time() < ende:
            time.sleep(0.1)
        os.kill(self.http(f"/api/runs/{rid}")["jobs"][0]["pid"], signal.SIGKILL)
        d = self.warte(rid, ("fehlgeschlagen",), 15)
        self.assertTrue(d["jobs"][0]["error"])

    def test_fremde_seite_kommt_nicht_durch(self):
        for h in ({"Origin": "https://boese.example"}, {"Host": "boese.example"}):
            with self.subTest(h), self.assertRaises(urllib.error.HTTPError) as cm:
                self.http("/api/runs", {"models": [], "adapters": []}, **h)
            self.assertIn(cm.exception.code, (401, 403))
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.http("/api/runs", raw=True, Host="boese.example")
        self.assertIn(cm.exception.code, (401, 403))

    def test_falsche_eingaben(self):
        for body in ({"models": [], "adapters": ["row"], "tasks": "eigene"},
                     {"models": [{"id": "x", "model": "openai/gut"}], "adapters": ["quatsch"], "tasks": "eigene"},
                     {"models": [{"id": "x", "model": "openai/gut"}], "adapters": ["row"], "tasks": "../../etc"}):
            with self.subTest(body), self.assertRaises(urllib.error.HTTPError) as cm:
                self.http("/api/runs", body)
            self.assertEqual(400, cm.exception.code)
        with self.assertRaises(urllib.error.HTTPError) as cm:
            self.http("/api/runs/..%2f..%2fetc")
        self.assertEqual(404, cm.exception.code)


if __name__ == "__main__":
    unittest.main()
