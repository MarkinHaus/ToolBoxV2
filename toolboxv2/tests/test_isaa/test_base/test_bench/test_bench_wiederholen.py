"""Eine Aufgabe mehrmals laufen lassen: Mittel und Spanne (Specs v2 G60-G63). Die Anzeige im Browser prueft test_bench_browser.py."""
import json
import re
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import ALTER_BERICHT, Umgebung, bericht, wiederholt  # noqa: E402
from toolboxv2.mods.isaa.base.bench.core import Report  # noqa: E402


class Rechnung(unittest.TestCase):

    def test_mittel_und_spanne_der_durchgaenge(self):
        rep = wiederholt("m", (100, 20), (80, 80), (0, 80))
        self.assertEqual((60.0, (40.0, 80.0)), (rep.total, rep.spread))
        self.assertEqual((4, 6), (rep.tasks_passed, len(rep.graded)))
        wieder = Report.from_dict(json.loads(json.dumps(rep.to_dict())))
        self.assertEqual((60.0, (40.0, 80.0), ["a", "b", "a~2", "b~2", "a~3", "b~3"]),
                         (wieder.total, wieder.spread, [r.key for r in wieder.results]))

    def test_jede_aufgabe_zaehlt_gleich_viel_auch_wenn_ein_durchgang_fehlt(self):
        rep = wiederholt("m", (100, 0), (100, 0), (100, 0))
        rep.results[-1].grader_error = "kaputt"
        self.assertEqual(50.0, rep.total)

    def test_keine_spanne_wo_sie_nichts_sagt(self):
        einmal, offen, ab = bericht(), wiederholt("m", (80,), (0,)), wiederholt("m", (80,), (0,))
        offen.results[0].grader_error = "kaputt"
        ab.metadata["aborted"] = True
        for titel, rep in (("ein Durchgang", einmal), ("nicht bewertet", offen), ("abgebrochen", ab), ("alt", Report.load(ALTER_BERICHT))):
            with self.subTest(titel):
                self.assertIsNone(rep.spread)


class BefehlTest(unittest.TestCase):

    def setUp(self):
        self.u = Umgebung().use(self)
        self.out = self.u.root / "r.json"

    def modell(self, werte):
        """Antwortet je Durchgang anders. Welcher es ist, zaehlt der Server: Der Agent sieht es nicht."""
        gesehen, self.texte = {}, []

        def modell(prompt, body):
            if not body.get("tools"):
                return "ok"
            text = json.dumps(body["messages"])
            self.texte.append(text)
            t = re.search(r"AUFGABE ([\w-]+)", text)[1]
            n = min(sum(len(m.get("tool_calls") or []) for m in body["messages"]), 2)
            if not n:
                gesehen[t] = gesehen.get(t, 0) + 1
            wert = werte[t][gesehen[t] - 1]
            if isinstance(wert, int) and wert > 400:
                return wert
            return ("CALL", *[("load_tools", {"tools": ["shell"]}), ("shell", {"command": f"echo {wert} > antwort.txt"}),
                              ("final_answer", {"answer": "fertig", "success": True})][n])
        self.u.llm.models["gut"] = modell
        return gesehen

    def lauf(self, befehl, *args):
        # nacheinander: so gehoert der n-te Aufruf zum n-ten Durchgang
        r = self.u.cli(befehl, *args, "--task-dir", self.u.tasks, "--sandbox", "local", "--no-parallel")
        self.log = r.stdout + r.stderr
        return r.returncode

    def test_run_zeigt_mittel_und_spanne_und_holt_einzelne_durchgaenge_nach(self):
        for t in ("a", "b"):
            self.u.task(t, prompt=f"AUFGABE {t}: schreibe antwort.txt")
        werte = {"a": [56, 57, 56], "b": [56, 401, 56]}
        gesehen = self.modell(werte)
        self.assertEqual(0, self.lauf("run", "--model", "openai/gut", "--repeat", "3", "-o", self.out), self.log)
        rep = json.loads(self.out.read_text())
        self.assertEqual([("a", 1), ("b", 1), ("a", 2), ("b", 2), ("a", 3), ("b", 3)], [(r["task_id"], r["round"]) for r in rep["results"]])
        self.assertEqual((3, 53.3, [0, 80.0]), (rep["metadata"]["repeat"], rep["total"], rep["range"]))
        for wort in ("[6/6]", "a (2/3)", "3 Durchgänge: im Mittel 53, von 0 bis 80", "im Mittel 53, von 0 bis 80, 2 von 3 bestanden",
                     "Fehlende Aufgaben: 1"):
            self.assertIn(wort, self.log)
        self.assertFalse([t for t in self.texte if "2/3" in t or "~2" in t], "der Agent sieht, dass er wiederholt wird")

        werte["b"].append(56)
        r = self.u.cli("retry")
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)
        self.assertEqual({"a": 3, "b": 4}, gesehen, "nur der eine Durchgang laeuft neu")
        rep = json.loads(self.out.read_text())
        self.assertEqual((66.7, [40.0, 80.0]), (rep["total"], rep["range"]))

    def test_multirun(self):
        self.u.task("a", prompt="AUFGABE a: schreibe antwort.txt")
        self.modell({"a": [56, 57]})
        self.assertEqual(0, self.lauf("multirun", "m=openai/gut", "--repeat", "2", "--output-dir", self.u.root / "out",
                                      "-d", self.u.root / "d.html"), self.log)
        self.assertEqual([0, 80.0], json.loads((self.u.root / "out" / "m.json").read_text())["range"])

    def test_falsche_anzahl_kostet_nichts(self):
        self.u.task()
        for n in ("0", "21"):
            with self.subTest(n):
                self.assertEqual(1, self.lauf("run", "--model", "openai/gut", "--repeat", n))
                self.assertIn("1 bis 20 Mal", self.log)
        self.assertEqual([], self.u.llm.requests)

    def test_ein_lauf_von_frueher_ohne_die_angabe(self):
        """run.json vor dieser Fassung kennt `repeat` nicht."""
        from toolboxv2.mods.isaa.base.bench.runs import RunManager
        self.u.task()
        m = RunManager(self.u.root / "runs")
        lauf = m.create({"m": "openai/gut"}, ["stream"], self.u.tasks, kind="local")
        pfad = m.run_dir(lauf) / "run.json"
        d = json.loads(pfad.read_text())
        del d["repeat"]
        pfad.write_text(json.dumps(d))
        self.assertEqual((1, 1), (m.status(lauf)["repeat"], m.status(lauf)["missing"]))


if __name__ == "__main__":
    unittest.main()
