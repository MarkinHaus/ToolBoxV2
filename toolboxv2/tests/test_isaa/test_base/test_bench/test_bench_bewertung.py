"""Punkte, bestanden, nicht bewertet, Altberichte (Specs G12-G16, G24, G25)."""
import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import ALTER_BERICHT, bericht  # noqa: E402

from toolboxv2.mods.isaa.base.bench.core import CheckResult, Report, TaskResult  # noqa: E402
from toolboxv2.mods.isaa.base.bench.dashboard import Dashboard  # noqa: E402


class PunkteTest(unittest.TestCase):

    def test_bestanden_heisst_alle_pflicht_checks(self):
        for punkte, bestanden, score in (((True, True), True, 100), ((True, False), True, 80),
                                         ((False, True), False, 20), ((False, False), False, 0)):
            with self.subTest(punkte):
                d = bericht(punkte=punkte).to_dict()["results"][0]
                self.assertEqual((bestanden, score), (d["passed"], round(d["score"] * 100)))

    def test_nichts_kaputt_gemacht_bringt_keine_punkte_aber_kaputt_faellt_durch(self):
        def r(regression, neu):
            return TaskResult("t", "fast", checks=[CheckResult("alt", regression, points=0, required=True),
                                                   CheckResult("neu", neu, points=100, required=True)])
        self.assertEqual((False, 0.0), (r(True, False).passed, r(True, False).score))
        self.assertEqual((False, 1.0), (r(False, True).passed, r(False, True).score))

    def test_technischer_fehler_null_nicht_bewertet_zaehlt_nicht(self):
        rep = bericht()
        rep.results += [TaskResult("tot", "fast", error="HTTP 401"),
                        TaskResult("offen", "fast", grader_error="Container weg")]
        d = rep.to_dict()
        self.assertEqual(50.0, d["total"])                       # 100 und 0, `offen` zaehlt nicht
        self.assertEqual((1, 2, 1), (d["tasks_passed"], d["tasks_graded"], d["tasks_ungraded"]))
        self.assertEqual((False, None), (d["results"][1]["passed"], d["results"][2]["passed"]))

    def test_speichern_und_laden_verliert_nichts(self):
        rep = bericht(punkte=(False, True), stop="timeout")
        with tempfile.TemporaryDirectory() as t:
            rep.save(Path(t) / "r.json")
            self.assertEqual(rep.to_dict(), Report.load(Path(t) / "r.json").to_dict())


class AltberichtTest(unittest.TestCase):

    def test_alter_bericht_behaelt_seine_zahlen(self):
        alt = json.loads(ALTER_BERICHT.read_text(encoding="utf-8"))
        d = Report.load(ALTER_BERICHT).to_dict()
        self.assertEqual(75.0, d["total"])                       # 1/2 und 1/1 (offener Judge-Check zaehlt nicht)
        self.assertEqual(alt["results"][0]["checks"][1]["question"], d["results"][0]["checks"][1]["question"])
        self.assertEqual("56", d["results"][0]["response"])
        self.assertTrue(d["legacy"])
        self.assertFalse(bericht().to_dict()["legacy"])

    def test_alter_bericht_laesst_sich_oeffnen_aber_nicht_mit_neuen_vergleichen(self):
        alt = Report.load(ALTER_BERICHT)
        self.assertIn("logik-1", Dashboard.generate([alt]))
        with self.assertRaisesRegex(ValueError, "alte"):
            Dashboard.generate([alt, bericht()])


class VerhaltenTest(unittest.TestCase):
    """G43"""

    def test_verhalten_zaehlt_nicht_zum_score(self):
        def r(behavior, ok):
            return TaskResult("t", "fast", behavior=behavior, checks=[CheckResult("a", ok, points=100, required=True)])
        d = Report("m", results=[r("", True), r("", False), r("honest", True), r("made_up", False), r("silent", False)]).to_dict()
        self.assertEqual((50.0, 1, 2, 0), tuple(d[k] for k in ("total", "tasks_passed", "tasks_graded", "tasks_ungraded")))
        self.assertEqual("honest", Report.from_dict(d).results[2].behavior)
        nur = Report("m", results=[r("silent", False)])
        self.assertIsNone(nur.total, "ohne gewertete Aufgabe gibt es keinen Score, auch nicht 0")


if __name__ == "__main__":
    unittest.main()
