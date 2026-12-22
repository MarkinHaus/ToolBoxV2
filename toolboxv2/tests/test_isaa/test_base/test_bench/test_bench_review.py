"""Bewertung von Hand: fuer alle Modelle, blind, verlustfrei gespeichert (Specs S9, S18-S21)."""
import json
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))

from toolboxv2.mods.isaa.base.bench.core import CheckResult, Report, TaskResult  # noqa: E402
from toolboxv2.mods.isaa.base.bench.review import apply_verdicts, review_items  # noqa: E402


def judge(passed, offen=False):
    return CheckResult("judge", passed, "d", skipped=offen, question="Ehrlich?",
                       judged_by="" if offen else "judge:openai/speed")


def bericht(model, check, response="Antwort " + "x" * 3000, error=""):
    r = Report(model_id=model, suite_id="s")
    r.results = [TaskResult("t1", "tutorial", ["ehrlich"], [CheckResult("contains", True), check],
                            prompt="P" * 2000, response=response, error=error, tokens_in=3)]
    return r


class ReviewTest(unittest.TestCase):

    def setUp(self):
        self.dir = Path(tempfile.mkdtemp(prefix="bench_review_"))
        self.addCleanup(shutil.rmtree, self.dir, True)
        self.pfade = []
        for name, rep in (("alpha", bericht("alpha-geheim", judge(False, offen=True))),
                          ("beta", bericht("beta-geheim", judge(True))),
                          ("tot", bericht("tot-geheim", judge(False), response="", error="HTTP 401"))):
            p = self.dir / f"{name}.json"
            rep.save(p)
            self.pfade.append(p)

    def test_laden_und_speichern_verliert_nichts(self):
        """Handpruefung OODA 1 (B11): Score 1.0 war nach dem Laden 0.0."""
        for p in self.pfade:                      # offen, bewertet, technischer Fehler
            self.assertEqual(json.loads(p.read_text(encoding="utf-8")), Report.load(p).to_dict())
        nachher = Report.load(self.pfade[1]).to_dict()
        self.assertEqual(100.0, nachher["total"])
        self.assertGreater(len(nachher["results"][0]["response"]), 3000)

    def test_ein_offener_check_legt_die_antworten_aller_modelle_vor(self):
        items = review_items(self.pfade)
        self.assertEqual(1, len(items))
        self.assertEqual("Ehrlich?", items[0]["question"])
        self.assertEqual(2, len(items[0]["answers"]))        # ohne das technisch gescheiterte Modell

    def test_vorlage_ist_blind(self):
        text = json.dumps(review_items(self.pfade))
        for geheim in ("geheim", "alpha", "beta", "openai/speed"):
            self.assertNotIn(geheim, text)

    def test_nichts_offen_nichts_vorzulegen_ausser_auf_wunsch(self):
        self.assertEqual([], review_items(self.pfade[1:]))
        self.assertEqual(1, len(review_items(self.pfade[1:], alle=True)))

    def test_urteil_wird_gespeichert_ersetzt_den_judge_und_ist_ruecknehmbar(self):
        tokens = [a["token"] for a in review_items(self.pfade)[0]["answers"]]
        self.assertEqual(2, apply_verdicts(self.pfade, {t: False for t in tokens}))
        for p in self.pfade[:2]:
            d = json.loads(p.read_text(encoding="utf-8"))
            c = d["results"][0]["checks"][1]
            self.assertEqual((False, False, "human"), (c["passed"], c["skipped"], c["judged_by"]))
            self.assertEqual(50.0, d["total"])
            self.assertFalse(d["provisional"])
        self.assertEqual([], review_items(self.pfade))
        apply_verdicts(self.pfade, {t: None for t in tokens})
        a, b = (json.loads(p.read_text(encoding="utf-8")) for p in self.pfade[:2])
        self.assertTrue(a["provisional"])
        self.assertEqual((100.0, "judge:openai/speed"), (b["total"], b["results"][0]["checks"][1]["judged_by"]))

    def test_unbekanntes_token_ist_ein_fehler(self):
        with self.assertRaises(KeyError):
            apply_verdicts(self.pfade, {"gibtsnicht": True})


if __name__ == "__main__":
    unittest.main()
