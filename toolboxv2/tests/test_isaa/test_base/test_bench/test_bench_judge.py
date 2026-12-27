"""Judge: funktioniert zuerst, Rueckfallkette ueber das Speed-Modell, sonst ehrlich offen (Specs S11-S17)."""
import json
import os
import sys
import time
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import Umgebung, judge_kann  # noqa: E402

from toolboxv2.mods.isaa.base.bench import Task, TaskContext, calibrate, load_tasks_from_dir  # noqa: E402
from toolboxv2.mods.isaa.base.bench.core import Check, JudgeProfile  # noqa: E402
from toolboxv2.mods.isaa.base.bench.judge import Judge, use_judge  # noqa: E402
from toolboxv2.mods.isaa.base.bench.runner import run_tasks  # noqa: E402
from toolboxv2.mods.isaa.base.bench.validators import create_validator  # noqa: E402


def ctx(response="Paris"):
    return TaskContext(task=Task("t", "tutorial", ["text"], "Hauptstadt?", []), prompt="Hauptstadt?",
                       response=response)


async def frage(typ="judge", **kw):
    return await create_validator({"type": typ, "question": "Richtig?", **kw}).validate(ctx())


class JudgeAntwortformenTest(unittest.IsolatedAsyncioTestCase):
    """Handpruefung OODA 1 (B6): Judge antwortet mit ```json oder nur `true` -> Check fiel aus."""

    def setUp(self):
        self.u = Umgebung().use(self)

    async def test_lesbare_formen_werden_verstanden(self):
        for text, soll in (('{"answer": true}', True), ('```json\n{"answer": false}\n```', False), ("true", True),
                           ("No.", False), ("nein", False), ('<think>true?</think>\n{"answer": false}', False),
                           ('Here you go:\n{"answer": true}', True)):
            with self.subTest(text=text):
                self.u.llm.models["speed"] = lambda p, b, t=text: t
                r = await frage()
                self.assertFalse(r.skipped, r.detail)
                self.assertIs(soll, r.passed)
                self.assertEqual("judge:openai/speed", r.judged_by)

    async def test_unklare_antwort_wird_nie_geraten(self):
        for text in ("", "It is not true that this is false.", '{"answer": "vielleicht"}', '{"foo": true}'):
            with self.subTest(text=text):
                for m in ("speed", "fast", "complex"):
                    self.u.llm.models[m] = lambda p, b, t=text: t
                r = await frage()
                self.assertTrue(r.skipped, r.detail)
                self.assertFalse(r.passed)

    async def test_judge_compare_schickt_die_loesung_mit(self):
        self.u.llm.models["speed"] = judge_kann
        r = await frage("judge_compare", ground_truth="LOESUNG-42")
        self.assertTrue(r.passed)
        self.assertIn("LOESUNG-42", self.u.llm.asked("speed")[0]["messages"][-1]["content"])


class JudgeKetteTest(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.u = Umgebung().use(self)

    async def test_speed_modell_zuerst_und_allein_wenn_es_kann(self):
        self.u.llm.models.update(speed=judge_kann, fast=judge_kann)
        await frage()
        self.assertEqual(["speed"], [r["model"] for r in self.u.llm.requests])

    async def test_ohne_schema_wenn_der_anbieter_keins_kann(self):
        self.u.llm.models["speed"] = lambda p, b: 400 if "response_format" in b else "true"
        r = await frage()
        self.assertTrue(r.passed, r.detail)

    async def test_rueckfall_auf_das_naechste_modell_und_es_wird_genannt(self):
        self.u.llm.models.update(speed=lambda p, b: 401, fast=judge_kann)
        r = await frage()
        self.assertTrue(r.passed, r.detail)
        self.assertEqual("judge:openai/fast", r.judged_by)

    async def test_alle_tot_check_ist_offen_mit_grund(self):
        for m in ("speed", "fast", "complex"):
            self.u.llm.models[m] = lambda p, b: 401
        r = await frage()
        self.assertTrue(r.skipped)
        for m in ("openai/speed", "openai/fast", "openai/complex", "401"):
            self.assertIn(m, r.detail)

    async def test_disqualifiziertes_modell_wird_uebersprungen(self):
        self.u.llm.models.update(speed=judge_kann, fast=judge_kann)
        with use_judge(Judge(profile=JudgeProfile(model="openai/speed", disqualified=True))):
            r = await frage()
        self.assertEqual("judge:openai/fast", r.judged_by)
        self.assertEqual([], self.u.llm.asked("speed"))

    async def test_vorpruefung_erkennt_toten_und_ja_sagenden_judge(self):
        for fn, ok in ((judge_kann, True), (lambda p, b: '{"answer": true}', False), (lambda p, b: 401, False)):
            for m in ("speed", "fast", "complex"):
                self.u.llm.models[m] = fn
            info = await Judge().preflight()
            self.assertIs(ok, info["ok"], info)


LIMIT = (429, "Rate limit reached. Please retry in 3600s")


class JudgeRateLimitTest(unittest.IsolatedAsyncioTestCase):
    """Nutzer: 'der Judge faellt wegen Rate-Limit immer wieder aus.' (Specs S28-S30)"""

    def setUp(self):
        self.u = Umgebung().use(self)

    async def test_rate_limit_springt_sofort_weiter_und_merkt_es_sich(self):
        self.u.llm.models.update(speed=lambda p, b: LIMIT, fast=lambda p, b: LIMIT, complex=judge_kann)
        t0 = time.time()
        judge = Judge()
        self.assertTrue((await judge.preflight())["ok"])
        with use_judge(judge):
            for _ in range(4):
                r = await frage()
                self.assertTrue(r.passed, r.detail)
                self.assertEqual("judge:openai/complex", r.judged_by)
        self.assertEqual((1, 1), (len(self.u.llm.asked("speed")), len(self.u.llm.asked("fast"))))
        self.assertLess(time.time() - t0, 10)

    async def test_limit_mitten_im_lauf(self):
        n = []
        self.u.llm.models.update(speed=lambda p, b: n.append(1) or (LIMIT if len(n) > 3 else judge_kann(p, b)),
                                 fast=judge_kann)
        judge = Judge()
        await judge.preflight()
        with use_judge(judge):
            self.assertEqual(["judge:openai/speed", "judge:openai/fast"], [(await frage()).judged_by for _ in "ab"])

    async def test_ersatz_der_nicht_urteilen_kann_urteilt_nicht(self):
        """Der Ersatz wird vor seinem ersten Urteil genauso geprueft wie der erste Judge."""
        self.u.llm.models.update(speed=lambda p, b: LIMIT, fast=lambda p, b: '{"answer": true}', complex=judge_kann)
        judge = Judge()
        await judge.preflight()
        with use_judge(judge):
            self.assertEqual("judge:openai/complex", (await frage()).judged_by)

    async def test_alle_im_limit_offen_ohne_zu_warten_und_spaeter_wieder_da(self):
        for m in ("speed", "fast", "complex"):
            self.u.llm.models[m] = lambda p, b: LIMIT
        t0 = time.time()
        judge = Judge()
        self.assertFalse((await judge.preflight())["ok"])
        with use_judge(judge):
            for _ in range(5):
                r = await frage()
                self.assertTrue(r.skipped)
                self.assertIn("429", r.detail)
        self.assertLess(time.time() - t0, 10)
        self.u.llm.models["speed"] = judge_kann
        self.assertTrue((await Judge().preflight())["ok"])

    async def test_kurzes_limit_wird_abgewartet(self):
        n = []
        for m in ("speed", "fast", "complex"):
            self.u.llm.models[m] = lambda p, b: n.append(1) or (
                (429, "Please retry in 1s") if len(n) <= 3 else judge_kann(p, b))
        self.assertFalse((await frage()).skipped)

    async def test_haengendes_modell_blockiert_die_kette_nicht(self):
        self.u.llm.models.update(speed=lambda p, b: time.sleep(5) or "true", fast=judge_kann)
        with use_judge(Judge(timeout=1)):
            self.assertEqual("judge:openai/fast", (await frage()).judged_by)

    def test_kette_nimmt_die_fallbacks_des_systems_mit(self):
        with patch.dict(os.environ, BLITZMODEL="openai/gpt-4o", FASTMODEL="", COMPLEXMODEL="unbekannt/x"):
            self.assertEqual(["openai/gpt-4o", "openai/gpt-4o-mini", "openai/gpt-4-turbo"], Judge().models)
        with patch.dict(os.environ, BENCH_JUDGE_MODEL="openai/Eins, openai/zwei"):
            self.assertEqual(["openai/Eins", "openai/zwei", "openai/speed"], Judge().models[:3])
        icli = self.u.root / "appdata" / "ToolBoxV2" / "icli" / "rate_limiter_config.json"
        icli.parent.mkdir(parents=True)
        for inhalt, soll in (("", []), (json.dumps({"fallback_chains": {"openai/speed": ["openai/Mein"]}}), ["openai/Mein"])):
            icli.write_text(inhalt)
            self.assertEqual(["openai/speed", "openai/fast", "openai/complex", *soll], Judge().models)


class OffenerJudgeImBerichtTest(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.u = Umgebung().use(self)

    async def test_offen_zaehlt_nicht_und_score_ist_vorlaeufig(self):
        t = Task("t", "tutorial", ["text"], "p", [Check("contains", {"value": "Paris"}),
                                                  Check("contains", {"value": "Rom"}),
                                                  Check("judge", {"question": "ok?"})], tags=["x"])
        rep = await run_tasks([t], lambda p: "Paris", on_progress=lambda *a: None)
        d = rep.to_dict()
        self.assertEqual(50.0, d["total"])
        self.assertTrue(d["provisional"])
        self.assertEqual(1, d["open_checks"])

    async def test_technischer_fehler_gibt_null_punkte_und_fragt_keinen_judge(self):
        """Handpruefung OODA 1 (B2): totes Modell bekam 33 %, weil `not_contains` erfuellt war."""
        def tot(p):
            raise ConnectionError("weg")
        self.u.llm.models["speed"] = judge_kann
        t = Task("t", "tutorial", ["text"], "p", [Check("not_contains", {"value": "Banane"}),
                                                  Check("judge", {"question": "ok?"})], tags=["x"])
        rep = await run_tasks([t], tot, on_progress=lambda *a: None)
        self.assertEqual(0.0, rep.total_score)
        self.assertIn("ConnectionError", rep.results[0].error)
        self.assertEqual(0, rep.to_dict()["open_checks"])
        self.assertEqual([], self.u.llm.requests)


class KalibrierungTest(unittest.IsolatedAsyncioTestCase):

    def setUp(self):
        self.u = Umgebung().use(self)
        import toolboxv2.mods.isaa.base.bench as b
        self.tasks = load_tasks_from_dir(Path(b.__file__).parent / "tasks" / "calibration")

    async def test_guter_judge_wird_ueber_alle_stufen_geprueft(self):
        """Handpruefung OODA 1 (B8): Profil enthielt nur `tutorial`."""
        def genau(p, b):
            paare = {"7 * 8": "56", "Elena and I am": '"Elena"', "MISSISSIPPI": "34650"}
            antwort = p.split("## Model response:")[1].split("## Question:")[0]
            return json.dumps({"answer": any(k in p.split("## Model response:")[0] and v in antwort
                                             for k, v in paare.items())})
        self.u.llm.models["speed"] = genau
        prof = await calibrate(self.tasks)
        self.assertEqual({"tutorial", "extended", "phd"}, set(prof.accuracy))
        self.assertFalse(prof.disqualified)
        self.assertEqual("openai/speed", prof.model)

    async def test_ja_sager_wird_disqualifiziert(self):
        self.u.llm.models["speed"] = lambda p, b: '{"answer": true}'
        prof = await calibrate(self.tasks)
        self.assertTrue(prof.disqualified)

    async def test_nicht_erreichbar_ist_nicht_disqualifiziert(self):
        self.u.llm.models["speed"] = lambda p, b: 401
        prof = await calibrate(self.tasks)
        self.assertFalse(prof.disqualified)
        self.assertTrue(prof.unreachable)
        self.assertEqual({}, prof.accuracy)


if __name__ == "__main__":
    unittest.main()
