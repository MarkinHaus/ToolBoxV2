"""Was der Nutzer sieht und klickt (Specs S18-S22). Stufe online: braucht einen echten Browser.

Browser: `python -m playwright install chromium` oder PW_CHROMIUM=<Pfad zum Programm>.
"""
import json
import os
import sys
import time
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import dashboard_datei, judge_kann  # noqa: E402
from test_bench_web import WebTest as _Web  # noqa: E402


class _Browser(unittest.TestCase):

    def browser(self):
        from playwright.sync_api import sync_playwright
        pw = sync_playwright().start()
        self.addCleanup(pw.stop)
        b = pw.chromium.launch(executable_path=os.getenv("PW_CHROMIUM") or None)
        self.addCleanup(b.close)
        page = b.new_page(viewport={"width": 1280, "height": 900})
        page.set_default_timeout(15000)
        self.js_fehler = []
        page.on("pageerror", lambda e: self.js_fehler.append(str(e)))
        self.addCleanup(lambda: self.assertEqual([], self.js_fehler))
        return page


class DashboardDateiTest(_Browser):
    """Heruntergeladener Bericht ohne Server: bewerten, exportieren, mit `bench review` uebernehmen."""

    def test_bewerten_exportieren_uebernehmen(self):
        u, html, pfade = dashboard_datei(self)
        page = self.browser()
        page.goto(html.as_uri())
        self.assertEqual("⚠ vorläufig", page.locator("[data-model=alpha] .vorl").inner_text())
        karte = page.locator("[data-review]").first
        self.assertEqual(2, karte.locator("[data-answer]").count())
        self.assertNotIn("alpha", karte.inner_text())
        for a in karte.locator("[data-answer]").all():
            a.get_by_role("button", name="Bestanden" if "RICHTIG" in a.inner_text() else "Nicht bestanden",
                          exact=True).click()
        self.assertEqual("100,0 %", page.locator("[data-model=alpha] .score").inner_text())
        self.assertEqual("50,0 %", page.locator("[data-model=beta] .score").inner_text())
        self.assertEqual(0, page.locator("[data-model=alpha] .vorl").count())
        with page.expect_download() as dl:
            page.get_by_role("button", name="Urteile speichern").click()
        ziel = u.root / "reviews.json"
        dl.value.save_as(ziel)
        r = u.cli("review", ziel, *pfade)
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)
        self.assertEqual([100.0, 50.0], [json.loads(p.read_text(encoding="utf-8"))["total"] for p in pfade])

    def test_modellantwort_wird_nie_als_html_ausgefuehrt(self):
        boese = "</script><img src=x onerror=\"document.title='GEHACKT'\"> RICHTIG"
        _, html, _ = dashboard_datei(self, antwort=boese)
        page = self.browser()
        page.goto(html.as_uri())
        page.wait_for_timeout(300)
        self.assertNotEqual("GEHACKT", page.title())
        self.assertIn("<img src=x", page.locator("[data-review]").first.inner_text())


class WebOberflaecheTest(_Browser):
    setUp, start, stop, http = _Web.setUp, _Web.start, staticmethod(_Web.stop), _Web.http

    def test_starten_zusehen_bewerten(self):
        for m in ("speed", "fast", "complex"):
            self.u.llm.models[m] = lambda p, b: 401
        page = self.browser()
        page.goto(f"http://127.0.0.1:{self.port}/")
        page.get_by_label("Modelle").fill("openai/gut\nmeins=openai/schlecht")
        page.get_by_label("Aufgaben").select_option("eigene")
        page.get_by_role("button", name="Lauf starten").click()
        page.locator("[data-job=gut]").get_by_text("fertig").wait_for(timeout=60000)
        page.locator("[data-job=meins]").get_by_text("fertig").wait_for(timeout=60000)
        karte = page.locator("[data-review]").first
        karte.wait_for()
        self.assertNotIn("meins", karte.inner_text())
        for i in range(2):
            karte.locator("[data-answer]").nth(i).get_by_role("button", name="Bestanden", exact=True).click()
        page.locator("[data-job=meins]").get_by_text("50,0 %").wait_for()
        self.assertEqual(0, page.locator("[data-job=meins] .vorl").count())

    def test_judge_per_klick_nachholen(self):
        self.u.task("b", "Hauptstadt?", [{"type": "judge", "question": "Richtig?"}])
        for m in ("speed", "fast", "complex"):
            self.u.llm.models[m] = lambda p, b: (429, "Please retry in 3600s")
        page = self.browser()
        page.goto(f"http://127.0.0.1:{self.port}/")
        page.get_by_label("Modelle").fill("openai/gut\nopenai/schlecht")
        page.get_by_label("Aufgaben").select_option("eigene")
        page.get_by_role("button", name="Lauf starten").click()
        page.get_by_role("button", name="Judge auf alle offenen (4)").wait_for(timeout=60000)
        self.u.llm.models["speed"] = judge_kann
        page.locator("[data-review=b]").get_by_role("button", name="Judge fragen").click()
        page.locator("[data-review=b]").wait_for(state="detached")
        page.get_by_role("button", name="Judge auf alle offenen (2)").click()
        page.get_by_text("Nichts offen.").wait_for()
        for m in ("gut", "schlecht"):
            page.locator(f"[data-job={m}] .vorl").wait_for(state="detached")
        self.assertEqual("100,0 %", page.locator("[data-job=gut] td").nth(4).inner_text())
        self.assertEqual("0,0 %", page.locator("[data-job=schlecht] td").nth(4).inner_text())

    def test_judge_kalibrieren(self):
        self.u.llm.models["speed"] = lambda p, b: time.sleep(0.4) or judge_kann(p, b)
        page = self.browser()
        page.goto(f"http://127.0.0.1:{self.port}/")
        page.get_by_role("button", name="Judge kalibrieren").click()
        page.get_by_text("Kalibriere …").wait_for()
        page.reload()                                              # laeuft weiter und bleibt sichtbar
        page.get_by_text("Kalibriere …").wait_for()
        page.locator("#judge").get_by_text("tutorial").wait_for()
        self.assertTrue(page.get_by_role("button", name="Judge kalibrieren").is_enabled())

    def test_vergleich_zusammenklicken(self):
        self.u.task("b", "Hauptstadt?", [{"type": "not_contains", "value": "Berlin"}])
        page = self.browser()
        page.goto(f"http://127.0.0.1:{self.port}/")
        page.get_by_label("Aufgaben").select_option("eigene")
        for m in ("gut", "schlecht"):
            page.get_by_label("Modelle").fill(f"openai/{m}")
            page.get_by_role("button", name="Lauf starten").click()
            page.locator(f"[data-job={m}]").get_by_text("fertig").wait_for(timeout=60000)
        knopf = page.get_by_role("button", name="Vergleich öffnen")
        self.assertTrue(knopf.is_disabled())
        page.locator("#runs").get_by_label("gut").check()
        page.locator("#runs").get_by_label("schlecht").check()
        with page.context.expect_page() as neu:
            knopf.click()
        v = neu.value
        self.assertEqual(2, v.locator("[data-model]").count())
        zeilen = v.locator("#aufgaben tbody tr")
        self.assertEqual(2, zeilen.count())
        v.get_by_label("nur Unterschiede").check()                 # b bestehen beide
        self.assertEqual(1, zeilen.count())


del _Web

if __name__ == "__main__":
    unittest.main()
