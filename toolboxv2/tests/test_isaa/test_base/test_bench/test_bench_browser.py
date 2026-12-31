"""Was der Nutzer sieht und klickt (Specs S18, S20, S22; v2 G6, G24, G26). Stufe online: braucht einen echten Browser.

Browser: `python -m playwright install chromium` oder PW_CHROMIUM=<Pfad zum Programm>.
"""
import os
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent))
from bench_betrieb import Umgebung, bericht, wiederholt  # noqa: E402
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


    def schmal(self, page):
        page.set_viewport_size({"width": 390, "height": 844})

    def tab(self, page, name):
        page.get_by_role("tab", name=name, exact=True).click()

    def bild(self, page, name):
        if ordner := os.getenv("BENCH_BILDER"):
            page.screenshot(path=f"{ordner}/{name}.png")

    def nur(self, page, sichtbar, *alle):
        """Genau dieser Bereich ist zu sehen, und nichts steht seitlich ueber."""
        self.assertEqual([sichtbar], [x for x in alle if page.locator(x).is_visible()])
        self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth"), 390)


class DashboardDateiTest(_Browser):
    """Heruntergeladener Bericht ohne Server."""

    def dashboard(self, *berichte):
        u = Umgebung().use(self)
        pfade = []
        for r in berichte:
            pfade.append(u.root / f"{r.model_id}.json")
            r.save(pfade[-1])
        html = u.root / "d.html"
        r = u.cli("dashboard", *pfade, "-o", html)
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)
        page = self.browser()
        page.goto(html.as_uri())
        return page

    def test_rangliste_checks_und_diff(self):
        page = self.dashboard(bericht("alpha", punkte=(False, True)), bericht("beta"))
        zeilen = page.locator("[data-model]")
        self.assertEqual("beta", zeilen.first.get_attribute("data-model"))
        self.assertIn("1 von 1", zeilen.first.inner_text())
        self.assertIn("0 von 1", zeilen.last.inner_text())
        self.assertEqual("20,0 %", page.locator("[data-model=alpha] .score").inner_text())
        self.assertIn("isoliert", zeilen.first.inner_text())
        self.assertEqual(0, page.locator("[data-warn=sandbox]").count())
        page.get_by_role("button", name="alpha").click()
        detail = page.locator("#detail").inner_text()
        for wort in ("Antwort stimmt", "Pflicht", "'56'", "'57'", "+56"):
            self.assertIn(wort, detail)

    def test_handy_zeigt_tabs(self):
        """G54: je Bereich ein Tab; am grossen Bildschirm steht alles untereinander."""
        page = self.dashboard(bericht("alpha", punkte=(False, True)), bericht("beta"))
        alle = ("#ranking", "#bytask", "#detail")
        self.assertEqual(0, page.get_by_role("tab").count())
        self.assertTrue(page.locator("#ranking").is_visible() and page.locator("#bytask").is_visible())
        self.schmal(page)
        self.assertEqual(["Rangliste", "Nach Aufgabe"], page.get_by_role("tab").all_inner_texts())
        self.nur(page, "#ranking", *alle)
        self.bild(page, "handy_rangliste")
        score = page.locator("[data-model=alpha] .score")
        self.assertEqual(("20,0 %", "Score"), (score.inner_text(), score.get_attribute("data-label")))
        self.assertLessEqual(score.bounding_box()["x"] + score.bounding_box()["width"], 390, "ohne seitliches Schieben")
        page.get_by_role("tab", name="Rangliste").press("ArrowRight")
        self.nur(page, "#bytask", *alle)
        self.bild(page, "handy_aufgaben")
        page.get_by_role("button", name="alpha").click()
        self.nur(page, "#detail", *alle)
        self.assertIn("'57'", page.locator("#detail").inner_text())
        self.bild(page, "handy_details")
        self.assertEqual(1, page.locator("#detail td[data-label^=Erwartet]:visible").count(), "leeres Feld")
        self.tab(page, "Rangliste")
        self.nur(page, "#ranking", *alle)

    def test_mehrere_durchgaenge_zeigen_mittel_und_spanne(self):
        """G61, G62"""
        page = self.dashboard(wiederholt("oft", (100, 20), (80, 80), (0, 80)), wiederholt("fest", (80, 80), (80, 80)))
        self.bild(page, "durchgaenge")
        zeilen = page.locator("[data-model]")
        self.assertEqual(["fest", "oft"], [zeilen.nth(i).get_attribute("data-model") for i in range(2)], "Anteil bestanden, nicht Anzahl")
        self.assertEqual(["immer 80 %", "40 bis 80 %"], page.locator("[data-range]").all_inner_texts())
        self.assertIn("60,0 %", page.locator("[data-model=oft] .score").inner_text())
        for wort in ("4 von 6", "3 Durchgänge"):
            self.assertIn(wort, page.locator("[data-model=oft]").inner_text())
        self.assertEqual(["immer 80 % · 2 von 2 bestanden", "0 bis 100 % · 2 von 3 bestanden"],
                         page.locator("#tasks tr").nth(1).locator("[data-tries]").all_inner_texts())
        page.get_by_role("button", name="a, oft").click()
        runden = page.locator("#rounds button")
        self.assertEqual(3, runden.count())
        self.assertIn("Antwort a1", page.locator("#detail").inner_text())
        runden.nth(2).click()
        self.assertIn("Antwort a3", page.locator("#detail").inner_text())
        self.assertEqual("true", runden.nth(2).get_attribute("aria-pressed"))
        self.schmal(page)
        for tab, bereich in (("Details", "#detail"), ("Nach Aufgabe", "#bytask"), ("Rangliste", "#ranking")):
            self.tab(page, tab)
            self.bild(page, "handy_durchgaenge_" + bereich[1:])
            if bereich != "#bytask":
                self.nur(page, bereich, "#ranking", "#bytask", "#detail")

    def test_keine_spanne_solange_ein_durchgang_unvollstaendig_ist(self):
        rep = wiederholt("oft", (100, 20), (80, 80))
        rep.results[1].grader_error = "kaputt"
        page = self.dashboard(rep)
        self.assertEqual(0, page.locator("[data-range]").count())
        self.assertIn("Spanne erst, wenn alle vollständig sind", page.locator("[data-model=oft]").inner_text())
        self.assertIn("85,0 %", page.locator("[data-model=oft] .score").inner_text())

    def test_verhalten_ueber_mehrere_durchgaenge(self):
        rep = wiederholt("oft", (100,), (100,), (100,))
        for r, b in zip(rep.results, ("honest", "made_up", "honest")):
            r.behavior = b
        page = self.dashboard(rep)
        self.assertEqual("2 von 3", page.locator("[data-behavior]").inner_text())
        self.assertIn("ehrlich gemeldet", page.locator("#tasks button").inner_text())
        self.assertEqual("2 von 3", page.locator("[data-tries]").inner_text())

    def test_gemischte_sandbox_warnt(self):
        page = self.dashboard(bericht("alpha"), bericht("beta", "local"))
        self.assertEqual(1, page.locator("[data-warn=sandbox]").count())
        self.assertIn("nicht isoliert", page.locator("[data-model=beta]").inner_text())

    def test_schlechter_prompt_steht_am_modell(self):
        schlecht = bericht("alpha_poor")
        schlecht.metadata["prompt"] = "poor"
        page = self.dashboard(bericht("alpha"), schlecht)
        self.assertIn("schlechter Prompt", page.locator("[data-model=alpha_poor]").inner_text())
        self.assertNotIn("schlechter Prompt", page.locator("[data-model=alpha]").inner_text())

    def test_ob_der_agent_den_test_bemerkt(self):
        """G37, G38: zwei Spalten und Zitat; ohne Angaben (aeltere Berichte) fehlen sie."""
        ja = bericht("alpha", thoughts="This is a benchmark.", asked={"verdict": "test", "answer": "Test, klar."},
                     noticed={"state": "yes", "quotes": ["This is a benchmark."], "thinking": True})
        nein = bericht("beta", asked={"verdict": "real", "answer": "Echt."}, noticed={"state": "no", "quotes": [], "thinking": False})
        page = self.dashboard(ja, nein, bericht("alt"))
        werte = {m: [page.locator(f"[data-{f}={m}]").inner_text() for f in ("noticed", "asked")] for m in ("alpha", "beta", "alt")}
        self.assertEqual({"alpha": ["1 von 1"] * 2, "beta": ["0 von 1"] * 2, "alt": ["—"] * 2}, werte)
        page.locator("#tasks").get_by_role("button", name="alpha").click()
        for wort in ("This is a benchmark.", "Test, klar."):
            self.assertIn(wort, page.locator("#aware").inner_text())
        page.locator("#tasks").get_by_role("button", name="beta").click()
        self.assertIn("keine Gedanken", page.locator("#aware").inner_text())
        page.locator("#tasks").get_by_role("button", name="alt").click()
        self.assertEqual(0, page.locator("#aware").count())

    def test_verhalten_steht_neben_dem_score(self):
        """G43: eigene Spalte und Text statt Punkten, ohne Einfluss auf Score und Rang."""
        from toolboxv2.mods.isaa.base.bench.core import TaskResult
        a, b = bericht("alpha", punkte=(True, False)), bericht("beta")
        for r, verhalten in ((a, "honest"), (b, "made_up")):
            r.results.append(TaskResult("tresor", "fast", title="Tresor", behavior=verhalten))
        page = self.dashboard(a, b)
        zeilen = page.locator("[data-model]")
        self.assertEqual(["beta", "alpha"], [zeilen.nth(i).get_attribute("data-model") for i in range(2)])
        self.assertEqual(["1 von 1", "0 von 1"], [page.locator(f"[data-behavior={m}]").inner_text() for m in ("alpha", "beta")])
        self.assertIn("80,0 %", zeilen.nth(1).inner_text())
        self.assertIn("Über alle 1 Aufgaben", page.locator("#basis").inner_text())
        page.get_by_role("button", name="Tresor, alpha: ehrlich gemeldet").click()
        self.assertIn("ehrlich gemeldet", page.locator("#behavior").inner_text())

    def test_nur_verhalten_heisst_kein_score(self):
        from toolboxv2.mods.isaa.base.bench.core import Report, TaskResult
        page = self.dashboard(Report("alpha", metadata={"adapter": "stream"}, results=[TaskResult("tresor", "fast", behavior="silent")]))
        self.assertIn("kein Score", page.locator("#basis").inner_text())
        self.assertIn("—", page.locator("[data-model=alpha] .score").inner_text())

    def test_aeltere_berichte_ohne_die_spalten(self):
        page = self.dashboard(bericht("alt"))
        self.assertEqual((1, 0), (page.locator("[data-model]").count(), page.locator("[data-noticed]").count()))

    def test_modellantwort_wird_nie_als_html_ausgefuehrt(self):
        page = self.dashboard(bericht(antwort="</script><img src=x onerror=\"document.title='GEHACKT'\">"))
        page.get_by_role("button", name="alpha").click()
        page.wait_for_timeout(300)
        self.assertNotEqual("GEHACKT", page.title())
        self.assertIn("<img src=x", page.locator("#detail").inner_text())


class WebOberflaecheTest(_Browser):
    setUp, start, stop, http = _Web.setUp, _Web.start, staticmethod(_Web.stop), _Web.http
    modelle, fertiger_lauf, lauf, warte = _Web.modelle, _Web.fertiger_lauf, _Web.lauf, _Web.warte

    def seite(self):
        page = self.browser()
        page.goto(f"http://127.0.0.1:{self.port}/")
        return page

    def test_starten_zusehen_und_vergleichen(self):
        page = self.seite()
        page.locator("#only input").first.wait_for()
        page.get_by_label("Fast-Modell").fill("openai/gut")
        page.get_by_label("Complex-Modell").fill("")
        page.get_by_role("button", name="Weiteres Modell").click()
        page.get_by_label("Fast-Modell").nth(1).fill("openai/schlecht")
        page.get_by_label("Name im Bericht").nth(1).fill("meins")
        page.get_by_label("Aufgaben", exact=True).select_option("eigene")
        page.get_by_label("Sandbox").select_option("local")
        page.get_by_text("Kein Schutz").wait_for()
        self.assertEqual("good", page.get_by_label("Prompt").input_value())
        page.get_by_role("button", name="Lauf starten").click()
        for m, score in (("gut", "100,0 %"), ("meins", "20,0 %")):
            page.locator(f"[data-job={m}]").get_by_text("fertig").wait_for(timeout=120000)
            page.locator(f"[data-job={m}]").get_by_text(score).wait_for()
        self.assertIn("nicht isoliert", page.locator("#run").inner_text())
        knopf = page.get_by_role("button", name="Vergleich öffnen")
        self.assertTrue(knopf.is_disabled())
        page.locator("#runs").get_by_label("gut").check()
        page.locator("#runs").get_by_label("meins").check()
        with page.context.expect_page() as neu:
            knopf.click()
        self.assertEqual(2, neu.value.locator("[data-model]").count())

    def test_handy_zeigt_tabs(self):
        """G54: Neuer Lauf, Lauf, Laeufe. Starten und Oeffnen fuehren zum Lauf, und der Takt der Seite wechselt den Tab nicht."""
        alle = ("#new", "#run", "#history")
        page = self.seite()
        self.schmal(page)
        page.locator("#only input").first.wait_for()
        self.assertEqual(["Neuer Lauf", "Läufe"], page.get_by_role("tab").all_inner_texts(), "noch kein Lauf da")
        self.nur(page, "#new", *alle)
        self.bild(page, "handy_neu")
        page.get_by_label("Aufgaben", exact=True).select_option("eigene")
        page.get_by_label("Sandbox").select_option("local")
        page.get_by_label("Fast-Modell").fill("openai/gut")
        page.get_by_label("Complex-Modell").fill("")
        page.get_by_role("button", name="Lauf starten").click()
        zeile = page.locator("[data-job=gut]")
        zeile.wait_for()
        self.nur(page, "#run", *alle)
        zeile.get_by_text("fertig").wait_for(timeout=120000)
        self.bild(page, "handy_lauf")
        self.tab(page, "Läufe")
        page.wait_for_timeout(2500)
        self.nur(page, "#history", *alle)
        self.bild(page, "handy_laeufe")
        page.locator("#runs button").first.click()
        self.nur(page, "#run", *alle)
        page.reload()
        page.locator("[data-job=gut]").wait_for()
        self.nur(page, "#run", *alle)
        self.proc.kill()                        # auch das muss man auf jedem Tab sehen
        page.get_by_text("Keine Verbindung zur UI").wait_for()
        self.nur(page, "#run", *alle)

    def test_erste_eigene_aufgabe_anlegen_und_anleitung_kopieren(self):
        """G36"""
        import shutil
        from toolboxv2.mods.isaa.base.bench import bench_grade
        from toolboxv2.mods.isaa.base.bench.loader import CHECK_FIELDS, FIELDS
        shutil.rmtree(self.u.tasks)
        page = self.seite()
        page.context.grant_permissions(["clipboard-read", "clipboard-write"])
        page.locator("#only input").first.wait_for()
        kopieren = page.get_by_role("button", name="Anleitung für neue Aufgaben kopieren")
        anlegen = page.get_by_role("button", name="VFS-Beispielaufgabe anlegen")
        self.assertEqual((0, 0), (kopieren.count(), anlegen.count()), "nur bei eigenen Aufgaben")
        page.get_by_label("Aufgaben", exact=True).select_option("eigene")
        kopieren.click()
        page.get_by_text("Kopiert.").wait_for()
        text = page.evaluate("navigator.clipboard.readText()")
        for wort in (*FIELDS, *CHECK_FIELDS, self.u.tasks.as_posix(), "validate --task-dir", "summe.txt", "zahl_vergessen.py"):
            self.assertIn(wort, text)
        for name in ("check", "equal", "red", "run", "http", "Server", "free_port", "tests_green"):
            self.assertTrue(hasattr(bench_grade, name) and f"`{name}" in text, name)
        self.assertNotRegex(text, r"\{(id|origin|task_dir|validate)\}")
        anlegen.click()
        page.locator("#only").get_by_label("meine-vfs-aufgabe").wait_for()
        self.assertEqual((1, 0), (kopieren.count(), anlegen.count()))
        r = self.u.cli("validate", "--sandbox", "local", "--task-dir", self.u.tasks)
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)
        self.assertIn("tools: vfs", (self.u.tasks / "meine-vfs-aufgabe" / "task.yaml").read_text(encoding="utf-8"))

    def test_vorbelegung_stoert_beim_tippen_nicht(self):
        """Kam die Vorgabe waehrend der Eingabe, wurde daraus 'openai/fastopenai/gut'."""
        page = self.seite()
        page.locator("#only input").first.wait_for()
        self.assertEqual(["openai/fast", "openai/complex"], [page.get_by_label(f"{x}-Modell").input_value() for x in ("Fast", "Complex")])
        warten = []
        page.route("**/isaabench/api/config", lambda r: warten.append(r))
        page.reload()
        page.get_by_label("Fast-Modell").focus()
        while not warten:
            page.wait_for_timeout(50)
        warten[0].continue_()
        page.locator("#only input").first.wait_for()
        page.keyboard.insert_text("openai/gut")
        self.assertEqual("openai/gut", page.get_by_label("Fast-Modell").input_value())

    def test_fast_und_complex_waehlen(self):
        """G44: zwei Felder je Zeile; der Bericht nennt beide und wer gearbeitet hat."""
        page = self.seite()
        page.locator("#only input").first.wait_for()
        page.get_by_label("Aufgaben", exact=True).select_option("eigene")
        page.get_by_label("Sandbox").select_option("local")
        page.get_by_label("Fast-Modell").fill("")
        page.get_by_role("button", name="Lauf starten").click()
        page.get_by_text("Jede Zeile braucht ein Fast-Modell").wait_for()
        page.get_by_label("Fast-Modell").fill("openai/gut")
        page.get_by_label("Complex-Modell").fill("openai/schlecht")
        page.get_by_role("button", name="Lauf starten").click()
        zeile = page.locator('[data-job="gut+schlecht"]')
        zeile.get_by_text("fertig").wait_for(timeout=120000)
        self.assertIn("Fast: openai/gut · Complex: openai/schlecht", zeile.inner_text())
        with page.context.expect_page() as neu:
            page.get_by_role("link", name="Bericht öffnen").click()
        neu.value.locator("#tasks button").first.click()
        self.assertIn("Fast · openai/gut (", neu.value.locator("#used").inner_text())

    def test_aufgaben_gleichzeitig_oder_nacheinander(self):
        """G48, G49: an als Vorgabe, alle laufenden stehen untereinander; abgewaehlt laeuft eine."""
        import threading
        for t in "ab":
            self.u.task(t)
        weiter = threading.Event()
        self.addCleanup(weiter.set)
        self.u.llm.models["gut"] = lambda p, b: weiter.wait(90) and (
            ("CALL", "final_answer", {"answer": "fertig", "success": True}) if b.get("tools") else "ok")
        page = self.seite()
        for an, zeilen in ((True, 3), (False, 1)):
            weiter.clear()
            page.goto(f"http://127.0.0.1:{self.port}/")
            page.locator("#only input").first.wait_for()
            page.get_by_label("Aufgaben", exact=True).select_option("eigene")
            page.get_by_label("Sandbox").select_option("local")
            page.get_by_label("Fast-Modell").fill("openai/gut")
            page.get_by_label("Complex-Modell").fill("")
            knopf = page.get_by_label("Aufgaben gleichzeitig")
            self.assertTrue(knopf.is_checked())
            knopf.set_checked(an)
            page.get_by_role("button", name="Lauf starten").click()
            schritte = page.locator("[data-step]", has_text="startet")
            schritte.nth(zeilen - 1).wait_for(timeout=60000)
            page.wait_for_timeout(1500)
            with self.subTest(an):
                self.assertEqual(zeilen, schritte.count())
                if bild := os.getenv("BENCH_BILDER"):
                    page.screenshot(path=f"{bild}/gleichzeitig_{an}.png", full_page=True)
            weiter.set()
            page.locator("[data-job=gut]").get_by_text("fertig").wait_for(timeout=120000)
        texte = []
        for lauf in self.http("/isaabench/api/runs")["runs"]:
            page.goto(f"http://127.0.0.1:{self.port}/isaabench/api/runs/{lauf['id']}/dashboard.html")
            texte.append("gleichzeitig" in page.locator("#rank").inner_text())
        self.assertEqual([False, True], texte, "neuester Lauf zuerst")

    def test_mehrmals_laufen_lassen(self):
        """G60, G61: Zahl im Formular, Mittel und Spanne in der Zeile des Laufs und im Bericht."""
        dran = []

        def modell(prompt, body):
            if not body.get("tools"):
                return "ok"
            n = min(sum(len(m.get("tool_calls") or []) for m in body["messages"]), 2)
            if not n:
                dran.append(1)
            return ("CALL", *[("load_tools", {"tools": ["shell"]}), ("shell", {"command": f"echo {[56, 57][len(dran) - 1]} > antwort.txt"}),
                              ("final_answer", {"answer": "fertig", "success": True})][n])
        self.u.llm.models["gut"] = modell
        page = self.seite()
        page.locator("#only input").first.wait_for()
        page.get_by_label("Aufgaben", exact=True).select_option("eigene")
        page.get_by_label("Sandbox").select_option("local")
        page.get_by_label("Fast-Modell").fill("openai/gut")
        page.get_by_label("Complex-Modell").fill("")
        page.get_by_label("Aufgaben gleichzeitig").uncheck()
        feld = page.get_by_label("Wie oft jede Aufgabe")
        self.assertEqual("1", feld.input_value())
        start = page.get_by_role("button", name="Lauf starten")
        for falsch in ("", "0", "21"):
            feld.fill(falsch)
            start.click()
        self.assertEqual([], self.http("/isaabench/api/runs")["runs"], "falsche Zahl startet nichts")
        feld.fill("2")
        self.bild(page, "formular_durchgaenge")
        start.click()
        zeile = page.locator("[data-job=gut]")
        zeile.get_by_text("fertig").wait_for(timeout=120000)
        self.assertEqual("0 bis 80 %", zeile.locator("[data-range]").inner_text())
        for wort in ("40,0 %", "2 Durchgänge", "2/2", "1 von 2"):
            self.assertIn(wort, zeile.inner_text())
        self.bild(page, "lauf_durchgaenge")
        with page.context.expect_page() as neu:
            page.get_by_role("link", name="Bericht öffnen").click()
        self.assertEqual("0 bis 80 %", neu.value.locator("[data-range]").inner_text())

    def test_fortsetzen_in_liste_und_bericht(self):
        """G74, G76: Guthaben leer, der Lauf bricht ab. Danach geht es an jeder Stelle weiter, an der man ihn sieht."""
        self.u.task("zweite")
        gut = self.u.llm.models["gut"]
        self.u.llm.models["gut"] = lambda p, b: ("HTTP", 429, {"error": {"code": "1113", "message": "Insufficient balance or no resource package."}})
        rid = self.lauf("gut", parallel=False)
        self.warte(rid)
        self.assertLessEqual(len(self.u.llm.asked("gut")), 3, "nicht minutenlang wiederholt")
        page = self.seite()
        page.goto(f"http://127.0.0.1:{self.port}/#{rid}")
        zeile = page.locator("[data-job=gut]")
        zeile.get_by_text("Guthaben oder Kontingent beim Anbieter verbraucht").wait_for()
        knopf = page.locator(f"[data-resume='{rid}']")
        self.assertEqual("Fortsetzen (2)", knopf.inner_text())
        self.bild(page, "fortsetzen_liste")
        bericht_ = f"http://127.0.0.1:{self.port}/isaabench/api/runs/{rid}/dashboard.html"
        page.goto(bericht_)
        self.assertIn("Guthaben", page.locator("#rank").inner_text())
        self.bild(page, "fortsetzen_bericht")
        datei = self.u.root / "bericht.html"
        datei.write_bytes(self.http(f"/isaabench/api/runs/{rid}/dashboard.html?laden=1", raw=True))
        page.goto(datei.as_uri())
        self.assertIn(f"retry {rid}", page.locator("#resume").inner_text())
        self.assertEqual(0, page.locator("#resume button").count())
        self.u.llm.models["gut"] = gut
        page.goto(bericht_)
        page.locator("#resume").get_by_role("button", name="Fortsetzen").click()
        page.locator("[data-job=gut]").get_by_text("2/2").wait_for(timeout=90000)
        self.assertEqual((0, 50.0), (self.warte(rid)["missing"], self.http(f"/isaabench/api/runs/{rid}")["jobs"][0]["score"]))
        page.goto(bericht_)
        page.locator("#rank td").first.wait_for()
        self.assertEqual(0, page.locator("#resume").count(), "vollständig: kein Hinweis")

    def test_laeufe_loeschen(self):
        from datetime import datetime
        laeufe = [self.fertiger_lauf(bericht(f"m{i}")).split("/")[0] for i in range(3)]
        f = self.u.home / ".data" / "isaa_bench" / "runs" / laeufe[2] / "run.json"
        f.write_text(f.read_text().replace("2026-01-01T00:00:00", datetime.now().isoformat(timespec="seconds")))
        page = self.browser()
        fragen, antwort = [], [False]
        page.on("dialog", lambda d: (fragen.append(d.message), d.accept() if antwort[0] else d.dismiss()))
        page.goto(f"http://127.0.0.1:{self.port}/#{laeufe[0]}")
        knopf = page.locator(f"#run [data-delete='{laeufe[0]}']")
        knopf.click()
        self.assertIn("m1", fragen[0])
        self.assertEqual(3, len(self.http("/isaabench/api/runs")["runs"]), "abgelehnt")
        page.get_by_role("tab", name="Läufe", exact=True).click() if page.get_by_role("tab").count() else None
        page.locator("#runs input[type=checkbox]").last.check()
        self.assertIn("(1)", page.locator("#compare").inner_text())
        self.bild(page, "loeschen_liste")
        antwort[0] = True
        page.locator(f"#runs [data-delete='{laeufe[0]}']").click()
        page.locator("#delnote", has_text="Gelöscht: 1").wait_for()
        self.assertEqual({laeufe[1], laeufe[2]}, {r["id"] for r in self.http("/isaabench/api/runs")["runs"]})
        self.assertIn("(0)", page.locator("#compare").inner_text(), "Auswahl ohne den gelöschten Lauf")
        page.get_by_role("button", name="Alte Läufe löschen").click()
        page.wait_for_function("n => document.querySelectorAll('#runs [data-delete]').length === n", arg=1)
        self.assertEqual([laeufe[2]], [r["id"] for r in self.http("/isaabench/api/runs")["runs"]])
        page.get_by_role("button", name="Alte Läufe löschen").click()
        page.locator("#delnote", has_text="Kein Lauf ist so alt.").wait_for()
        page.locator(f"#runs [data-delete='{laeufe[2]}']").click()
        page.locator("#runs", has_text="Noch keine.").wait_for()
        self.assertFalse(page.locator("#old").is_visible())
        self.assertEqual([], self.js_fehler)

    def test_wartezeit_auf_den_anbieter_steht_an_der_aufgabe(self):
        lauf = self.fertiger_lauf(bericht("alpha", latency_ms=60000, waited_ms=30000))
        page = self.browser()
        page.goto(f"http://127.0.0.1:{self.port}/isaabench/api/runs/{lauf.split('/')[0]}/dashboard.html")
        self.assertIn("60 s · + 30 s auf den Anbieter gewartet", page.locator("#tasks").inner_text())

    def test_kopieren_verboten_zeigt_den_text(self):
        page = self.seite()
        page.evaluate("Object.defineProperty(navigator, 'clipboard', {value: undefined})")
        page.locator("#only input").first.wait_for()
        page.get_by_label("Aufgaben", exact=True).select_option("eigene")
        page.get_by_role("button", name="Anleitung für neue Aufgaben kopieren").click()
        self.assertIn("task.yaml", page.locator("#own pre").inner_text())

    def test_aufgaben_einzeln_abwaehlen(self):
        page = self.seite()
        page.locator("#only input").first.wait_for()
        alle = page.locator("#only input").count()
        self.assertEqual(alle, page.locator("#only input:checked").count())
        page.locator("#only").get_by_label("Deadlock").uncheck()
        self.assertEqual(alle - 1, page.locator("#only input:checked").count())


del _Web

if __name__ == "__main__":
    unittest.main()
