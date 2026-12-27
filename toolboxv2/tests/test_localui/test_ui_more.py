"""localUI im Browser, Ergaenzung zu den eingefrorenen Tests in tb_core/localUI/tests. Stufe online."""
import os
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import SUM_FLOW, UICase, v, wait_for

NESTED = [{"id": "w", "type": "if", "left": v(1), "op": "eq", "right": v(1), "then": [], "else": []},
          {"id": "eins", "type": "value", "value": "eins"}]
# Versuche, aus dem abgeschotteten Rahmen an localUI heranzukommen.
ESCAPE = '''"""Ausbruch"""
NAME = "ausbruch"
async def run(app, args=None, **k):
    return ("<p id=da>da</p><form id=f action='/api/local/state' method=post><input name=view value=pro></form>"
            "<script>try{f.submit()}catch(e){}"
            "parent.postMessage({hx:1,path:'/api/local/flow/delete',values:{name:'summe'}},'*');"
            "parent.postMessage({hx:2,path:'/api/Probe/add',values:{a:1}},'*');"
            "setTimeout(()=>{location='/api/local/catalog'},300)</script>")
'''


class Browser(UICase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from playwright.sync_api import sync_playwright
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=os.getenv("PW_CHROMIUM") or None)
        cls.addClassCleanup(cls.browser.close)

    def page(self, tab="home"):
        self.ui.post("state", settings={"advanced": "on"})
        page = self.browser.new_page(viewport={"width": 1360, "height": 900})
        self.addCleanup(page.close)
        page.set_default_timeout(15000)
        js = []
        page.on("pageerror", lambda e: js.append(str(e)))
        self.addCleanup(lambda: self.assertEqual([], js))
        page.goto(f"http://127.0.0.1:{self.ui.port}/#{tab}")
        page.locator(f"#{tab} button").first.wait_for()
        return page

    def blocks(self, name):
        return self.ui.get("flow?name=" + name)["blocks"]


class MoreTest(Browser):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.ui.post("flow/save", name="summe", title="Summe bilden", blocks=SUM_FLOW)

    def open_flow(self, name):
        page = self.page("flows")
        page.locator("#flows aside.left input[type=search]").fill(name)
        page.locator(f"#flows [data-kind=flow][data-name={name}]").click()
        return page

    def test_frame_cannot_reach_localui(self):
        self.home.flow("ausbruch", ESCAPE)
        self.ui.post("state", collection=[{"kind": "flow", "name": "ausbruch"}])
        page = self.page()
        answers = []
        page.on("response", lambda r: answers.append(r.url) if r.frame.parent_frame else None)
        page.locator("[data-name=ausbruch]").get_by_role("button", name="Starten").click()
        page.locator("[data-run] iframe").wait_for()
        page.wait_for_timeout(1500)
        self.assertEqual([], [u for u in answers if "/api/" in u])
        self.assertEqual("simple", self.ui.get("state")["view"], "das Formular im Rahmen haette sie geaendert")
        self.assertTrue(self.ui.item("flow", "summe"))
        self.assertEqual([], [r for r in self.ui.get("runs")["runs"] if r["name"] == "Probe.add"])

    def test_drag_into_if_and_from_catalog(self):
        self.ui.post("flow/save", name="nest", title="", blocks=NESTED)
        page = self.open_flow("nest")
        a = page.locator("[data-block=eins]").bounding_box()
        nest = page.locator("[data-in=w]").first.get_by_role("button").bounding_box()
        page.mouse.move(a["x"] + 20, a["y"] + 10)
        page.mouse.down()
        page.mouse.move(nest["x"] + 20, nest["y"], steps=8)
        page.mouse.up()
        page.locator("#flows aside.left input[type=search]").fill("Probe.add")
        row = page.locator("[data-name='Probe.add']").bounding_box()
        end = page.get_by_role("button", name="Block hinzufügen").last.bounding_box()
        page.mouse.move(row["x"] + 20, row["y"] + 10)
        page.mouse.down()
        page.mouse.move(end["x"] + 20, end["y"], steps=8)
        page.mouse.up()
        page.locator("aside.right [data-param=a]").fill("4")
        page.get_by_role("button", name="Speichern").click()
        wait_for(lambda: len(self.blocks("nest")) == 2 and self.blocks("nest")[0]["then"], 5, "gespeichert")
        w, add = self.blocks("nest")
        self.assertEqual("eins", w["then"][0]["id"])
        self.assertEqual(("Probe.add", {"a": v(4)}), (add["target"], add["args"]))

    def test_drag_down_one_place(self):
        """Nach unten im selben Stapel: der Block selbst zaehlt bei der Zielstelle nicht mit."""
        self.ui.post("flow/save", name="reihe", title="",
                     blocks=[{"id": i, "type": "value", "value": i} for i in ("a", "b", "c")])
        page = self.open_flow("reihe")
        a, c = (page.locator(f"[data-block={i}]").bounding_box() for i in "ac")
        page.mouse.move(a["x"] + 20, a["y"] + 10)
        page.mouse.down()
        page.mouse.move(c["x"] + 20, c["y"] - 4, steps=8)
        page.mouse.up()
        page.get_by_role("button", name="Speichern").click()
        wait_for(lambda: [b["id"] for b in self.blocks("reihe")] == ["b", "a", "c"], 5, "zwischen b und c")

    def test_text_result_is_text(self):
        self.home.flow("txt", '"""Text"""\nNAME = "txt"\nasync def run(app, args=None, **k):\n'
                              '    return "x <img src=x onerror=document.title=1337> y"\n')
        self.ui.post("state", collection=[{"kind": "flow", "name": "txt"}])
        page = self.page()
        page.locator("[data-name=txt]").get_by_role("button", name="Starten").click()
        page.locator("[data-run]").get_by_text("<img src=x").wait_for()
        self.assertEqual("ToolBox", page.title())

    def test_references_text_and_undo(self):
        """Text-Vorlage bezieht sich auf einen frueheren Block; Rueckgaengig holt die alte Fassung."""
        self.ui.post("flow/save", name="vorlage", title="", blocks=[{"id": "x", "type": "value", "value": "Welt"}])
        page = self.open_flow("vorlage")
        page.get_by_role("button", name="Block hinzufügen").click()
        page.get_by_role("combobox", name="Block suchen").fill("vorlage mit")
        page.keyboard.press("Enter")
        page.locator("[data-param=template]").fill("Hallo {wer}")
        page.get_by_label("Quelle für wer").select_option(label="Wert · Ergebnis")
        page.get_by_role("button", name="Ausführen").click()
        page.locator("[data-run]").get_by_text("Hallo Welt").first.wait_for()
        self.assertEqual({"wer": {"ref": "x"}}, self.blocks("vorlage")[1]["args"])
        page.get_by_role("button", name="Rückgängig").click()
        wait_for(lambda: len(self.blocks("vorlage")) == 1, 5, "vorige Fassung")

    def test_mistake_is_shown_at_the_block(self):
        self.ui.post("flow/save", name="fehlt", title="", blocks=[])
        page = self.open_flow("fehlt")
        page.get_by_role("button", name="Block hinzufügen").click()
        page.get_by_role("combobox", name="Block suchen").fill("Probe.add")
        page.keyboard.press("Enter")
        page.get_by_role("button", name="Speichern").click()
        page.locator("[data-block].wrong").get_by_text("'a' fehlt").wait_for()
        page.locator("aside.right [data-param=a]").fill("keine zahl")
        page.get_by_role("button", name="Speichern").click()
        page.locator("aside.right").get_by_text("Zahl erwartet").wait_for()
        self.assertEqual([], self.blocks("fehlt"))

    def test_inputs_and_schedule(self):
        """Eingabe anlegen; ohne Vorgabe lehnt der Zeitplan ab, mit Vorgabe steht er in der Liste."""
        self.ui.post("flow/save", name="geplant", title="", blocks=[])
        page = self.open_flow("geplant")
        page.locator("#flows aside.left input[type=search]").fill("eingaben des")
        page.get_by_role("button", name="Start", exact=True).click()
        page.get_by_role("button", name="Eingabe hinzufügen").click()
        page.get_by_role("button", name="Speichern").click()
        wait_for(lambda: self.blocks("geplant"), 5, "gespeichert")

        def plan():
            page.get_by_role("tab", name="Auslöser").click()
            page.get_by_role("button", name="Auslöser hinzufügen").click()
            page.get_by_role("button", name="Einschalten").click()
        plan()
        page.get_by_role("alert").get_by_text("eingabe1").wait_for()
        page.get_by_role("button", name="Abbrechen").click()
        page.get_by_role("tab", name="Ablauf").click()
        page.locator("[data-block] .title").first.click()
        page.get_by_label("Vorgabe").fill("da")
        page.keyboard.press("Tab")
        page.get_by_role("button", name="Speichern").click()
        wait_for(lambda: self.blocks("geplant")[0]["inputs"][0].get("default") == "da", 5, "Vorgabe")
        plan()
        page.locator("td").get_by_text("Täglich 08:00").wait_for()
        t = self.ui.get("triggers")["triggers"]
        self.assertEqual([("geplant", "daily", "08:00")], [(x["flow"], x["type"], x["time"]) for x in t])
        page.locator("td").get_by_role("button", name="Löschen").click()
        wait_for(lambda: not self.ui.get("triggers")["triggers"], 5, "geloescht")

    def test_edit_source(self):
        self.home.flow("code", '"""Code"""\nNAME = "code"\nasync def run(app, args=None, **k):\n    return "alt"\n')
        page = self.open_flow("code")
        area = page.get_by_label("Quelltext", exact=True)
        area.fill(area.input_value().replace("alt", "neu").replace("return", "retur n"))
        page.get_by_role("button", name="Quelltext sichern").click()
        page.get_by_role("status").get_by_text("Zeile 4").wait_for()
        area.fill(area.input_value().replace("retur n", "return"))
        page.get_by_role("button", name="Quelltext sichern").click()
        page.get_by_role("status").get_by_text("Gespeichert").wait_for()
        page.get_by_role("button", name="Starten").click()
        page.locator("[data-run]").get_by_text("neu").first.wait_for()

    def test_new_flow_appears_on_the_home_page(self):
        """Name mit Leerzeichen und Umlaut, Schritte als Liste, danach steht er gesammelt auf der Startseite."""
        self.ui.post("state", collection=[])
        page = self.page("flows")
        page.get_by_role("button", name="Neuer Ablauf").click()
        page.get_by_label("Name").fill("Grüße senden")
        page.keyboard.press("Enter")
        page.get_by_role("button", name="Block hinzufügen").click()
        page.get_by_role("combobox", name="Block suchen").fill("fester wert")
        page.keyboard.press("Enter")
        page.locator("aside.right [data-param=value]").fill("Hallo")
        page.get_by_role("button", name="Ausführen").click()
        page.locator("[data-run]").get_by_text("Hallo").first.wait_for()
        page.get_by_role("tab", name="Übersicht").click()
        card = page.locator("#home [data-kind=flow][data-name=Gruesse_senden]")
        self.assertIn("Grüße senden", card.inner_text())
        self.assertEqual([{"kind": "flow", "name": "Gruesse_senden"}], self.ui.get("state")["collection"])

    def test_new_mod_from_template(self):
        page = self.page("flows")
        page.get_by_role("button", name="Neuer Mod").click()
        page.get_by_label("Name").fill("frisch")
        page.keyboard.press("Enter")
        page.get_by_label("Quelltext", exact=True).wait_for()
        self.assertTrue(self.ui.item("mod", "frisch"))

    def test_stop_and_history(self):
        self.home.flow("lang", '"""Lang"""\nimport asyncio\nNAME = "lang"\nasync def run(app, args=None, **k):\n'
                               '    print("erste Zeile")\n    await asyncio.sleep(60)\n')
        page = self.open_flow("lang")
        page.get_by_role("button", name="Starten").click()
        page.locator("[data-run]").get_by_text("erste Zeile").wait_for()
        page.get_by_role("button", name="Stoppen").click()
        page.locator("[data-run]").get_by_text("Gestoppt").wait_for()
        page.get_by_role("tab", name="Verlauf").click()
        page.locator("tr", has_text="gestoppt").wait_for()


if __name__ == "__main__":
    unittest.main()
