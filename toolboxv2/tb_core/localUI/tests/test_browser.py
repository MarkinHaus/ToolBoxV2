"""Was man sieht und klickt (specs §2, §2a, §6, §8, E10, E12, E22). Stufe online: echter Browser.

Seit der Neuausrichtung (OODA1c_shell.md) sind Übersicht und Werkstatt Reiter einer Hülle; der Chat steht nur noch in isaa.

Browser: `python -m playwright install chromium` oder PW_CHROMIUM=<Pfad>.
Feste Marken im HTML: data-view, data-kind + data-name (Karte, Katalogzeile), data-block, data-param, data-run.
"""
import os
import time
import unittest

from ._helpers import SUM_FLOW, UICase, wait_for

CONTRAST = """() => {
 const x = document.createElement('canvas').getContext('2d', {willReadFrequently: true});
 const px = l => {x.clearRect(0,0,1,1); for (const c of l) {x.fillStyle = c; x.fillRect(0,0,1,1)}
   return [...x.getImageData(0,0,1,1).data]};
 const L = a => {const [r,g,b] = a.map(v => {v /= 255; return v <= .03928 ? v/12.92 : ((v+.055)/1.055)**2.4});
   return .2126*r + .7152*g + .0722*b};
 const bad = [];
 for (const e of document.body.querySelectorAll('*')) {
   if (!e.checkVisibility() || e.disabled || ![...e.childNodes].some(n => n.nodeType == 3 && n.data.trim())) continue;
   const st = []; for (let n = e; n; n = n.parentElement) st.unshift(getComputedStyle(n).backgroundColor);
   const a = L(px(st)), b = L(px([...st, getComputedStyle(e).color]));
   const k = (Math.max(a,b) + .05) / (Math.min(a,b) + .05);
   if (k < 4.5) bad.push(e.textContent.trim().slice(0, 30) + ' ' + k.toFixed(2));
 } return bad }"""
# Alles, was ein Mensch lesen oder ein Screenreader vorlesen kann.
READABLE = """() => [document.title, document.body.innerText,
 ...[...document.querySelectorAll('*')].filter(e => e.checkVisibility()).flatMap(e =>
   ['placeholder','title','aria-label','alt','value'].map(a => e.getAttribute(a) || ''))].join('\\n')"""


class BrowserTest(UICase):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        from playwright.sync_api import sync_playwright
        pw = sync_playwright().start()
        cls.addClassCleanup(pw.stop)
        cls.browser = pw.chromium.launch(executable_path=os.getenv("PW_CHROMIUM") or None)
        cls.addClassCleanup(cls.browser.close)
        cls.ui.post("flow/save", name="summe", title="Summe bilden", blocks=SUM_FLOW)
        cls.ui.post("state", collection=[{"kind": "flow", "name": "summe"}, {"kind": "function", "name": "Probe.page"}])

    def setUp(self):
        self.ui.post("state", view="simple", settings={"isaa": True, "advanced": "on"})

    def page(self, width=1360, height=820, scheme="dark"):
        page = self.browser.new_page(viewport={"width": width, "height": height}, color_scheme=scheme)
        self.addCleanup(page.close)
        page.set_default_timeout(15000)
        self.js, self.outside = [], []
        page.on("pageerror", lambda e: self.js.append(str(e)))
        page.on("request", lambda r: None if r.url.startswith((f"http://127.0.0.1:{self.ui.port}", "data:", "blob:",
                                                               "about:")) else self.outside.append(r.url))
        self.addCleanup(lambda: self.assertEqual(([], []), (self.js, self.outside)))
        page.goto(f"http://127.0.0.1:{self.ui.port}/")
        page.locator("[data-kind=flow][data-name=summe]").first.wait_for()
        return page

    def view(self, page, name):
        page.get_by_role("tab", name=name, exact=True).click()

    def test_simple_run_with_form(self):
        page = self.page()
        card = page.locator("[data-kind=flow][data-name=summe]").first
        self.assertIn("Summe bilden", card.inner_text())
        card.get_by_role("button", name="Starten").click()
        self.assertTrue(page.locator("[data-param=zahl]").is_visible())
        self.assertFalse(page.locator("[data-param=wort]").is_visible(), "Rest steht hinter „Mehr“")
        page.locator("[data-param=zahl]").fill("5")
        page.keyboard.press("Enter")
        page.locator("[data-run]").get_by_text("Summe: 15").wait_for()

    def test_search_and_collect(self):
        page = self.page()
        self.view(page, "Werkstatt")
        page.locator("#flows").get_by_role("searchbox").fill("zahlen zusammen")
        page.locator("#flows [data-kind=function][data-name='Probe.add']").click()
        page.get_by_role("button", name="Sammeln", exact=True).click()
        wait_for(lambda: {"kind": "function", "name": "Probe.add"} in self.ui.get("state")["collection"], 5, "gesammelt")
        self.view(page, "Übersicht")
        page.locator("#home [data-name='Probe.add']").wait_for()

    def test_switching_keeps_input(self):
        page = self.page()
        page.locator("[data-name=summe]").first.get_by_role("button", name="Starten").click()
        page.locator("[data-param=zahl]").fill("77")
        self.view(page, "Werkstatt")
        self.assertEqual("flows", page.locator("[data-view]").first.get_attribute("data-view"))
        self.view(page, "Übersicht")
        self.assertEqual("77", page.locator("[data-param=zahl]").input_value())

    def test_build_flow_without_mouse_drag(self):
        """E10: nur mit Tastatur und „+“ einen Ablauf bauen, speichern, ausfuehren."""
        page = self.page()
        self.view(page, "Werkstatt")
        page.get_by_role("button", name="Neuer Ablauf").click()
        page.get_by_label("Name").fill("getippt")
        page.keyboard.press("Enter")
        page.get_by_role("button", name="Block hinzufügen").last.press("Enter")
        page.get_by_role("combobox", name="Block suchen").fill("Probe.add")
        page.keyboard.press("Enter")
        page.locator("[data-block] [data-param=a], aside [data-param=a]").first.fill("30")
        page.get_by_role("button", name="Speichern").press("Enter")
        wait_for(lambda: self.ui.item("flow", "getippt"), 10, "gespeichert")
        self.assertEqual("Probe.add", self.ui.get("flow?name=getippt")["blocks"][-1]["target"])
        page.get_by_role("button", name="Ausführen").press("Enter")
        page.locator("[data-run]").get_by_text("32").first.wait_for()

    def test_drag_block_to_new_place(self):
        """E8: Block im Raster ziehen; er rastet unter dem Ziel ein, die Reihenfolge aendert sich."""
        two = [{"id": i, "type": "value", "name": i, "value": i} for i in ("eins", "zwei", "drei")]
        self.ui.post("flow/save", name="ziehen", title="", blocks=two)
        page = self.page()
        self.view(page, "Werkstatt")
        page.locator("#flows").get_by_role("searchbox").fill("ziehen")
        page.locator("#flows [data-kind=flow][data-name=ziehen]").click()
        a, b = (page.locator(f"[data-block={i}]").bounding_box() for i in ("eins", "drei"))
        page.mouse.move(a["x"] + 20, a["y"] + 10)
        page.mouse.down()
        page.mouse.move(b["x"] + 25, b["y"] + b["height"] + 6, steps=8)
        page.mouse.up()
        page.get_by_role("button", name="Speichern").click()
        wait_for(lambda: [x["id"] for x in self.ui.get("flow?name=ziehen")["blocks"]] == ["zwei", "drei", "eins"],
                 5, "neue Reihenfolge")

    def test_html_works_but_cannot_escape(self):
        """E12, §6: Knopf im HTML ruft denselben Mod; Skript, fremder Mod und API bleiben gesperrt."""
        page = self.page()
        page.locator("[data-name='Probe.page']").first.get_by_role("button", name="Starten").click()
        frame = page.locator("[data-run] iframe").first
        frame.wait_for()
        self.assertEqual({"allow-scripts", "allow-forms"}, set(frame.get_attribute("sandbox").split()))
        inner = page.frame_locator("[data-run] iframe").first
        inner.locator("#fremd").click()
        inner.get_by_role("button", name="mehr").click()
        inner.locator("#n", has_text="1").wait_for()
        time.sleep(1)
        self.assertNotEqual("AUSGEBROCHEN", page.title())
        self.assertEqual("simple", self.ui.get("state")["view"])
        self.assertFalse((self.home.path / "hit").exists())

    def test_error_text_is_text(self):
        """Namen und Meldungen aus Mods werden nie als HTML eingesetzt."""
        self.home.flow("boese", '"""<img src=x onerror="document.title=1337">"""\nNAME = "boese"\n'
                                'async def run(app, args=None, **k):\n    raise ValueError("<img src=x '
                                'onerror=document.title=1337>")\n')
        wait_for(lambda: self.ui.item("flow", "boese"), 10, "im Katalog")
        page = self.page()
        self.view(page, "Werkstatt")
        page.locator("#flows").get_by_role("searchbox").fill("boese")
        page.locator("#flows [data-name=boese]").click()
        page.locator("#flows").get_by_role("button", name="Starten").click()
        page.locator("[data-run]").get_by_text("onerror").first.wait_for()
        self.assertNotEqual("1337", page.title())

    def test_isaa_off_is_gone_everywhere(self):
        """E22: ausschalten, neu laden, alle Bereiche lesen; nur der Schalter nennt es noch."""
        page = self.page()
        self.view(page, "Einstellungen")
        page.get_by_role("checkbox", name="isaa").uncheck()
        wait_for(lambda: self.ui.get("state")["settings"]["isaa"] is False, 5, "gespeichert")
        with self.subTest("sofort, ohne Neuladen"):
            self.view(page, "Übersicht")
            page.wait_for_timeout(500)
            self.assertNotIn("isaa", page.evaluate(READABLE).lower())
        page = self.page()
        for name, ready in (("Übersicht", "footer .pill"), ("CLI-Studio", ".commands summary"), ("Werkstatt", ".catalog summary")):
            with self.subTest(name):
                self.view(page, name)
                page.locator(ready).first.wait_for()
                page.evaluate("document.querySelectorAll('main:not([hidden]) details').forEach(d => d.open = true)")
                page.wait_for_timeout(300)
                self.assertNotIn("isaa", page.evaluate(READABLE).lower())
        self.view(page, "Einstellungen")
        box = page.get_by_role("checkbox", name="isaa")
        page.locator("#advanced").wait_for()
        self.assertTrue(box.is_visible(), "sonst liesse es sich nie wieder einschalten")
        box.evaluate("e => (e.closest('label') || e).remove()")
        self.assertNotIn("isaa", page.evaluate(READABLE).lower())

    def test_readable_and_no_sideways_scroll(self):
        for scheme, width in (("dark", 1360), ("light", 1360), ("dark", 360), ("light", 360)):
            for view in ("Übersicht", "CLI-Studio", "Werkstatt", "Einstellungen"):
                with self.subTest(scheme=scheme, width=width, view=view):
                    page = self.page(width, 800, scheme)
                    self.view(page, view)
                    page.wait_for_timeout(400)
                    self.assertEqual([], page.evaluate(CONTRAST))
                    self.assertLessEqual(page.evaluate("document.documentElement.scrollWidth - innerWidth"), 0)

    def test_first_page_is_usable_within_a_second(self):
        """§8: Navigation bis zur sichtbaren Karte, Katalog schon einmal gelesen."""
        self.page()
        page = self.browser.new_page()
        self.addCleanup(page.close)
        t = time.monotonic()
        page.goto(f"http://127.0.0.1:{self.ui.port}/")
        page.locator("[data-name=summe]").first.wait_for()
        self.assertLess(time.monotonic() - t, 1)


if __name__ == "__main__":
    unittest.main()
