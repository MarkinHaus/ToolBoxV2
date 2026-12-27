"""Workshop: understand mods, create functions, build, run and inspect flows. Real server, real browser."""
import http.client
import json
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import SUM_FLOW, UICase, ref, v, wait_for
from toolboxv2.tests.test_localui.test_ui_more import Browser

PACK = {"__init__.py": '"""Zwei Dateien.\n\nZweiter Absatz der Beschreibung."""\nfrom toolboxv2 import get_app\nName = "Pack"\nversion = "0.0.1"\n'
                       'export = get_app("Pack.Export").tb\nfrom .more import deep\n',
        "more.py": 'from toolboxv2 import get_app\nName = "Pack"\nversion = "0.0.1"\nexport = get_app("Pack.Export").tb\n\n\n'
                   '@export(mod_name=Name, version=version)\ndef deep(n: int = 2) -> int:\n'
                   '    """Verdoppelt.\n\n    n: die Zahl"""\n    return n * 2\n'}
LOOP = [{"id": "l", "type": "value", "value": [1, 2, 3]},
        {"id": "e", "type": "each", "list": ref("l"), "do": [
            {"id": "x", "type": "function", "target": "Probe.add", "args": {"a": ref("e.item"), "b": v(1)}}]}]


class WorkshopServerTest(UICase):

    @classmethod
    def prepare(cls):
        folder = cls.home.path / "mods" / "Pack"
        folder.mkdir()
        for name, text in PACK.items():
            (folder / name).write_text(text, encoding="utf-8")

    def create(self, **data):
        return self.ui.post("function", **{"mod": "Neu", "name": "f", "desc": "", "params": [], "code": "return 1", **data})

    # ---- understand mods

    def test_details_of_a_mod_with_several_files(self):
        d = self.ui.get("mod?name=Pack")
        self.assertIn("Zweiter Absatz", d["doc"])
        self.assertEqual(["__init__.py", "more.py"], sorted(d["files"]))
        fn = next(f for f in d["functions"] if f["name"] == "Pack.deep")
        self.assertEqual(("more.py", "int", False), (fn["file"], fn["returns"], fn["is_async"]))
        self.assertIn("n: die Zahl", fn["doc"])
        lines = PACK["more.py"].split("\n")
        self.assertEqual("@export(mod_name=Name, version=version)", lines[fn["line"] - 1])
        self.assertEqual("    return n * 2", lines[fn["end"] - 1])

    def test_source_of_every_file_but_nothing_else(self):
        self.assertIn("Verdoppelt", self.ui.get("source?kind=mod&name=Pack&file=more.py")["text"])
        for bad in ("../Probe.py", "/etc/passwd", "gibtsnicht.py"):
            self.refused(404, "GET", "source?kind=mod&name=Pack&file=" + bad)
        self.refused(404, "POST", "source", {"kind": "mod", "name": "Pack", "file": "../Probe.py", "text": "x = 1"})

    def test_catalog_says_what_a_flow_uses(self):
        self.ui.post("flow/save", name="nutzt", title="", blocks=SUM_FLOW)
        item = self.ui.item("flow", "nutzt")
        self.assertEqual((["Probe.add"], 6), (item["uses"], item["steps"]))

    # ---- create functions

    def test_new_function_in_a_new_mod_runs_at_once(self):
        got = self.create(mod="Eigene", name="gruss", desc='Sagt "hallo" \\ """', params=[
            {"name": "wer", "type": "str"}, {"name": "mal", "type": "int", "default": 2}], code='text = f"Hallo {wer} "\nreturn text * mal')
        self.assertEqual("Eigene.gruss", got["name"])
        self.assertEqual("Hallo Welt Hallo Welt ", self.ui.run("function", "Eigene.gruss", wer="Welt")["output"]["value"])
        item = self.ui.item("function", "Eigene.gruss")
        self.assertEqual([("wer", True), ("mal", False)], [(p["name"], p["required"]) for p in item["params"]])
        self.assertIn('Sagt "hallo"', item["desc"])

    def test_function_joins_an_own_mod_and_waits_if_it_awaits(self):
        before = (self.home.path / "mods" / "Other.py").read_text(encoding="utf-8")
        self.create(mod="Other", name="warten", code="import asyncio\nawait asyncio.sleep(0)\nreturn 'da'")
        after = (self.home.path / "mods" / "Other.py").read_text(encoding="utf-8")
        self.assertTrue(after.startswith(before.rstrip()))
        self.assertEqual("da", self.ui.run("function", "Other.warten")["output"]["value"])
        self.assertEqual("getroffen", self.ui.run("function", "Other.hit")["output"]["value"])

    def test_refused_functions_change_nothing(self):
        path = self.home.path / "mods" / "Probe.py"
        before = path.read_text(encoding="utf-8")
        for status, change in ((409, {"name": "add"}), (409, {"name": "export"}), (400, {"name": "a b"}), (400, {"code": "retur n 1"}),
                               (400, {"code": ""}), (400, {"code": "return 1\ndef raus(): pass\n  x"}),
                               (400, {"params": [{"name": "x y", "type": "str"}]}), (400, {"params": [{"name": "a", "type": "eval"}]}),
                               (400, {"params": [{"name": "a", "type": "str"}, {"name": "a", "type": "str"}]}),
                               (400, {"params": [{"name": "app", "type": "str"}]}),
                               (400, {"params": [{"name": "a", "type": "int", "default": "nein"}]})):
            with self.subTest(change):
                self.refused(status, "POST", "function", {"mod": "Probe", "name": "neu", "desc": "", "params": [], "code": "return 1", **change})
        self.refused(403, "POST", "function", {"mod": "CloudM", "name": "neu", "desc": "", "params": [], "code": "return 1"})
        self.assertEqual(before, path.read_text(encoding="utf-8"))
        self.assertIsNone(self.ui.item("function", "Probe.neu"))

    # ---- flows

    def test_description_and_time_limit_belong_to_the_flow(self):
        slow = [{"id": "s", "type": "function", "target": "Probe.slow", "args": {"path": v("x"), "seconds": v(30)}}]
        self.ui.post("flow/save", name="grenze", title="T", desc="Wozu", timeout=1, blocks=slow)
        self.assertEqual(("Wozu", 1), (self.ui.item("flow", "grenze")["desc"], self.ui.item("flow", "grenze")["timeout"]))
        self.assertIn("Zeitgrenze", self.ui.run("flow", "grenze")["error"])
        self.ui.post("flow/save", name="grenze", title="T", blocks=[])
        self.assertEqual("Wozu", self.ui.get("flow?details=1&name=grenze")["desc"], "wer es nicht nennt, löscht es nicht")
        for bad in (0, "5", 86401, True):
            self.refused(400, "POST", "flow/save", {"name": "grenze", "title": "", "timeout": bad, "blocks": []})

    def test_duplicate_a_flow(self):
        self.ui.post("flow/save", name="vorbild", title="Vorbild", desc="D", blocks=SUM_FLOW)
        self.ui.post("flow", name="kopie", title="Kopie", copy="vorbild")
        got = self.ui.get("flow?details=1&name=kopie")
        self.assertEqual((SUM_FLOW, "Kopie", "D"), (got["blocks"], got["title"], got["desc"]))
        self.refused(409, "POST", "flow", {"name": "kopie", "copy": "vorbild"})
        self.refused(400, "POST", "flow", {"name": "kopie2", "copy": "hello_home"})

    def test_versions_are_counted(self):
        self.ui.post("flow/save", name="fassung", title="", blocks=[])
        self.assertEqual(0, self.ui.get("flow?details=1&name=fassung")["versions"])
        self.ui.post("flow/save", name="fassung", title="", blocks=LOOP)
        self.assertEqual(1, self.ui.get("flow?details=1&name=fassung")["versions"])

    # ---- see what each step did

    def test_every_step_reports_but_its_value_is_not_stored(self):
        self.ui.post("flow/save", name="schritte", title="", blocks=LOOP + [
            {"id": "t", "type": "text", "template": "geheimes-zwischenergebnis-{n}", "args": {"n": ref("l")}},
            {"id": "o", "type": "output", "format": "text", "content": v("fertig")}])
        c = http.client.HTTPConnection("127.0.0.1", self.ui.port, timeout=20)
        self.addCleanup(c.close)
        c.request("GET", "/api/local/events", headers={"Host": f"127.0.0.1:{self.ui.port}"})
        stream, seen = c.getresponse(), []
        run = self.ui.post("run", kind="flow", name="schritte", args={})["run_id"]
        while not seen or seen[-1]["type"] != "result":
            line = stream.readline().decode()
            if line.startswith("data:"):
                seen.append(json.loads(line[5:]))
        steps = {e["block"]: e for e in seen if e["type"] == "step"}
        self.assertIn("geheimes-zwischenergebnis-[1, 2, 3]", steps["t"]["preview"])
        r = self.ui.wait(run)
        self.assertEqual({"l": ("ok", 1), "e": ("ok", 1), "x": ("ok", 3), "t": ("ok", 1), "o": ("ok", 1)},
                         {k: (s["status"], s["count"]) for k, s in r["steps"].items()})
        self.assertEqual(("list", 3), (r["steps"]["e"]["kind"], r["steps"]["e"]["size"]))
        self.assertNotIn("geheimes-zwischenergebnis", json.dumps(r))

    def test_a_failing_step_is_marked(self):
        self.ui.post("flow/save", name="bricht", title="", blocks=[
            {"id": "a", "type": "value", "value": 1}, {"id": "k", "type": "function", "target": "Probe.boom", "args": {}},
            {"id": "z", "type": "value", "value": 2}])
        steps = self.ui.run("flow", "bricht")["steps"]
        self.assertEqual({"a": "ok", "k": "error"}, {k: s["status"] for k, s in steps.items()})


class WorkshopPageTest(Browser):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        cls.ui.post("flow/save", name="summe", title="Summe bilden", blocks=SUM_FLOW)

    def flow(self, name, blocks, title=""):
        self.ui.post("flow/save", name=name, title=title, blocks=blocks)
        page = self.page("flows")
        self.open(page, name)
        return page

    def open(self, page, name, kind="flow"):
        page.locator("#flows aside.left input[type=search]").fill(name)
        page.locator(f"#flows aside.left [data-kind={kind}][data-name='{name}']").click()

    def step(self, page, block):
        return page.locator(f"[data-block={block}]")

    def saved(self, page, name, check):
        page.keyboard.press("Control+s")
        wait_for(lambda: check(self.blocks(name)), 5, "gespeichert")

    THREE = [{"id": i, "type": "value", "value": i} for i in ("eins", "zwei", "drei")]

    def test_move_copy_delete_and_undo_with_buttons(self):
        page = self.flow("knopf", self.THREE)
        self.step(page, "eins").get_by_role("button", name="Nach unten").click()
        self.saved(page, "knopf", lambda b: [x["id"] for x in b] == ["zwei", "eins", "drei"])
        self.step(page, "eins").get_by_role("button", name="Duplizieren").click()
        self.saved(page, "knopf", lambda b: [x["value"] for x in b] == ["zwei", "eins", "eins", "drei"])
        self.step(page, "drei").get_by_role("button", name="Entfernen").click()
        self.assertEqual(3, page.locator("[data-block]").count())
        page.get_by_role("button", name="Rückgängig").click()
        self.assertEqual(4, page.locator("[data-block]").count())
        page.get_by_role("button", name="Wiederholen").click()
        self.assertEqual(3, page.locator("[data-block]").count())

    def test_copied_steps_keep_their_inner_references(self):
        page = self.flow("schleife", LOOP)
        self.step(page, "e").locator(".title").first.click()
        page.keyboard.press("Control+c")
        page.keyboard.press("Control+v")
        self.saved(page, "schleife", lambda b: len(b) == 3)
        copy = self.blocks("schleife")[2]
        self.assertNotEqual("e", copy["id"])
        self.assertEqual(ref("l"), copy["list"])
        self.assertEqual(ref(copy["id"] + ".item"), copy["do"][0]["args"]["a"])

    def test_paste_into_another_flow(self):
        self.ui.post("flow/save", name="ziel", title="", blocks=[])
        page = self.flow("quelle", self.THREE)
        self.step(page, "zwei").locator(".title").click()
        page.keyboard.press("Control+c")
        self.open(page, "ziel")
        page.locator(".toolbar h2", has_text="ziel").wait_for()
        page.locator(".stack").focus()
        page.keyboard.press("Control+v")
        self.saved(page, "ziel", lambda b: [x["value"] for x in b] == ["zwei"])

    def test_keys_in_a_field_belong_to_the_field(self):
        page = self.flow("feld", self.THREE)
        self.step(page, "zwei").locator(".title").click()
        box = page.locator("aside.right [data-param=value]")
        box.fill("abc")
        page.keyboard.press("Delete")
        page.keyboard.press("Control+a")
        page.keyboard.press("Control+c")
        self.assertEqual(3, page.locator("[data-block]").count())

    def test_insert_between_and_rename(self):
        page = self.flow("dazwischen", self.THREE)
        page.get_by_role("button", name="Schritt hier einfügen").nth(1).click()
        page.get_by_role("combobox", name="Block suchen").fill("Probe.add")
        page.keyboard.press("Enter")
        page.locator("aside.right [data-param=a]").fill("3")
        page.get_by_label("Bezeichnung").fill("Meine Summe")
        self.saved(page, "dazwischen", lambda b: len(b) == 4)
        b = self.blocks("dazwischen")
        self.assertEqual(("eins", "Probe.add", "Meine Summe"), (b[0]["id"], b[1]["target"], b[1]["title"]))
        self.step(page, "drei").locator(".title").click()
        page.locator("#flows aside.left input[type=search]").fill("")
        page.get_by_role("button", name="Bausteine").click()
        page.locator("aside.left").get_by_role("button", name="Text", exact=True).click()
        page.get_by_role("button", name="Meine Summe · Ergebnis").click()
        self.saved(page, "dazwischen", lambda b: b[-1].get("args", {}) and next(iter(b[-1]["args"].values())) == ref(self.blocks("dazwischen")[1]["id"]))

    def test_run_shows_the_result_of_every_step(self):
        page = self.flow("zeigt", LOOP)
        page.get_by_role("button", name="Ausführen").click()
        self.step(page, "e").locator("> .head .ran", has_text="3 Einträge").wait_for()
        self.assertIn("3×", self.step(page, "x").locator(".ran").inner_text())
        self.step(page, "e").locator(".title").first.click()
        page.locator("aside.right").get_by_text("[2, 3, 4]").wait_for()

    def test_understand_a_mod_and_use_its_function(self):
        page = self.flow("verstehen", [])
        self.open(page, "Probe", "mod")
        page.get_by_role("tab", name="Überblick").wait_for()
        card = page.locator("[data-fn='Probe.add']")
        self.assertIn("Zaehlt zwei Zahlen zusammen", card.inner_text())
        self.assertIn("summe", card.inner_text().lower(), "wer die Funktion nutzt")
        card.get_by_role("button", name="Quelltext").click()
        page.locator(".code .at").wait_for()
        self.assertEqual("source", page.locator(".pane").get_attribute("data-tab"))
        page.get_by_role("tab", name="Überblick").click()
        page.locator("[data-fn='Probe.add']").get_by_role("button", name="Einfügen").click()
        self.assertEqual("add", page.locator("[data-block] .title").inner_text().split(".")[-1])

    def test_create_a_function_and_run_it_in_the_flow(self):
        page = self.flow("mitneuer", [])
        page.get_by_role("button", name="Neue Funktion").click()
        d = page.locator("dialog")
        d.get_by_label("Name", exact=True).fill("quadrat")
        d.get_by_role("button", name="Eingabe hinzufügen").click()
        d.get_by_label("Eingabe 1").fill("zahl")
        d.get_by_label("Art 1").select_option("int")
        d.get_by_label("Code").fill("retur zahl")
        d.get_by_role("button", name="Anlegen").click()
        d.get_by_role("alert").get_by_text("Zeile").wait_for()
        d.get_by_label("Code").fill("return zahl * zahl")
        d.get_by_role("button", name="Anlegen").click()
        d.wait_for(state="detached")
        page.locator("aside.right [data-param=zahl]").fill("7")
        page.get_by_role("button", name="Ausführen").click()
        page.locator("aside.right [data-run]").get_by_text("49").first.wait_for()

    def test_block_flows_are_edited_as_steps_only(self):
        page = self.flow("nurlesen", self.THREE)
        page.get_by_role("tab", name="Quelltext").click()
        area = page.get_by_label("Quelltext", exact=True)
        area.wait_for()
        self.assertFalse(area.is_editable())
        self.assertIn("eins", area.input_value())

    def test_collect_is_offered_only_for_what_can_start_on_the_overview(self):
        page = self.flow("sammelbar", self.THREE)
        side = page.locator("aside.right")
        side.get_by_role("button", name="Sammeln", exact=True).click()
        side.get_by_role("button", name="Aus Sammlung nehmen").wait_for()
        self.open(page, "Probe", "mod")
        page.locator("[data-fn='Probe.add']").wait_for()
        self.assertEqual(0, side.get_by_role("button", name="Sammeln", exact=True).count())
        page.get_by_role("tab", name="Übersicht").click()
        page.locator(".card[data-name=sammelbar]").get_by_role("button", name="Starten").wait_for()

    def test_columns_scroll_on_their_own(self):
        many = [{"id": f"w{n}", "type": "value", "value": n} for n in range(20)]
        page = self.flow("lang", many)
        self.assertEqual(0, page.evaluate("document.documentElement.scrollHeight - innerHeight"), "only the columns scroll")
        self.step(page, "w19").locator(".title").click()
        self.assertTrue(page.get_by_role("button", name="Neuer Ablauf").is_visible())
        self.open(page, "Probe", "mod")
        page.locator("[data-fn='Probe.add']").wait_for()
        self.assertEqual(0, page.evaluate("document.querySelector('.pane').parentElement.scrollTop"), "a new item starts at the top")

    def test_changes_survive_a_look_at_a_mod(self):
        page = self.flow("offen", self.THREE)
        self.step(page, "drei").get_by_role("button", name="Entfernen").click()
        self.open(page, "Probe", "mod")
        page.get_by_role("button", name="Zurück zu").click()
        self.assertEqual(2, page.locator("[data-block]").count())
        self.assertTrue(page.get_by_role("button", name="Speichern").is_enabled())


if __name__ == "__main__":
    unittest.main()
