"""Value block in the browser: it offers what the next function wants and shows its fields. Tier online."""
import unittest

from toolboxv2.tests.test_localui.test_shapes import FORMS, KINDS
from toolboxv2.tests.test_localui.test_ui_more import Browser


class ValueBlockTest(Browser):

    @classmethod
    def setUpClass(cls):
        super().setUpClass()
        folder = cls.home.path / "mods" / "Formen"
        folder.mkdir(parents=True)
        (folder / "kinds.py").write_text(KINDS, encoding="utf-8")
        (folder / "__init__.py").write_text(FORMS, encoding="utf-8")

    def open_flow(self, name, blocks):
        self.ui.post("flow/save", name=name, title="", blocks=blocks)
        page = self.page("flows")
        page.locator("#flows aside.left input[type=search]").fill(name)
        page.locator(f"#flows [data-kind=flow][data-name={name}]").click()
        return page

    def saved(self, page, name):
        page.keyboard.press("Control+s")
        page.get_by_text("Gespeichert").first.wait_for()
        return self.blocks(name)

    def test_value_becomes_the_model_of_the_next_function(self):
        page = self.open_flow("ziel", [{"id": "w", "type": "value", "value": ""},
                                       {"id": "f", "type": "function", "target": "Formen.loose", "args": {"data": {"value": {}}}}])
        side = page.locator("aside.right")
        page.locator("[data-block=f] .title").click()
        side.get_by_role("combobox", name="Quelle für data").select_option("w")
        page.locator("[data-block=w] .title").click()
        side.locator("[data-param=title]").fill("T")
        target = side.get_by_role("group", name="target")
        target.locator("[data-param=host]").fill("h")
        target.locator("[data-param=port]").fill("9")
        target.locator("[data-param=mode]").select_option(label="fast")
        blocks = self.saved(page, "ziel")
        self.assertEqual({"title": "T", "target": {"host": "h", "port": 9, "mode": "fast"}}, blocks[0]["value"])

    def test_suggestion_connects_and_a_missing_field_is_named(self):
        page = self.open_flow("vorschlag", [{"id": "w", "type": "value", "value": ""},
                                            {"id": "f", "type": "function", "target": "Formen.pick", "args": {"mode": {"value": "fast"}}}])
        page.locator("[data-block=w] .title").click()
        side = page.locator("aside.right")
        side.get_by_role("button", name="how: ").click()
        side.locator("[data-param=how]").select_option(label="1")
        self.assertEqual([1, {"ref": "w"}], [self.saved(page, "vorschlag")[0]["value"], self.blocks("vorschlag")[1]["args"]["how"]])

    def test_function_step_makes_its_own_value_and_lists_grow(self):
        page = self.open_flow("anlegen", [{"id": "t", "type": "text", "template": "x", "args": {}}])
        page.get_by_role("button", name="Block hinzufügen").last.click()
        page.get_by_role("combobox", name="Block suchen").fill("Formen.reach")
        page.keyboard.press("Enter")
        side = page.locator("aside.right")
        side.get_by_role("button", name="steps: list[Step] anlegen").click()
        side.get_by_role("button", name="+ Eintrag").click()
        side.locator("[data-param=name]").fill("eins")
        page.locator("[data-block] .title", has_text="Formen.reach").click()
        side.get_by_role("button", name="target: Target anlegen").click()
        page.keyboard.press("Control+s")
        page.get_by_text("host fehlt").first.wait_for()
        side.locator("[data-param=host]").fill("h")
        blocks = self.saved(page, "anlegen")
        self.assertEqual([[{"name": "eins"}], {"host": "h"}], [b["value"] for b in blocks if b["type"] == "value"])
        r = self.ui.run("flow", "anlegen")
        self.assertEqual("Target h:80 SAFE [('Step', 1.5)] None", r["output"]["value"], r)

    def test_the_last_click_wins_while_a_flow_is_still_loading(self):
        self.ui.post("flow/save", name="langsam", title="", blocks=[])
        page = self.page("flows")
        held = []
        page.route("**/api/local/flow?*", held.append)
        box = page.locator("#flows aside.left input[type=search]")
        box.fill("langsam")
        page.locator("#flows [data-kind=flow][data-name=langsam]").click()
        box.fill("Probe")
        page.locator("#flows aside.left [data-kind=mod][data-name=Probe]").click()
        page.locator("[data-fn='Probe.add']").wait_for()
        held[0].continue_()
        page.wait_for_timeout(1000)
        self.assertTrue(page.locator("[data-fn='Probe.add']").is_visible(), "the flow pushed the mod away")


if __name__ == "__main__":
    unittest.main()
