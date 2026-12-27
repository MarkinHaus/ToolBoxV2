"""The task of the day is chosen by a flow: same choice as before, visible, editable, never without a card."""
import copy
import unittest
from pathlib import Path

from toolboxv2.tb_core.localUI import blocks as B
from toolboxv2.tb_core.localUI import focus
from toolboxv2.tb_core.localUI.tests._helpers import ref, v, wait_for
from toolboxv2.tests.test_localui.test_shell import fill
from toolboxv2.tests.test_localui.test_ui_more import Browser


def task(text, **marks):
    return {"id": text, "text": text, "source": "n.md", **{m: m in marks for m in focus.MARKS}}


class StepsTest(unittest.TestCase):

    def test_only(self):
        a, b, c = task("a", star=1, p1=1), task("b", p1=1), task("ein langer Text", quick=1)
        self.assertEqual([a], focus.only([a, b, c], marks="star, p1"))
        self.assertEqual([c], focus.only([a, b, c], without="p1"))
        self.assertEqual([a, b], focus.only([a, b, c], max_length=3))
        self.assertEqual([c], focus.only([a, b, c], contains="LANG"))
        with self.assertRaises(ValueError):
            focus.only([a], marks="wichtig")

    def test_join_keeps_the_first_place(self):
        a, b, c = task("a"), task("b"), task("c")
        self.assertEqual([b, a, c], focus.join([b], [a, b], None, [c, a]))

    def test_the_flow_is_valid_and_names_every_step(self):
        self.assertEqual([], B.validate(focus.FLOW))
        self.assertTrue(all(b.get("title") for b in B.walk(focus.FLOW) if b["type"] != "start"))


class FlowTest(Browser):

    @classmethod
    def prepare(cls):
        cls.vault = cls.home.root / "vault"
        fill(cls.vault)

    def setUp(self):
        self.ui.post("vault", folder=str(self.vault))
        self.file = Path(self.home.path) / "flows" / f"{focus.NAME}.py"
        self.addCleanup(self.file.unlink, missing_ok=True)

    def cards(self, mode="star"):
        got, skip = [], []
        while True:
            r = self.ui.get(f"compass?mode={mode}&skip={','.join(skip)}")
            if not r["card"] or r["round_over"]:
                return got
            got.append(r["card"]["text"])
            skip.append(r["card"]["id"])

    def own(self, change):
        """Open the choice as a flow and save it with a change."""
        self.assertEqual({"name": focus.NAME}, self.ui.post("compass/flow"))
        blocks = copy.deepcopy(self.ui.get("flow?name=" + focus.NAME)["blocks"])
        self.ui.post("flow/save", name=focus.NAME, title=focus.TITLE, blocks=change(blocks) or blocks)

    def test_choice_stays_the_same_until_it_is_changed(self):
        before = {m: self.cards(m) for m in ("star", "quick", "system")}
        self.assertEqual(["Erstes P1", "Zweites"], before["star"])
        self.assertFalse(self.ui.get("compass?mode=star")["chooser"]["own"])
        self.assertFalse(self.file.exists(), "nothing is written before somebody asks for it")
        self.own(lambda b: None)
        self.assertEqual(before, {m: self.cards(m) for m in before})
        self.assertEqual({"own": True, "error": None}, self.ui.get("compass?mode=star")["chooser"])

    def test_opening_again_keeps_the_changes(self):
        self.own(lambda b: [{"id": "x", "type": "value", "value": "Nur das"}])
        self.ui.post("compass/flow")
        self.assertEqual(["Nur das"], self.cards())

    def test_a_changed_order_decides_the_card(self):
        def change(blocks):
            joined = blocks[2]["then"][-1]["args"]
            joined["first"], joined["third"] = joined["third"], joined["first"]
            blocks[2]["then"][2]["args"]["without"] = v("p1")
        self.own(change)
        self.assertEqual(["Zweites", "Erstes P1"], self.cards())

    def test_own_function_from_a_mod_and_done_without_a_note(self):
        """Not one of the steps: runs in the child process, leaves no trace in the history."""
        self.own(lambda b: [{"id": "n", "type": "function", "target": "Probe.add", "args": {"a": v(1), "b": v(2)}},
                            {"id": "t", "type": "text", "template": "Mach {n} Sachen", "args": {"n": ref("n")}}])
        runs = len(self.ui.get("runs")["runs"])
        card = self.ui.get("compass?mode=star")["card"]
        self.assertEqual("Mach 3 Sachen", card["text"])
        self.assertEqual(runs, len(self.ui.get("runs")["runs"]))
        done = self.ui.post("compass/do", action="done", id=card["id"])
        self.assertFalse(done["ticked"])

    def test_a_broken_flow_falls_back_and_says_why(self):
        for blocks in ([{"id": "x", "type": "value", "value": [{"kein": "text"}]}],
                       [{"id": "x", "type": "function", "target": "Probe.boom", "args": {}}],
                       [{"id": "a", "type": "function", "target": "DayFocus.open_tasks", "args": {}},
                        {"id": "x", "type": "function", "target": "DayFocus.only", "args": {"tasks": ref("a"), "marks": v("quatsch")}}]):
            with self.subTest(blocks[-1]):
                self.own(lambda b, blocks=blocks: blocks)
                r = self.ui.get("compass?mode=star")
                self.assertEqual("Erstes P1", r["card"]["text"])
                self.assertTrue(r["chooser"]["error"])

    def test_a_flow_cannot_name_a_file(self):
        outside = self.home.root / "fremd.md"
        outside.write_text("- [ ] Geheim\n", encoding="utf-8")
        self.own(lambda b: [{"id": "x", "type": "value", "value": [
            {"id": "eigene", "text": "Geheim", "file": str(outside), "line": 1}]}])
        card = self.ui.get("compass?mode=star")["card"]
        self.assertFalse(self.ui.post("compass/do", action="done", id=card["id"])["ticked"])
        self.assertEqual("- [ ] Geheim\n", outside.read_text(encoding="utf-8"))

    def test_open_change_and_run_in_the_browser(self):
        page = self.page()
        page.locator("[data-card] .focus", has_text="Erstes P1").wait_for()
        self.assertNotIn("null", page.locator("#home").inner_text())
        page.get_by_role("button", name="Auswahl als Ablauf öffnen").click()
        page.locator(".toolbar h2", has_text=focus.TITLE).wait_for()
        narrow = page.locator("#flows .block .title").evaluate_all("ts => ts.filter(t => t.clientWidth < 120).map(t => t.textContent)")
        self.assertEqual([], narrow, "titles of nested steps stay readable")
        page.get_by_role("button", name="Ausführen").click()
        page.locator("[data-block=liste_star] .ran.ok", has_text="2 Einträge").wait_for()
        page.locator("[data-block=ziel_p1] > .head .title").click()
        page.locator("aside.right [data-param=marks]").fill("star")
        page.locator("aside.right [data-param=without]").fill("p1")
        page.get_by_role("button", name="Speichern").click()
        wait_for(lambda: self.cards() == ["Zweites", "Erstes P1"], 10, "own order")
        page.get_by_role("tab", name="Übersicht").click()
        page.locator("[data-card] .focus", has_text="Zweites").wait_for()
        page.get_by_text("Gewählt von deinem Ablauf").wait_for()


if __name__ == "__main__":
    unittest.main()
