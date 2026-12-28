"""isaa: Tools fuer Ablaeufe, Fragen im einfachen Modus, Ausschalten (specs E20-E22, §4a, §4b).

Double: das Sprachmodell (HTTP-Server FakeAnbieter der Bench-Tests). Agent, Router und Tools laufen echt.
"""
import importlib.util
import json
import os
import sys
import unittest
from pathlib import Path

from ._helpers import REPO, SUM_FLOW, Home, UICase, v

sys.path.insert(0, str(REPO / "toolboxv2/tests/test_isaa/test_base/test_bench"))
from bench_betrieb import FakeAnbieter  # noqa: E402

NEU = [{"id": "o", "type": "output", "format": "text", "content": v("von isaa gebaut")}]


class ToolsTest(unittest.TestCase):
    """Die Tools selbst, so aufgerufen wie der Agent es tut (JSON-Text)."""

    @classmethod
    def setUpClass(cls):
        cls.home = Home()
        cls.addClassCleanup(cls.home.close)

    def tools(self, body):
        import inspect
        return self.home.python(inspect.cleandoc("""
            import asyncio, inspect, json, os
            from toolboxv2.tb_core.localUI.flow_tools import get_tools
            T = {t[1]: t[0] for t in get_tools()}
            def call(name, /, **kw):
                r = T[name](**kw)
                return str(asyncio.run(r) if inspect.isawaitable(r) else r)
            """) + "\n" + inspect.cleandoc(body))

    def test_exactly_these_tools(self):
        self.assertEqual(["create_flow", "edit_flow", "get_flow", "list_flows", "search_functions"],
                         self.tools("out(sorted(T))"))

    def test_create_read_edit(self):
        r = self.tools(f"""
            b = {json.dumps(SUM_FLOW)!r}
            res = [call("create_flow", name="agent_summe", title="Summe", blocks=b)]
            res.append(call("get_flow", name="agent_summe"))
            res.append(call("edit_flow", name="agent_summe", blocks={json.dumps(NEU)!r}))
            res.append(call("get_flow", name="agent_summe"))
            res.append(call("list_flows"))
            out(res)""")
        self.assertIn("Probe.add", r[1])
        self.assertNotIn("Probe.add", r[3])
        self.assertIn("von isaa gebaut", r[3])
        self.assertIn("agent_summe", r[4])
        self.assertTrue((self.home.path / "flows" / "agent_summe.py").exists())

    def test_search_finds_parameters(self):
        r = self.tools("""out(call("search_functions", query="zahlen zusammen"))""")
        self.assertIn("Probe.add", r)
        self.assertIn("b", r)

    def test_mistakes_come_back_as_text_and_save_nothing(self):
        f = self.home.path / "flows" / "hello_home.py"
        before = f.read_bytes()
        r = self.tools(f"""
            good = {json.dumps(NEU)!r}
            bad = json.dumps([{{"id": "f", "type": "function", "target": "Probe.nix", "args": {{}}}}])
            out([call("create_flow", name="f1", title="", blocks=bad),
                              call("create_flow", name="f2", title="", blocks="kein json"),
                              call("create_flow", name="../f3", title="", blocks=good),
                              call("create_flow", name="hello_home", title="", blocks=good),
                              call("edit_flow", name="hello_home", blocks=good),
                              call("edit_flow", name="gibt_es_nicht", blocks=good)])""")
        for text in r:
            self.assertTrue(text.startswith("Fehler:"), text)
        self.assertIn("Probe.nix", r[0])
        self.assertEqual(before, f.read_bytes())
        self.assertFalse(list(self.home.path.rglob("f[123].py")))


@unittest.skipUnless(importlib.util.find_spec("numpy"), "braucht toolboxv2[isaa]")
class AskTest(UICase):
    """Handpruefung: im Suchfeld um einen Ablauf bitten, ansehen, starten; dann isaa ausschalten."""

    @classmethod
    def prepare(cls):
        cls.llm = FakeAnbieter()
        cls.addClassCleanup(cls.llm.stop)
        cls.steps = [("load_tools", {"tools": ["create_flow"]}),
                     ("create_flow", {"name": "vom_agenten", "title": "Vom Agenten", "blocks": json.dumps(NEU)}),
                     ("final_answer", {"answer": "Der Ablauf ist angelegt."})]
        cls.n = 0

        def model(prompt, body):
            names = [t["function"]["name"] for t in body.get("tools") or []]
            if "final_answer" not in names:
                return "ok"
            step = cls.steps[min(cls.n, len(cls.steps) - 1)]
            cls.n += 1
            return ("CALL", *step)
        for m in ("fast", "speed", "complex"):
            cls.llm.models[m] = model
        cls.home.extra.update(OPENAI_API_BASE=cls.llm.base, OPENAI_API_KEY="x", FASTMODEL="openai/fast",
                              BLITZMODEL="openai/speed", COMPLEXMODEL="openai/complex", SUMMARYMODEL="openai/fast",
                              ISAA_AUTO_PACK="0", ISAA_LLM_RETRIES="1")

    def test_1_ask_creates_flow_but_starts_nothing(self):
        r = self.ui.wait(self.ui.post("ask", text="Baue mir einen Ablauf")["run_id"], 120)
        self.assertEqual("ok", r["status"], r)
        self.assertEqual(("ask", "ask"), (r["kind"], r["trigger"]))
        self.assertIn("Der Ablauf ist angelegt.", json.dumps(r["output"], ensure_ascii=False))
        self.assertIn("Baue mir einen Ablauf", json.dumps(self.llm.requests))
        self.assertTrue(self.ui.get("flow?name=vom_agenten")["by_isaa"])
        with self.subTest("nichts laeuft von allein"):
            self.assertEqual([], [x for x in self.ui.get("runs")["runs"] if x["name"] == "vom_agenten"])
            self.assertEqual([], self.ui.get("triggers")["triggers"])
        self.assertEqual("von isaa gebaut", self.ui.run("flow", "vom_agenten")["output"]["value"])

    def test_2_switched_off_means_gone(self):
        """E22: nach dem Ausschalten kommt isaa in keiner Antwort mehr vor, und das Modell wird nie gefragt."""
        self.assertTrue(any(i["mod"] == "isaa" for i in self.ui.get("catalog")["items"]))
        self.ui.post("state", settings={"isaa": False})
        self.addCleanup(self.ui.post, "state", settings={"isaa": True})
        asked = len(self.llm.requests)
        self.refused(403, "POST", "ask", {"text": "Hallo"})
        items = [i for i in self.ui.get("catalog")["items"] if i["source"] == "package"]
        self.assertTrue(items)
        self.assertNotIn("isaa", json.dumps(items).lower())
        self.assertEqual([], [r for r in self.ui.get("runs")["runs"] if r["kind"] == "ask"])
        self.assertNotIn("isaa", json.dumps(self.ui.get("state")["tip"]).lower())
        self.assertEqual(asked, len(self.llm.requests))
        self.assertEqual("ok", self.ui.run("flow", "hello_home")["status"], "der Rest laeuft weiter")

    def test_3_empty_question(self):
        self.refused(400, "POST", "ask", {"text": "  "})


if __name__ == "__main__":
    unittest.main()
