"""Bestand lesen, ohne Code auszufuehren (specs E6, E11, E15, E22, §12)."""
import json
import tempfile
import unittest
from pathlib import Path

from toolboxv2.tb_core.localUI import catalog as C

from ._helpers import ASK_FLOW, HELLO_FLOW, OTHER, PROBE, dedent


class CatalogTest(unittest.TestCase):

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)

    def write(self, rel, text):
        p = self.root / rel
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(dedent(text), encoding="utf-8")

    def read(self, *sources):
        return C.read([{"source": s, "mods": self.root / s / "mods", "flows": self.root / s / "flows"}
                       for s in sources or ("home",)])

    def item(self, cat, kind, name):
        return next((i for i in cat["items"] if (i["kind"], i["name"]) == (kind, name)), None)

    def test_function_entry(self):
        self.write("home/mods/Probe.py", PROBE)
        cat = self.read()
        add = self.item(cat, "function", "Probe.add")
        self.assertEqual(("Probe", "home", True, "Zaehlt zwei Zahlen zusammen."),
                         (add["mod"], add["source"], add["callable"], add["desc"]))
        self.assertEqual([("a", "int", True, None, False), ("b", "int", False, 2, False)],
                         [(p["name"], p["type"], p["required"], p["default"], p["secret"]) for p in add["params"]])
        self.assertIsNotNone(self.item(cat, "mod", "Probe"))
        self.assertEqual([], cat["errors"])

    def test_secret_only_for_text_parameters(self):
        self.write("home/mods/Probe.py", PROBE)
        p = {p["name"]: p["secret"] for p in self.item(self.read(), "function", "Probe.login")["params"]}
        self.assertEqual({"user": False, "password": True, "max_tokens": False}, p)

    def test_app_and_request_are_no_form_fields(self):
        self.write("home/mods/M.py", '''
            from toolboxv2 import App, get_app
            Name = "M"
            export = get_app("M.Export").tb

            @export(mod_name=Name, name="anders", version="1")
            def intern(tb: App, wort: str):
                """Doku."""
        ''')
        self.write("home/mods/Probe.py", PROBE)
        cat = self.read()
        self.assertEqual(["wort"], [p["name"] for p in self.item(cat, "function", "M.anders")["params"]])
        self.assertIsNone(self.item(cat, "function", "M.intern"))
        req = self.item(cat, "function", "Probe.needs_request")
        self.assertTrue(req["callable"])  # owner, December 2026: a local request takes the place of the web
        self.assertEqual({"needed": True, "level": 0}, req["request"])

    def test_package_mod_and_submodules(self):
        """Mod als Ordner; Name kommt aus der Datei, nicht aus dem Ordner allein."""
        self.write("home/mods/Paket/__init__.py", 'Name = "Paket"\nfrom .teil import *\n')
        self.write("home/mods/Paket/teil.py", OTHER.replace('"Other"', '"Paket"'))
        self.assertIsNotNone(self.item(self.read(), "function", "Paket.hit"))

    def test_nothing_is_executed(self):
        """E15: Ein Mod und ein Flow mit Seiteneffekt werden nur gelesen."""
        spur = self.root / "spur"
        boese = f'open({str(spur)!r}, "w").write("x")\nraise SystemExit(3)\n'
        self.write("home/mods/Boese.py", 'Name = "Boese"\n' + boese)
        self.write("home/flows/boese.py", 'NAME = "boese"\n' + boese + "async def run(app, args): pass\n")
        cat = self.read()
        self.assertFalse(spur.exists())
        self.assertIsNotNone(self.item(cat, "mod", "Boese"))
        self.assertIsNotNone(self.item(cat, "flow", "boese"))

    def test_flows(self):
        self.write("home/flows/hello_home.py", HELLO_FLOW)
        self.write("home/flows/unter/asks_terminal.py", ASK_FLOW)
        self.write("home/flows/kein_flow.py", "x = 1\n")
        cat = self.read()
        hello = self.item(cat, "flow", "hello_home")
        self.assertEqual((True, False, "Gruesst.", "tb -m hello_home"),
                         (hello["callable"], hello["terminal"], hello["desc"], hello["command"]))
        self.assertEqual(["who"], [p["name"] for p in hello["params"]])
        ask = self.item(cat, "flow", "asks_terminal")
        self.assertEqual((False, True, "tb -m asks_terminal"), (ask["callable"], ask["terminal"], ask["command"]))
        self.assertEqual(2, len([i for i in cat["items"] if i["kind"] == "flow"]))

    def test_terminal_flow_by_import(self):
        self.write("home/flows/tui.py", 'from prompt_toolkit import Application\nNAME = "tui"\n'
                                        "async def run(app, args): pass\n")
        self.assertTrue(self.item(self.read(), "flow", "tui")["terminal"])

    def test_broken_file_is_visible_with_message(self):
        """§7: nicht still weglassen; der Rest bleibt lesbar."""
        self.write("home/mods/Broken.py", "def kaputt(:\n")
        self.write("home/mods/Probe.py", PROBE)
        cat = self.read()
        self.assertEqual(1, len(cat["errors"]))
        self.assertIn("Broken.py", cat["errors"][0]["path"])
        self.assertTrue(cat["errors"][0]["message"])
        b = self.item(cat, "mod", "Broken")
        self.assertFalse(b["callable"])
        self.assertIn("Zeile 1", b["reason"])
        self.assertIsNotNone(self.item(cat, "function", "Probe.add"))

    def test_first_source_wins_with_warning(self):
        """E6: Paket vor TB_HOME; das verdeckte wird genannt."""
        self.write("package/mods/Other.py", OTHER)
        self.write("home/mods/Other.py", OTHER)
        self.write("home/flows/hello_home.py", HELLO_FLOW)
        self.write("extern/flows/hello_home.py", HELLO_FLOW)
        cat = self.read("package", "home", "extern")
        self.assertEqual("package", self.item(cat, "mod", "Other")["source"])
        self.assertEqual("home", self.item(cat, "flow", "hello_home")["source"])
        self.assertEqual(1, len([i for i in cat["items"] if i["name"] == "Other.hit"]))
        warned = " ".join(e["path"] for e in cat["errors"])
        self.assertIn("home/mods/Other.py", warned.replace("\\", "/"))
        self.assertIn("extern/flows/hello_home.py", warned.replace("\\", "/"))

    def test_only_home_is_editable(self):
        self.write("package/mods/Other.py", OTHER)
        self.write("home/mods/Probe.py", PROBE)
        cat = self.read("package", "home")
        self.assertFalse(self.item(cat, "mod", "Other")["editable"])
        self.assertTrue(self.item(cat, "mod", "Probe")["editable"])

    def test_missing_folders_are_fine(self):
        self.assertEqual({"items": [], "errors": []}, self.read("home"))

    def test_hide_isaa_removes_every_mention_from_the_package(self):
        """E22: isaa-Mod, Flows unter flows/isaa und Texte, die isaa nennen; eigene Eintraege bleiben."""
        self.write("package/mods/isaa/__init__.py", OTHER.replace('"Other"', '"isaa"'))
        self.write("package/flows/isaa/chain.py", HELLO_FLOW.replace("hello_home", "chain"))
        self.write("package/flows/mini/x.py", HELLO_FLOW.replace("hello_home", "x").replace("Gruesst.", "Nutzt ISAA."))
        self.write("package/mods/Other.py", OTHER)
        self.write("home/flows/mein_isaa_ablauf.py", HELLO_FLOW.replace("hello_home", "mein_isaa_ablauf"))
        cat = self.read("package", "home")
        self.assertIsNotNone(self.item(cat, "function", "isaa.hit"))
        kept = C.hide_isaa(cat)
        self.assertEqual({"Other", "Other.hit", "mein_isaa_ablauf"}, {i["name"] for i in kept["items"]})
        package = [i for i in kept["items"] if i["source"] == "package"]
        self.assertNotIn("isaa", json.dumps([package, kept["errors"]]).lower())
        self.assertIsNotNone(self.item(cat, "flow", "chain"), "Eingabe darf nicht veraendert werden")


if __name__ == "__main__":
    unittest.main()
