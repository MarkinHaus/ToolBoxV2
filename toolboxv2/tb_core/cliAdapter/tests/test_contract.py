"""The contract and how tools are found and loaded (cliAdapter/specs.md §2, §3; D1-D3, D11)."""
import argparse
import dataclasses
import sys
import tempfile
import textwrap
import unittest
import uuid
from pathlib import Path

from toolboxv2.tb_core import cliAdapter as A
from toolboxv2.tb_core.localUI.tests._helpers import Home

TOOL = '''
import argparse
from toolboxv2.tb_core.cliAdapter import Action, Page, Row, Tool


class T(Tool):
    title, group = "Lager", "Status & Übersicht"

    def parser(self):
        p = argparse.ArgumentParser(prog="tb lager", description="Lagerbestand")
        p.add_subparsers(dest="cmd").add_parser("zaehlen", help="Bestand zählen")
        return p

    def main(self, argv):
        print("gezählt")
        return 3

    def page(self, path, query, limit):
        return Page("Lager", ("Name",), (Row("a", ("Apfel",)),))

    def actions(self, path):
        return ({actions})


TOOL = T()
'''


class FolderCase(unittest.TestCase):
    """Adds a folder to the package `tools`: the import system finds files there like in the package itself."""

    def setUp(self):
        from toolboxv2.tb_core.cliAdapter import tools
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        tools.__path__.append(tmp.name)
        self.addCleanup(tools.__path__.remove, tmp.name)

    def add(self, text, name=None):
        name = name or "t" + uuid.uuid4().hex[:8]
        (self.folder / f"{name}.py").write_text(textwrap.dedent(text), encoding="utf-8")
        self.addCleanup(sys.modules.pop, f"toolboxv2.tb_core.cliAdapter.tools.{name}", None)
        return name


class ContractTest(unittest.TestCase):

    def test_the_three_native_tools_are_there(self):
        self.assertLessEqual({"manifest", "data", "logs"}, set(A.names()))
        for name in ("manifest", "data", "logs"):
            with self.subTest(name):
                tool = A.load(name)
                self.assertIsInstance(tool, A.Tool)
                self.assertTrue(tool.title and tool.group)
                self.assertIsInstance(tool.parser(), argparse.ArgumentParser)

    def test_descriptions_cannot_be_changed(self):
        with self.assertRaises(dataclasses.FrozenInstanceError):
            A.Row("a", ("b",)).id = "c"
        with self.assertRaises(dataclasses.FrozenInstanceError):
            A.Page("a").title = "b"

    def test_a_tool_without_views_has_no_page(self):
        class Plain(A.Tool):
            title, group = "Plain", "Weitere"
        self.assertIsNone(Plain().page((), "", 10))
        self.assertEqual((), tuple(Plain().actions(())))

    def test_page_as_text(self):
        text = A.as_text(A.Page("Lager", ("Name", "Zahl"), (A.Row("a", ("Apfel", "3")), A.Row("b", ("Birne", "14"))),
                                note="zwei Sorten", total=9))
        for part in ("Lager", "Name", "Apfel", "Birne", "14", "zwei Sorten", "9"):
            self.assertIn(part, text)
        self.assertIn("ganzer Text", A.as_text(A.Page("x", text="ganzer Text")))

    def test_every_action_of_the_native_tools_has_a_free_letter(self):
        for name in ("manifest", "data", "logs"):
            tool = A.load(name)
            keys = [a.key for a in tool.actions(())]
            with self.subTest(name):
                self.assertEqual(len(keys), len(set(keys)))
                self.assertTrue(all(len(k) == 1 and k.isalnum() for k in keys), keys)


class FindTest(FolderCase):

    def test_a_file_is_enough(self):
        name = self.add(TOOL.replace("{actions}", ""))
        self.assertIn(name, A.names())
        tool = A.load(name)
        self.assertEqual("Apfel", tool.page((), "", 5).rows[0].cells[0])
        self.assertEqual(3, tool.main([]))

    def test_underscore_in_the_file_is_a_dash_in_the_command(self):
        name = self.add(TOOL.replace("{actions}", ""), "zwei_" + uuid.uuid4().hex[:6])
        self.assertIn(name.replace("_", "-"), A.names())
        self.assertEqual("Lager", A.load(name.replace("_", "-")).title)

    def test_private_files_are_no_tools(self):
        self.add("x = 1", "_hilfe")
        self.assertFalse([n for n in A.names() if n.startswith(("_", "-"))])

    def test_a_broken_file_only_takes_itself_out(self):
        broken = {self.add("def kaputt(:"): "SyntaxError", self.add("import gibtsnicht_4711"): "gibtsnicht_4711",
                  self.add("x = 1"): "TOOL", self.add("TOOL = 5"): "TOOL", self.add("raise SystemExit(3)"): "3"}
        for name, reason in broken.items():
            with self.subTest(reason):
                self.assertIn(name, A.names())
                with self.assertRaises(A.ToolError) as e:
                    A.load(name)
                self.assertIn(reason, str(e.exception))
        self.assertEqual("Lager", A.load(self.add(TOOL.replace("{actions}", ""))).title)

    def test_unknown_name_is_a_tool_error(self):
        for name in ("gibtsnicht", "../data", "data.x", ""):
            with self.subTest(name), self.assertRaises(A.ToolError):
                A.load(name)

    def test_double_and_taken_keys_are_refused(self):
        one = 'Action("{}", "Eins", lambda path, row: "ok"),'
        for keys in (("e", "e"), ("/",), ("ee",), ("",)):
            with self.subTest(keys), self.assertRaises(A.ToolError):
                A.load(self.add(TOOL.replace("{actions}", "".join(one.format(k) for k in keys))))


class CostTest(unittest.TestCase):

    def setUp(self):
        self.home = Home(samples=False)
        self.addCleanup(self.home.close)

    def test_names_cost_no_import(self):
        """D3: the names come from the folder; no tool and no screen library is loaded for them."""
        got = self.home.python("""
            import sys
            from toolboxv2.tb_core import cliAdapter
            names = cliAdapter.names()
            out([names, [m for m in sys.modules if ".cliAdapter.tools." in m]])""")
        self.assertIn("manifest", got[0])
        self.assertEqual([], got[1])

    def test_nothing_of_the_screen_in_the_contract(self):
        """D11: the tools can be used by localUI and MCP, so they never need prompt_toolkit."""
        got = self.home.python("""
            import sys
            sys.modules["prompt_toolkit"] = None          # any import of it fails now
            from toolboxv2.tb_core import cliAdapter
            from toolboxv2.tb_core.cliAdapter import guard
            out([bool(cliAdapter.as_text(cliAdapter.load(n).page((), "", 5))) for n in ("manifest", "data", "logs")])""")
        self.assertEqual([True] * 3, got)


if __name__ == "__main__":
    unittest.main()
