"""Tool `data` on a real encrypted store (cliAdapter/specs.md §6; D6)."""
import json
import unittest

from toolboxv2.tb_core import cliAdapter as A

from ._helpers import HomeCase


class DataToolTest(HomeCase):

    def setUp(self):
        super().setUp()
        from toolboxv2 import tb_data
        from toolboxv2.tb_data.cli import default_app_id
        self.store = tb_data.open_store(default_app_id())
        self.addCleanup(self.store.close)
        ns = self.ns = self.store.namespace("lager")
        ns.set_json("apfel", {"zahl": 3, "sorte": "Boskop"})
        ns.set("notiz", b"nur Text")
        ns.set("bild", bytes(range(256)))
        ns.set_json("bot_token", "geheim-4711")
        self.t = self.tool("data")

    def test_namespaces_and_keys(self):
        page = self.page(self.t)
        self.assertIn("4", self.row(page, "lager").cells)
        keys = self.page(self.t, "lager")
        self.assertEqual({"apfel", "notiz", "bild", "bot_token"}, {r.id for r in keys.rows})
        for key, kind in (("apfel", "JSON"), ("notiz", "Text"), ("bild", "Datei")):
            self.assertIn(kind, self.row(keys, key).cells)

    def test_the_list_never_shows_values(self):
        text = self.everything(self.page(self.t, "lager"))
        for value in ("Boskop", "nur Text", "geheim-4711"):
            self.assertNotIn(value, text)

    def test_value(self):
        page = self.page(self.t, "lager", "apfel")
        self.assertEqual({"zahl": 3, "sorte": "Boskop"}, json.loads(page.text))
        self.assertIn("\n", page.text)
        self.assertEqual("nur Text", self.page(self.t, "lager", "notiz").text)
        with self.assertRaises(A.ToolError):
            self.page(self.t, "lager", "gibtsnicht")

    def test_secret_value_is_hidden_until_asked(self):
        self.assertNotIn("geheim-4711", self.everything(self.page(self.t, "lager", "bot_token")))
        self.assertIn("geheim-4711", self.act(self.t, ["lager"], "v", "bot_token"))

    def test_large_value_is_cut_and_says_so(self):
        self.ns.set("gross", b"x" * 1_000_000)
        page = self.page(self.t, "lager", "gross")
        self.assertLess(len(page.text), 210_000)
        self.assertIn("gekürzt", self.everything(page))

    def test_query_and_limit(self):
        for i in range(30):
            self.ns.set_json(f"viele/{i:02}", i)
        page = self.page(self.t, "lager", query="viele", limit=10)
        self.assertEqual((10, 30), (len(page.rows), page.total))

    def edit(self, key):
        """What the open form holds: the present value and what it was based on."""
        return next(a for a in self.t.actions(("lager",)) if a.key == "e").values(("lager",), key)

    def test_create_change_delete(self):
        self.act(self.t, ["lager"], "n", key="birne", value='{"zahl": 1}')
        self.assertEqual({"zahl": 1}, self.ns.get_json("birne"))
        self.act(self.t, ["lager"], "e", "birne", **{**self.edit("birne"), "value": '{"zahl": 2}'})
        self.assertEqual({"zahl": 2}, self.ns.get_json("birne"))
        with self.assertRaises(A.ToolError):
            self.act(self.t, ["lager"], "d", "birne", admin=True)
        with self.assertRaises(A.ToolError):
            self.act(self.t, ["lager"], "d", "birne", admin=False, confirm="birne")
        self.assertTrue(self.ns.exists("birne"))
        self.act(self.t, ["lager"], "d", "birne", confirm="birne")
        self.assertFalse(self.ns.exists("birne"))

    def test_text_stays_text_and_json_stays_json(self):
        self.act(self.t, ["lager"], "e", "notiz", **{**self.edit("notiz"), "value": "neuer Text"})
        self.assertEqual(b"neuer Text", self.ns.get("notiz"))
        with self.assertRaises(A.ToolError):
            self.act(self.t, ["lager"], "e", "apfel", **{**self.edit("apfel"), "value": "{kaputt"})
        self.assertEqual("Boskop", self.ns.get_json("apfel")["sorte"])

    def test_new_does_not_overwrite(self):
        with self.assertRaises(A.ToolError):
            self.act(self.t, ["lager"], "n", key="apfel", value="1")
        self.assertEqual(3, self.ns.get_json("apfel")["zahl"])

    def test_a_change_by_somebody_else_is_noticed(self):
        form = self.edit("apfel")
        self.ns.set_json("apfel", {"zahl": 99})
        with self.assertRaises(A.ToolError) as e:
            self.act(self.t, ["lager"], "e", "apfel", **{**form, "value": '{"zahl": 4}'})
        self.assertIn("inzwischen", str(e.exception))
        self.assertEqual({"zahl": 99}, self.ns.get_json("apfel"))

    def test_a_deleted_key_does_not_come_back(self):
        form = self.edit("apfel")
        self.ns.delete("apfel")
        with self.assertRaises(A.ToolError):
            self.act(self.t, ["lager"], "e", "apfel", **{**form, "value": "1"})
        self.assertFalse(self.ns.exists("apfel"))

    def test_export_only_in_the_terminal(self):
        from toolboxv2.tb_core.cliAdapter import guard
        got = self.act(self.t, [], "x", target=str(self.root / "paket.tar"))
        self.assertIsInstance(got, A.Command)
        self.assertEqual(("data", "export"), tuple(got.argv[:2]))
        self.assertTrue(guard.terminal_only(got.argv))

    def test_import_keeps_the_key_out_of_the_command_line(self):
        got = self.act(self.t, [], "i", source=str(self.root / "paket.tar"), key="paket-geheim")
        self.assertIsInstance(got, A.Command)
        self.assertNotIn("paket-geheim", " ".join(got.argv))
        self.assertIn("--key-env", got.argv)
        self.assertIn("paket-geheim", got.env.values())

    def test_import_with_the_key_from_the_environment(self):
        """The real way: export here, import into another store."""
        import io
        import os
        from unittest import mock

        from toolboxv2.tb_data import cli, open_store
        pack = io.BytesIO()
        info = self.store.export(pack, namespaces=["lager"])
        (self.root / "paket.tar").write_bytes(pack.getvalue())
        with mock.patch.dict(os.environ, {"PAKET": info.package_key}):
            code = cli.main(["import", str(self.root / "paket.tar"), "--key-env", "PAKET", "--app-id", "andere"])
        self.assertEqual(0, code)
        other = open_store("andere")
        self.addCleanup(other.close)
        self.assertEqual("Boskop", other.namespace("lager").get_json("apfel")["sorte"])


if __name__ == "__main__":
    unittest.main()
