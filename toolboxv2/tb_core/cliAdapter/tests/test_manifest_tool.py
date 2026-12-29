"""Tool `manifest` on a real file (cliAdapter/specs.md §5; D5, B15)."""
import unittest

from toolboxv2.tb_core import cliAdapter as A

from ._helpers import HomeCase

FILE = """app:
  name: ${TB_APP_NAME:-lager}
  profile: server
  debug: false
auth:
  session:
    cookie_secret: geheim-4711-geheim-4711-geheim-4711
eigenes:
  bleibt: ja
"""


class ManifestToolTest(HomeCase):

    def setUp(self):
        super().setUp()
        self.file = self.root / "tb-manifest.yaml"
        self.file.write_text(FILE, encoding="utf-8")
        self.t = self.tool("manifest")

    def test_sections(self):
        page = self.page(self.t)
        ids = [r.id for r in page.rows]
        self.assertLessEqual({"app", "database", "workers", "autostart", "features"}, set(ids))
        self.assertTrue(self.row(page, "app").opens)
        self.assertEqual(["app"], [r.id for r in self.page(self.t, query="app").rows if r.id == "app"])

    def test_values_kind_and_origin(self):
        page = self.page(self.t, "app")
        name, debug = self.row(page, "name").cells, self.row(page, "debug").cells
        self.assertIn("lager", " ".join(name))
        self.assertIn("${TB_APP_NAME", " ".join(name))
        self.assertIn("Datei", debug)
        self.assertIn("Standard", self.row(page, "log_level").cells)

    def test_query_searches_and_limit_cuts(self):
        self.assertEqual(["debug"], [r.id for r in self.page(self.t, "app", query="debug").rows])
        page = self.page(self.t, "app", limit=2)
        self.assertEqual(2, len(page.rows))
        self.assertGreater(page.total, 2)

    def test_change_is_read_as_the_schema_wants_it(self):
        self.act(self.t, ["app"], "e", "debug", value="true")
        self.act(self.t, ["app"], "e", "name", value="123")
        from toolboxv2.tb_manifest import get_manifest
        app = get_manifest(reload=True).app
        self.assertIs(True, app.debug)
        self.assertEqual("123", app.name)

    def test_lists(self):
        self.act(self.t, ["autostart"], "e", "services", value="daemon, workers")
        from toolboxv2.tb_manifest import get_manifest
        self.assertEqual(["daemon", "workers"], get_manifest(reload=True).autostart.services)

    def test_placeholders_and_foreign_keys_stay(self):
        self.act(self.t, ["app"], "e", "debug", value="true")
        text = self.file.read_text(encoding="utf-8")
        self.assertIn("${TB_APP_NAME:-lager}", text)
        self.assertIn("bleibt", text)

    def test_invalid_writes_nothing(self):
        for key, value in (("profile", "gibtsnicht"), ("debug", "vielleicht"), ("gibtsnicht", "x")):
            with self.subTest(key), self.assertRaises(A.ToolError):
                self.act(self.t, ["app"], "e", key, value=value)
        self.assertEqual(FILE, self.file.read_text(encoding="utf-8"))

    def test_secret_is_hidden_until_asked(self):
        page = self.page(self.t, "auth")
        self.assertNotIn("geheim-4711", self.everything(page))
        self.assertIn("•••", " ".join(self.row(page, "session.cookie_secret").cells))
        self.assertEqual("geheim-4711-geheim-4711-geheim-4711", self.act(self.t, ["auth"], "v", "session.cookie_secret"))
        self.assertNotIn("geheim-4711", self.everything(self.page(self.t, "auth")))

    def test_the_form_never_holds_the_secret(self):
        """`values` fills the form of `e`: the present value, but nothing for a hidden one."""
        edit = next(a for a in self.t.actions(("auth",)) if a.key == "e")
        self.assertNotIn("geheim-4711", str(edit.values(("auth",), "session.cookie_secret")))
        self.assertIn("False", str(edit.values(("app",), "debug")).title())

    def test_checking(self):
        self.file.write_text(FILE + "nginx:\n  ssl_enabled: true\n", encoding="utf-8")
        got = self.act(self.t, [], "p")
        self.assertIsInstance(got, A.Goto)
        page = self.page(self.t, *got.path)
        self.assertIn("ssl_certificate", self.everything(page))
        self.assertIn("error", {r.state for r in page.rows})

    def test_unreadable_file_is_said_and_not_overwritten(self):
        self.file.write_text("app: [kaputt", encoding="utf-8")
        with self.assertRaises(A.ToolError):
            self.page(self.t, "app")
        self.assertEqual("app: [kaputt", self.file.read_text(encoding="utf-8"))


class FeatureTest(HomeCase):
    """B15: the feature loader decides what runs; the manifest copy of the switch decides nothing."""

    def setUp(self):
        super().setUp()
        self.t = self.tool("manifest")

    def test_the_page_shows_what_really_runs(self):
        from toolboxv2.tb_core.localUI.commands import features
        page = self.page(self.t, "features")
        real = features()
        self.assertEqual(set(real), {r.id for r in page.rows})
        for name, f in real.items():
            with self.subTest(name):
                self.assertEqual("ok" if f["enabled"] else "off", self.row(page, name).state)

    def test_a_deviating_manifest_is_named(self):
        from toolboxv2.tb_core.localUI.commands import features
        on = features()["cli"]["enabled"]
        (self.root / "tb-manifest.yaml").write_text(
            f"app:\n  profile: server\nfeatures:\n  cli: {{name: cli, enabled: {str(not on).lower()}}}\n")
        row = self.row(self.page(self.t, "features"), "cli")
        self.assertEqual("warn", row.state)
        self.assertIn("Manifest", " ".join(row.cells))

    def test_switching_goes_through_the_command_that_really_switches(self):
        from toolboxv2.tb_core.localUI.commands import features
        name, f = next((n, f) for n, f in features().items() if not f["immutable"])
        got = self.act(self.t, ["features"], "x", name)
        self.assertIsInstance(got, A.Command)
        self.assertEqual(("manifest", "disable" if f["enabled"] else "enable", name), tuple(got.argv))

    def test_the_switch_cannot_be_set_as_a_plain_value(self):
        for path, row in ((("features",), "isaa"), (("features",), "isaa.enabled")):
            with self.subTest(row), self.assertRaises(A.ToolError):
                self.act(self.t, path, "e", row, value="true")

    def test_apply_shows_first(self):
        first = self.act(self.t, [], "a")
        self.assertIsInstance(first, A.Command)
        self.assertEqual(("manifest", "apply", "--dry-run"), tuple(first.argv))


if __name__ == "__main__":
    unittest.main()
