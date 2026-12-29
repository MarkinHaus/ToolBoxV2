"""Phase 10 (specs.md §19.5 M1): Ein weiterer `tb data migrate` überschreibt nichts Neueres.

Fund auf der Instanz des Owners: Dateien mit fremdem Schlüssel halten eine Quelle offen, jeder Lauf
importierte ihre lesbaren Werte erneut und setzte damit laufende Einstellungen zurück.
"""
import json

from ._helpers import APP, DataCase


class RepeatTest(DataCase):

    def setUp(self):
        super().setUp()
        self.config = self.home / ".config"
        self.file("mainTool", json.dumps({"a": "alt", "b": "alt"}))
        self.broken = self.file("fremd", "gAAAAAfremderSchluessel")

    def file(self, mod, text):
        p = self.config / mod / "_main.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(text, encoding="utf-8")
        return p

    def migrate(self):
        return self.cli("migrate", "--app-id", APP)

    def fh(self):
        return self.ns("fh.maintool.config")

    def test_newer_and_deleted_values_stay(self):
        self.assertEqual(self.migrate()[0], 1)
        self.fh().set_json("a", "neu")
        self.fh().delete("b")
        code, out, err = self.migrate()
        self.assertEqual(code, 1)
        self.assertEqual((self.fh().get_json("a"), self.fh().get_json("b")), ("neu", None))
        self.assertIn("filehandler: 2 values were already here", out)
        self.assertIn("move them away", err)

    def test_repaired_file_brings_only_what_is_missing(self):
        self.migrate()
        self.fh().set_json("a", "neu")
        self.broken.write_text('{"c": 1}', encoding="utf-8")
        self.assertEqual(self.migrate()[0], 0)
        self.assertEqual(self.ns("fh.fremd.config").get_json("c"), 1)
        self.assertEqual(self.fh().get_json("a"), "neu")

    def test_unreadable_file_moved_away_ends_the_notice(self):
        self.migrate()
        self.broken.unlink()
        self.assertEqual(self.migrate()[0], 0)
        self.assertIn("filehandler: already migrated", self.migrate()[1])

    def test_store_migrated_before_this_fix_is_protected(self):
        """Dort gibt es kein partial_filehandler, aber den Marker einer anderen Quelle."""
        self.migrate()
        self.sql_write("DELETE FROM meta WHERE k LIKE 'partial_%'")
        self.sql_write("INSERT INTO meta (k, v) VALUES ('migrated_cb_offline', 1)")
        self.fh().set_json("a", "neu")
        self.migrate()
        self.assertEqual(self.fh().get_json("a"), "neu")

    def test_first_run_still_replaces_defaults_of_the_new_version(self):
        self.fh().set_json("a", "Default")
        self.migrate()
        self.assertEqual(self.fh().get_json("a"), "alt")
