"""The start screen in a real terminal (specs.md §2; A2, A15, A16, A21)."""
import re
import time
import unittest

from ._terminal import DOWN, ENTER, ESC, NO_PTY, CLICase, marked


@NO_PTY
class StartTest(CLICase):

    def test_first_picture(self):
        """A2: profile server opens the CLI too, and fast. Second start, as the first one compiles files."""
        self.open().kill()
        best = 99
        for _ in range(3):
            t = self.open()
            best = min(best, time.monotonic() - t.started)
            t.kill()
        head = t.text().split("\n")[0]
        for part in ("ToolBox", "Server", "Dienste 0/0", "Fehler 24 h"):
            self.assertIn(part, head)
        self.assertNotIn("SSH", head)
        self.assertLessEqual(best, 2.0)

    def test_empty_start_offers_the_usual(self):
        text = self.open().text()
        for name in ("status", "services status", "workers status", "logs", "manifest"):
            self.assertRegex(text, rf"{name}\s+(Befehl|Werkzeug)")

    def test_eighty_by_twentyfour_shows_every_key(self):
        """A15."""
        text = self.open(rows=24, cols=80).text()
        for part in ("Enter", "Tab", "+", "F2", "F3", "F4", "F5", "F6", "F8"):
            self.assertIn(part, text)
        self.assertNotIn("F7", text)                    # no desktop: no browser

    def test_small_window_drops_the_description_first(self):
        t = self.open(rows=18, cols=50, ready="F2")
        self.search(t, "probe.add", "Probe.add")
        self.assertIn("Enter", t.text())

    def test_esc_empties_first_and_then_ends(self):
        t = self.open()
        self.search(t, "probe.add", "Probe.add")
        t.press(ESC)
        t.gone("Probe.add")
        t.settle()
        t.press(ESC)
        self.assertEqual(0, t.exit())

    def test_old_name(self):
        t = self.open("local-cli")
        t.press(ESC)
        self.assertEqual(0, t.exit())

    def test_ssh_is_marked(self):
        self.assertIn("SSH", self.open(SSH_CONNECTION="10.0.0.2 50000 10.0.0.1 22").text().split("\n")[0])

    def test_first_start_asks_for_the_profile_in_german(self):
        (self.home.path / "tb-manifest.yaml").unlink()
        t = self.open(ready="1/3")
        t.until("Server", 10)                           # the list is drawn line by line
        self.assertNotIn("Welcome", t.settle())


@NO_PTY
class SearchTest(CLICase):

    def test_choices_are_hits_of_their_own(self):
        t = self.open()
        for text, hit in (("workers live", "workers live"), ("logs server up", "logs server up"),
                          ("manifest enable", "manifest enable")):
            self.search(t, text, hit)
            t.press(ESC)
            t.settle()

    def test_all_kinds_are_found(self):
        t = self.open()
        for text, hit in (("probe.add", "Funktion"), ("hello_home", "Ablauf"), ("cloudm", "Mod"), ("workers stop", "Befehl")):
            self.search(t, text, hit)
            t.press(ESC)
            t.settle()

    def test_no_hit_names_the_nearest(self):
        t = self.open()
        t.press("worksers")
        t.until("workers", 15)

    def test_pin_is_shared_with_localui(self):
        t = self.open()
        self.search(t, "probe.add", "Probe.add")
        t.press("+")
        t.until("★", 10)
        t.kill()
        got = self.home.python("""
from toolboxv2.tb_core.localUI.store import Store
from toolboxv2.tb_data.cli import default_app_id
from toolboxv2.tb_data.cli import default_app_id
out(Store(default_app_id()).state()["collection"])""")
        self.assertIn({"kind": "function", "name": "Probe.add"}, got)
        t = self.open()
        self.assertRegex(t.text(), r"★ Probe\.add")
        t.until(marked("Probe.add"))
        t.press("+")
        t.gone("★")

    def test_plus_inside_a_search_word_is_no_text(self):
        t = self.open()
        self.search(t, "probe.add", "Probe.add")
        t.press("+")
        t.until("★", 10)
        self.assertNotIn("probe.add+", t.text())

    def test_last_used_comes_back(self):
        t = self.open()
        self.search(t, "logs status", "logs status")
        t.press(ENTER)
        t.until("fertig")
        t.kill()
        t = self.open()
        self.assertTrue(re.search(r"logs status\s+Befehl", t.text()))

    def test_isaa_off_means_nowhere(self):
        """A16: off by the setting of the person ..."""
        self.home.python("""
from toolboxv2.tb_core.localUI.store import Store
from toolboxv2.tb_data.cli import default_app_id
Store(default_app_id()).change_state({"settings": {"isaa": False}})
out(1)""")
        self.nowhere()

    def test_feature_off_means_nowhere(self):
        """... and off by the feature loader, the only place that decides what runs (B15)."""
        self.home.extra["TB_ENABLED_FEATURES"] = "core,cli,mini,web"
        self.nowhere()

    def test_the_manifest_copy_of_the_switch_decides_nothing(self):
        (self.home.path / "tb-manifest.yaml").write_text(
            "app:\n  profile: server\nfeatures:\n  isaa: {name: isaa, enabled: false}\n")
        t = self.open()
        t.press("isaa")
        t.until(lambda s: bool(re.search(r"isaa\S*\s+(Mod|Funktion|Ablauf)", s)), 15)

    def nowhere(self):
        t = self.open()
        self.assertNotIn("isaa", t.text().lower())
        for key in ("\x1b2", "\x1b3", "\x1b4", "\x1b5", "\x1b8"):
            t.press(key)
            t.settle(1)
            self.assertNotIn("isaa", t.text().lower(), repr(key))
            t.press(ESC)
            t.settle()
        t.press("isaa")
        t.settle(1)
        rows = [r for r in t.text().split("\n") if not r.startswith(">")]
        self.assertNotIn("isaa", "\n".join(rows).lower().replace("„isaa“", ""))


@NO_PTY
class KeysTest(CLICase):

    def test_alt_keys_do_the_same(self):
        """A15: programs that catch the F keys."""
        t = self.open()
        for key, title in (("2", "Dienste"), ("3", "Aufträge"), ("4", "Fehler"), ("5", "Geräte"), ("8", "Werkzeuge")):
            t.press("\x1b" + key)
            t.until(lambda s, title=title: title in s and "F8 Werkzeuge" not in s, 15)
            t.settle()
            t.press(ESC)
            t.until("F8")
            t.settle()

    def test_moving(self):
        t = self.open()
        t.press("manifest")
        t.until(marked("manifest"))
        t.settle()
        first = t.line("❯")
        t.press(DOWN)
        t.until(lambda s: next(r for r in s.split("\n") if "❯" in r) != first, 5)


if __name__ == "__main__":
    unittest.main()
