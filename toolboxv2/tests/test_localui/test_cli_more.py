"""Local CLI, additions: found by building faults in on purpose, or built after the first tests were frozen."""
import threading
import types
import unittest

from toolboxv2.tb_core.localCLI.tests._terminal import ENTER, NO_PTY, CLICase
from toolboxv2.tb_core.localCLI.tests.test_jobs import NOISE
from toolboxv2.tb_core.localUI.tests._helpers import UI
from toolboxv2.utils.extras import fallback_tray as tray


@NO_PTY
class AskedTest(CLICase):

    def test_what_asked_once_gets_the_terminal_the_next_time(self):
        self.home.mod("Noise", NOISE)
        t = self.open()
        self.search(t, "noise.ask", "Noise.ask")
        t.press(ENTER)
        t.until(lambda s: "Eingabe" in s and "F6" in s, 40)
        t.press(ENTER)
        t.until("Name?", 30)
        t.press("Ada" + ENTER)
        t.until("Antwort Ada")


class FeatureOffTest(CLICase):
    """isaa off by the feature loader: localUI treats it like its own switch."""

    def test_state_settings_and_questions(self):
        self.home.extra["TB_ENABLED_FEATURES"] = "core,cli,mini,web"
        ui = UI(self.home)
        self.addCleanup(ui.stop)
        ui.ready()
        self.assertFalse(ui.get("state")["settings"]["isaa"])
        s = ui.get("settings")
        self.assertFalse(s["prefs"]["isaa"])
        self.assertIn("tb manifest enable isaa", s["isaa_off"])
        self.assertEqual(403, ui.http("POST", "/api/local/ask", {"text": "hallo"})[0])


class HelpTest(CLICase):

    def test_every_command_has_a_clean_line(self):
        """No colours, frames or empty lines; a command whose module is missing says so."""
        rows = [r for r in self.home.tb("help").stdout.split("Außerdem")[0].split("\n") if r.startswith("  ")]
        self.assertGreater(len(rows), 30)
        for row in rows:
            name, _, text = row.strip().partition(" ")
            self.assertRegex(text.strip(), r"^[\w`(„]", name)
            self.assertNotRegex(row, "[\x1b║═╔]")
            if text.strip().startswith("Fehlt"):
                self.assertNotEqual(0, self.home.tb(name, "-h").returncode)


class NoticeTest(unittest.TestCase):

    def test_the_tray_says_when_a_long_job_ends_and_stops_with_its_icon(self):
        said, looks = [], iter([[("running", 5)], [("ok", 42)]])
        icon = types.SimpleNamespace(notify=lambda text, title: said.append(text))

        def jobs():
            rows = next(looks, None)
            if rows is None:
                tray._active_tray_icon = None
                return []
            return [{"id": "1", "line": "tb build", "status": s, "seconds": n} for s, n in rows]
        self.addCleanup(setattr, tray, "_jobs", tray._jobs)
        self.addCleanup(setattr, tray, "_active_tray_icon", tray._active_tray_icon)
        tray._jobs, tray._active_tray_icon = jobs, icon
        t = threading.Thread(target=tray._watch_jobs, args=(icon, 0.01), daemon=True)
        t.start()
        t.join(5)
        self.assertFalse(t.is_alive())
        self.assertEqual(["tb build: fertig"], said)


if __name__ == "__main__":
    unittest.main()
