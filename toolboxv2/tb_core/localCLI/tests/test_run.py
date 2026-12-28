"""Running commands from the start screen, rights and thoughts (specs.md §2, §3, §6; A3, A4, A6, A10, A14)."""
import time
import unittest

from toolboxv2.tb_core.localUI.tests._helpers import wait_for

from ._terminal import ENTER, ESC, F3, F4, F6, NO_PTY, TAB, CLICase, marked
from .test_jobs import NOISE


@NO_PTY
class RunTest(CLICase):

    def test_run_while_the_menu_stays_usable(self):
        t = self.open()
        self.search(t, "probe.slow", "Probe.slow")
        t.press(ENTER)
        t.until("path", 10)
        t.press("/dev/null" + ENTER)
        t.until("läuft")
        self.search(t, "logs status", "logs status")
        t.press(ENTER)
        t.until("fertig")
        self.assertIn("läuft", t.text())

    def test_required_field_is_asked_and_secret_stays_hidden(self):
        """A6."""
        t = self.open()
        self.search(t, "probe.login", "Probe.login")
        t.press(ENTER)
        t.until("user", 10)
        t.press("ada" + TAB)
        t.settle()
        t.press("geheim-4711" + ENTER)
        t.until("fertig")
        self.assertNotIn("geheim-4711", t.raw)

    def test_missing_field_is_said(self):
        t = self.open()
        self.search(t, "probe.add", "Probe.add")
        t.press(ENTER)
        t.until("Pflicht", 10)
        t.press(ENTER)
        t.settle()
        self.assertEqual([], self.jobs())

    def test_result_and_whole_output(self):
        t = self.open()
        self.search(t, "probe.talk", "Probe.talk")
        t.press(ENTER)
        t.until("fertig")
        t.press(F3)
        t.until(marked("Probe.talk"))
        t.press(ENTER)
        t.until("zwischenstand-4711")
        t.press(ESC)
        t.until(marked("Probe.talk"))

    def test_typing_is_fast_while_a_job_writes_a_lot(self):
        """A3: key to picture under 100 ms (median, so that a pause of the machine does not decide)."""
        self.home.mod("Noise", NOISE)
        t = self.open()
        self.search(t, "noise.flood", "Noise.flood")
        t.press(ENTER)
        t.until("läuft")
        t.press(ESC)
        t.settle()
        took = []
        for c in "workers status":
            before = len(t.raw)
            start = time.monotonic()
            t.press(c)
            while len(t.raw) == before and time.monotonic() - start < 5:
                t.pump(0.005)
            took.append(time.monotonic() - start)
            t.pump(0.02)
        self.assertLess(sorted(took)[len(took) // 2], 0.1, took)

    def test_closed_window_and_new_cli(self):
        """A4 through the screen."""
        t = self.open()
        self.search(t, "probe.slow", "Probe.slow")
        t.press(ENTER)
        t.until("path", 10)
        t.press(str(self.home.root / "mark") + TAB)
        t.settle()
        t.press("\x7f\x7f\x7f4" + ENTER)
        t.until("läuft")
        t.kill()
        self.assertEqual("ok", self.finished()["status"])
        self.open().until("fertig")

    def test_stop_from_the_list(self):
        t = self.open()
        self.search(t, "probe.slow", "Probe.slow")
        t.press(ENTER)
        t.until("path", 10)
        t.press("/dev/null" + ENTER)
        t.until("läuft")
        t.press(F3)
        t.until(marked("Probe.slow"))
        t.press("x")
        t.until("gestoppt", 15)

    def test_failure_leads_to_errors_and_into_the_log(self):
        t = self.open()
        self.search(t, "probe.boom", "Probe.boom")
        t.press(ENTER)
        t.until("Exit-Code")
        t.press(F4)
        t.until("Probe.boom", 20)
        t.press(ENTER)
        t.until("absichtlich kaputt")

    def test_command_with_the_whole_terminal(self):
        """F6: real terminal for it, then the menu again."""
        self.home.mod("Noise", NOISE)
        t = self.open()
        self.search(t, "noise.ask", "Noise.ask")
        t.press(F6)
        t.until("Name?")
        t.press("Ada" + ENTER)
        t.until("Antwort Ada")
        t.press(ENTER)
        t.until("F8")
        self.assertEqual([], self.jobs())

    def test_a_question_in_the_background_points_to_f6(self):
        self.home.mod("Noise", NOISE)
        t = self.open()
        self.search(t, "noise.ask", "Noise.ask")
        t.press(ENTER)
        t.until("F6")
        t.until(lambda s: "Eingabe" in s and "F6" in s, 40)

    def test_command_with_a_secret_is_never_a_job(self):
        t = self.open()
        self.search(t, "session generate-secret", "session generate-secret")
        t.press(ENTER)
        t.settle(3, 30)
        self.assertEqual([], self.jobs())


@NO_PTY
class RightsTest(CLICase):

    def refused(self, key):
        t = self.open()
        self.search(t, "user list", "user list")
        t.press(key)
        t.until("Admin", 15)
        t.settle()
        self.assertEqual([], self.jobs())
        return t

    def test_without_admin(self):
        """A10, in the background and with the whole terminal."""
        self.refused(ENTER)

    def test_without_admin_f6(self):
        self.refused(F6)

    def test_with_admin_the_line_has_to_be_typed(self):
        self.assertEqual(0, self.home.tb("login").returncode)
        t = self.open()
        self.search(t, "--delete-config-all", "--delete-config-all")
        t.press(ENTER)
        t.until("tb --delete-config-all", 15)
        t.press("ja" + ENTER)
        t.settle()
        self.assertEqual([], self.jobs())


@NO_PTY
class ImpulseTest(CLICase):

    def test_thought_goes_to_the_same_note_as_from_localui(self):
        """A14."""
        vault = self.home.root / "vault"
        vault.mkdir()
        self.home.python(f"""
from toolboxv2.tb_core.localUI import vault
vault.choose({str(vault)!r})
vault.dump("aus localUI")
out(1)""")
        t = self.open()
        t.press("! Ofen vorheizen")
        t.until("Vault", 10)
        t.press(ENTER)
        wait_for(lambda: any("Ofen vorheizen" in p.read_text() for p in vault.rglob("*.md")), 10, "thought is written")
        notes = list(vault.rglob("*.md"))
        self.assertEqual(1, len(notes))
        self.assertIn("aus localUI", notes[0].read_text())

    def test_without_a_folder_nothing_is_lost(self):
        t = self.open()
        t.press("! Ofen vorheizen")
        t.settle()
        t.press(ENTER)
        t.until("vault_dir", 10)
        self.assertIn("Ofen vorheizen", t.text())


if __name__ == "__main__":
    unittest.main()
