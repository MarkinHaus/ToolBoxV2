"""/setup and /account in a real browser: both languages, saved for real, and never "done" when nothing was saved."""
import json
import os
import re
import subprocess
import unittest
from pathlib import Path

from toolboxv2.tb_core.localUI.tests._helpers import UI, Home
from toolboxv2.tests.test_localui.test_language import GERMAN, SETUP
from toolboxv2.tests.test_localui.test_ui_more import Browser

INSTALLER = Path(__file__).parents[3] / "installer.sh"
# The window of the desktop app, as far as the page uses it: it records the call and plays the events of installer.sh.
APP = """([success, events]) => { window.calls = []; let hear;
  window.__TAURI__ = { path: { localDataDir: async () => '/data/' }, window: { getCurrent: () => ({ close: () => { window.calls.push('close'); } }) },
    event: { listen: async (name, fn) => { hear = fn; return () => {}; } },
    core: { invoke: async (name, args) => { window.calls.push([name, args.config]); events.forEach(payload => hear({ payload }));
                                            return { success, exit_code: success ? 0 : 7 }; } } }; }"""


class SetupPageTest(Browser):

    def visit(self, locale, url, **options):
        page = self.browser.new_page(locale=locale, **options)
        self.addCleanup(page.close)
        page.set_default_timeout(15000)
        js = []
        page.on("pageerror", lambda e: js.append(str(e)))
        self.addCleanup(lambda: self.assertEqual([], js))
        if url:
            page.goto(url)
        return page

    def first_start(self):
        home = Home(samples=False)
        self.addCleanup(home.close)
        (home.path / "tb-manifest.yaml").unlink()
        ui = UI(home)
        self.addCleanup(ui.stop)
        return home, ui.ready()

    def next(self, page, name):
        page.locator("#btn-next", has_text=re.compile(f"^{name}$")).click()

    def manifest(self, home):
        return (home.path / "tb-manifest.yaml").read_text(encoding="utf-8")

    def shot(self, page, name):
        if shots := os.getenv("SHOTS"):
            page.screenshot(path=f"{shots}/{name}.png")

    def test_first_start_in_english_ends_in_the_english_interface(self):
        home, ui = self.first_start()
        page = self.visit("de-DE", f"http://127.0.0.1:{ui.port}/")
        page.get_by_role("heading", name="Willkommen").wait_for()
        page.get_by_role("button", name="English").click()
        page.get_by_role("heading", name="Welcome").wait_for()
        self.shot(page, "setup_en")
        self.next(page, "Next")
        page.get_by_text("Developer", exact=True).click()
        seen = [page.locator("body").inner_text()]
        self.next(page, "Start")
        page.get_by_role("heading", name="Done").wait_for()
        self.assertEqual("developer", page.locator("#summary-profile").inner_text())
        seen.append(page.locator("body").inner_text())
        self.shot(page, "setup_en_done")
        self.assertNotRegex("\n".join(seen).replace("Deutsch", ""), GERMAN)
        self.assertRegex(self.manifest(home), r"(?m)^  profile: developer")
        self.assertRegex(self.manifest(home), r"(?m)^  language: en")
        self.next(page, "Open the ToolBox")
        page.locator("#home button").first.wait_for()
        self.assertEqual("en", page.locator("html").get_attribute("lang"))

        ui.http("POST", "/api/wizard/profile", {"profile": "server"})       # begun and never saved
        home.tb("manifest", "set", "app.language", "de")        # changed elsewhere; setup is opened a second time
        page.goto(f"http://127.0.0.1:{ui.port}/setup")
        page.get_by_role("heading", name="Willkommen").wait_for()
        self.next(page, "Weiter")
        self.assertTrue(page.get_by_role("radio", name="Developer").is_checked())
        home.tb("manifest", "set", "app.ping_interval", "7")    # and changed while the page is open
        self.next(page, "Starten")
        page.get_by_role("heading", name="Fertig").wait_for()
        self.assertRegex(self.manifest(home), r"(?m)^  language: de")
        self.assertRegex(self.manifest(home), r"(?m)^  ping_interval: 7")

    def test_nothing_saved_is_never_done(self):
        page = self.visit("en-US", None)
        page.route("**/api/wizard/save", lambda r: r.fulfill(status=400, json={"error": "disk full"}))
        page.goto(f"http://127.0.0.1:{self.ui.port}/setup")
        page.get_by_role("button", name="English").click()
        self.next(page, "Next")
        self.next(page, "Start")
        page.get_by_text("Not set up").wait_for()
        self.assertIn("Error: disk full", page.locator("#log-output").inner_text())
        self.assertFalse(page.get_by_role("heading", name="Done").is_visible())
        page.unroute("**/api/wizard/save")
        page.get_by_role("button", name="Back").click()          # the way out: try again
        self.addCleanup(self.ui.post, "language", language="de")
        self.next(page, "Start")
        page.get_by_role("heading", name="Done").wait_for()

    def installer(self, success, events):
        page = self.visit("en-US", None)
        page.add_init_script(f"({APP})({json.dumps([success, events])})")
        page.goto(SETUP.as_uri())
        page.get_by_role("heading", name="Welcome").wait_for()
        for name in ("Next", "Next", "Start"):
            self.next(page, name)
        return page

    def test_the_desktop_app_installs_in_the_chosen_language(self):
        page = self.installer(True, [{"type": "done", "version": "9.9", "path": "/data/toolboxv2"}])
        page.get_by_role("heading", name="Done").wait_for()
        self.assertEqual("/data/toolboxv2", page.locator("#summary-path").inner_text())
        self.next(page, "Close")
        page.wait_for_function("window.calls.includes('close')")
        self.assertEqual([["run_install", {"profile": "local", "install_path": "/data/toolboxv2", "language": "en",
                                           "autostart": True, "optional": []}], "close"], page.evaluate("window.calls"))

    def test_start_after_login_is_preselected_and_never_for_a_server(self):
        page = self.visit("en-US", None)
        page.add_init_script(f"({APP})({json.dumps([True, []])})")
        page.goto(SETUP.as_uri())
        self.next(page, "Next")
        row = page.get_by_label("Start after login")
        self.assertTrue(row.is_checked())
        self.shot(page, "setup_autostart")
        page.get_by_text("Server", exact=True).click()
        self.assertFalse(row.is_visible())
        page.get_by_text("Local", exact=True).click()
        row.uncheck()
        self.next(page, "Next")
        self.next(page, "Start")
        page.get_by_role("heading", name="Done").wait_for()
        self.assertIs(False, page.evaluate("window.calls[0][1].autostart"))

    def test_setup_in_the_browser_switches_it_on_a_desktop(self):
        entry = Path("xdg") / "c" / "autostart" / "toolboxv2.desktop"
        for desktop in (True, False):
            with self.subTest(desktop=desktop):
                home = Home(samples=False)
                self.addCleanup(home.close)
                (home.path / "tb-manifest.yaml").unlink()
                home.extra.update(DISPLAY=":0" if desktop else "", WAYLAND_DISPLAY="", SSH_CONNECTION="", SSH_TTY="")
                ui = UI(home)
                self.addCleanup(ui.stop)
                ui.ready()
                page = self.visit("de-DE", f"http://127.0.0.1:{ui.port}/setup")
                self.next(page, "Weiter")
                self.assertEqual(desktop, page.get_by_label("Nach der Anmeldung starten").is_visible())
                self.next(page, "Starten")
                page.get_by_role("heading", name="Fertig").wait_for()
                self.assertEqual(desktop, (home.root / entry).exists())

    def test_the_settings_switch_it_later(self):
        page = self.page("settings")
        for box, key in (("Nach der Anmeldung am Rechner starten", "autostart"), ("Icon zeigen", "enabled")):
            before = self.ui.get("settings")["tray"][key]
            self.addCleanup(self.ui.post, "tray", **{key: before})
            page.get_by_label(box).click()
            page.wait_for_function("([id, on]) => document.getElementById(id).checked === on", arg=["tray-" + key, not before])
            self.assertIs(not before, self.ui.get("settings")["tray"][key])

    def test_a_failed_installation_is_never_done(self):
        page = self.installer(False, [{"type": "error", "phase": "net", "msg": "no network"}])
        page.get_by_text("Not installed").wait_for()
        self.assertIn("Error: no network", page.locator("#log-output").inner_text())
        self.assertFalse(page.get_by_role("heading", name="Done").is_visible())

    def test_account_page_in_both_languages(self):
        states = iter(["waiting", "error", "waiting", "linked"])
        answer = {"state": "idle"}

        def status(route):
            route.fulfill(json=answer | {"username": "root"})
            answer["state"] = next(states, "linked") if answer["state"] != "idle" else "idle"

        def start(route):
            answer["state"] = next(states)
            status(route)
        for lang, title, failed, linked in (("de", "SimpleCore-Konto verbinden", "nicht geklappt", "Verbunden als root"),
                                            ("en", "Link a SimpleCore account", "did not work", "Linked as root")):
            with self.subTest(lang):
                states, answer["state"] = iter(["waiting", "error", "waiting", "linked"]), "idle"
                self.ui.post("language", language=lang)
                self.addCleanup(self.ui.post, "language", language="de")
                page = self.visit("fr-FR", None)
                page.route("**/api/account/status", status)
                page.route("**/api/account/start", start)
                page.goto(f"http://127.0.0.1:{self.ui.port}/account")
                page.get_by_role("heading", name=title).wait_for()
                self.assertEqual(lang, page.locator("html").get_attribute("lang"))
                self.assertEqual("", page.locator("#status").inner_text())       # nobody has clicked yet
                page.get_by_role("button", name="Google").click()
                page.get_by_text(failed).wait_for()
                page.get_by_role("button", name="Google").click()
                page.get_by_text(linked).wait_for()
                self.shot(page, "account_" + lang)
                if lang == "en":
                    self.assertNotRegex(page.locator("body").inner_text(), GERMAN)
                page.get_by_role("link").click()
                page.locator("#home button").first.wait_for()

    def test_wizard_refuses_an_unknown_language(self):
        for bad in ("fr", ["en"], None):
            with self.subTest(bad):
                status, body = self.ui.http("POST", "/api/wizard/profile", {"profile": "local", "language": bad})
                self.assertEqual(400, status, body)

    @unittest.skipIf(os.name == "nt", "bash")
    def test_installer_sets_the_language(self):
        """phase_onboarding of installer.sh with the real tb and an empty home."""
        home = Home(samples=False)
        self.addCleanup(home.close)
        (home.path / "tb-manifest.yaml").unlink()
        tb = home.root / "tb"
        tb.write_text("#!/bin/sh\nexec " + " ".join(f"'{c}'" for c in home.cmd()) + ' "$@"\n')
        tb.chmod(0o755)
        config = home.root / "tb-install.yaml"
        config.write_text("profile: server\nlanguage: en\n")
        code = INSTALLER.read_text(encoding="utf-8")
        parts = [re.search(rf"(?ms)^{name}\(\) \{{.*?^\}}", code)[0] for name in ("yaml_get", "phase_onboarding")]
        read = re.findall(r'(?m)^ +(TB_LANGUAGE=\$\(yaml_get.*)$', code)
        self.assertEqual(1, len(read))
        done = subprocess.run(["bash", "-c", "\n".join([
            "jlog() { :; }; dry() { return 1; }; warn() { echo WARN $*; }", *parts, f"CONFIG_FILE='{config}'", *read,
            f"TB_PROFILE=server UI_AFTER=none; phase_onboarding '{tb}'"])],
            env=home.env(), cwd=home.root, capture_output=True, text=True, timeout=120, stdin=subprocess.DEVNULL)
        self.assertNotIn("WARN", done.stdout, done.stdout + done.stderr[-1500:])
        self.assertRegex(self.manifest(home), r"(?m)^  profile: server")
        self.assertRegex(self.manifest(home), r"(?m)^  language: en")


if __name__ == "__main__":
    unittest.main()
