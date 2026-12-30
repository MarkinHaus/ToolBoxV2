"""English on the real screens: every tab in the browser (tier online) and every page of the CLI in a terminal."""
import os
import re
import unittest

from toolboxv2.tb_core.localCLI.tests._terminal import DOWN, ENTER, ESC, F2, F3, F4, F5, F8, NO_PTY, CLICase
from toolboxv2.tests.test_localui.test_language import GERMAN
from toolboxv2.tests.test_localui.test_ui_more import Browser

# What the ToolBox itself says: labels, not the names and descriptions of flows, functions, features and commands.
SHOWN = """() => {
  const data = 'td, .item, .sub, .doc, .fn, #cli li, #cli .list, .note, code, pre, option, .mono, [data-pick] small, .hit';
  const out = new Set();
  for (const el of document.body.querySelectorAll('*')) {
    if (el.closest(data) || !el.checkVisibility()) continue;
    for (const n of el.childNodes) if (n.nodeType === 3 && n.data.trim()) out.add(n.data.trim());
    for (const a of ['title', 'placeholder', 'aria-label']) if (el.getAttribute(a)) out.add(el.getAttribute(a));
  }
  return [...out];
}"""


class EnglishPageTest(Browser):

    def german(self, page):
        texts = page.evaluate(SHOWN)
        self.assertGreater(len(texts), 15)
        apps = {i["desc"] for i in self.ui.get("catalog")["items"] if i["kind"] == "app"}       # written by the features
        return [t for t in texts if GERMAN.search(t) and t not in apps]

    def test_switch_in_the_settings_and_every_tab(self):
        page = self.page("settings")
        self.assertTrue(self.german(page), "the check sees German while the page is German")
        page.get_by_role("radio", name="English").click()
        page.get_by_role("heading", name="Settings", exact=True).wait_for()
        self.addCleanup(self.ui.post, "language", language="de")
        self.assertIn("language: en", (self.home.path / "tb-manifest.yaml").read_text(encoding="utf-8"))
        self.assertEqual("en", page.locator("html").get_attribute("lang"))
        self.assertEqual([], self.german(page))
        for tab, sign in (("home", "Up next"), ("cli", "read directly from"), ("flows", "New flow")):
            with self.subTest(tab):
                page.goto(f"http://127.0.0.1:{self.ui.port}/#{tab}")
                page.locator(f"#{tab}").get_by_text(sign).first.wait_for()
                page.wait_for_timeout(1000)
                self.assertEqual([], self.german(page))

        page.goto(f"http://127.0.0.1:{self.ui.port}/#cli")
        groups = page.locator("#cli summary").all_inner_texts()
        self.assertEqual({e["group"] for e in self.ui.get("cli")["entries"]}, {re.sub(r"\s*\d+$", "", g) for g in groups})
        page.goto(f"http://127.0.0.1:{self.ui.port}/#flows")

        page.get_by_role("button", name="New flow").click()     # build, save and run a flow
        page.locator("dialog").get_by_label("Name").fill("greeting")
        page.locator("dialog").get_by_role("button", name="Create").click()
        page.get_by_role("button", name="Add block").last.click()
        page.get_by_role("combobox", name="Search blocks").fill("Text")
        self.assertEqual([], self.german(page))
        page.keyboard.press("Enter")
        page.locator("aside.right textarea").first.fill("hello world")
        page.keyboard.press("Control+Enter")
        page.locator("aside.right").get_by_text("hello world").first.wait_for()
        page.get_by_role("tab", name="History").click()
        page.get_by_role("cell", name="done").wait_for()
        self.assertEqual([], self.german(page))
        if shots := os.getenv("SHOTS"):
            page.screenshot(path=f"{shots}/en_flow.png")

    def test_answers_of_the_server(self):
        self.ui.post("language", language="en")
        self.addCleanup(self.ui.post, "language", language="de")
        blocks = [{"id": "f", "type": "function", "target": "Probe.add", "args": {}}]
        self.assertEqual((400, {"error": "Block f: Parameter 'a' is missing"}),
                         self.ui.http("POST", "/api/local/flow/save", {"name": "bad", "title": "", "blocks": blocks, "create": True}))
        r = self.ui.run("flow", "hello_home", who="x")
        self.assertEqual("ok", r["status"], r)
        page = self.ui.raw("GET", "/")[2].decode()
        self.assertIn("The interface needs JavaScript", page)
        self.assertNotIn("{{", page)

    def test_only_known_languages_are_written(self):
        before = (self.home.path / "tb-manifest.yaml").read_text(encoding="utf-8")
        status, answer = self.ui.http("POST", "/api/local/language", {"language": "../x"})
        self.assertEqual(400, status, answer)
        self.assertEqual(before, (self.home.path / "tb-manifest.yaml").read_text(encoding="utf-8"))


@NO_PTY
class EnglishTerminalTest(CLICase):

    def profile(self, name):
        (self.home.path / "tb-manifest.yaml").write_text(f"app:\n  profile: {name}\n  language: en\n", encoding="utf-8")

    def test_every_page_of_the_menu(self):
        t = self.open(cols=150)
        for key, sign in ((None, "Enter start"), (F2, "own service"), (F3, "Last output"), (F4, "No errors"),
                          (F5, "No device"), (F8, "Description")):
            with self.subTest(sign):
                if key:
                    t.press(key)
                t.until(sign, 40)
                t.settle(1)
                self.assertNotRegex(t.text(), GERMAN)
                if key:
                    t.press(ESC)
                    t.until("F8 Tools", 20)
        t.press("xqzzy" + ENTER)
        t.until("There is no command “xqzzy”", 40)
        t.press(ESC)
        t.gone("xqzzy")
        self.search(t, "Probe.add", "Probe.add")
        t.press(ENTER)
        t.until("required", 10)
        t.press("2" + DOWN + "3" + ENTER)
        self.assertEqual("ok", self.finished()["status"])

    def test_the_descriptions_of_the_commands(self):
        """They are read by a process of its own, which has no manifest."""
        found = self.home.python("from toolboxv2.tb_core.localUI import commands\n"
                                 "out({e['id']: e['help'] for e in commands.entries()})")
        self.assertEqual("Open the local interface in the browser", found["local-ui"])
        self.assertNotRegex(found["login"], GERMAN)

    def test_commands_and_their_errors(self):
        self.assertIn("Services", self.home.tb("status").stdout)
        self.assertIn("There is no device 'nowhere'", self.home.tb("@nowhere").stderr)
        r = self.home.tb("manifest", "set", "app.language", "de")
        self.assertEqual(0, r.returncode, r.stdout + r.stderr)
        self.assertIn("Das Gerät 'nowhere' gibt es nicht", self.home.tb("@nowhere").stderr)


if __name__ == "__main__":
    unittest.main()
